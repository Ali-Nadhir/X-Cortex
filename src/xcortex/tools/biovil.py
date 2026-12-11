"""Offline BioViL-T image-level candidate proposals; MedSigLIP remains retrieval-only."""
from __future__ import annotations

from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
import threading
from typing import Any

import numpy as np
from PIL import Image

from .base import BaseTool, ToolOutput
from ..core.execution import check_cancelled, inference_lock

FINDINGS = (
    "Atelectasis", "Calcification", "Cardiomegaly", "Consolidation", "Diffuse Nodule", "Effusion",
    "Emphysema", "Fibrosis", "Fracture", "Mass", "Nodule", "Pleural Thickening", "Pneumothorax",
)
PROMPTS = tuple(template.format(finding=label.lower())
                for template in ("There is {finding}.", "There is no {finding}.") for label in FINDINGS)
REQUIRED_FILES = (
    "biovil_t_image_model_proj_size_128.pt", "pytorch_model.bin", "config.json", "vocab.txt",
    "tokenizer_config.json", "special_tokens_map.json",
)


def positive_negative_margins(similarities) -> np.ndarray:
    """Keep the signed margin: a negative value is not an abnormality probability."""
    values = np.asarray(similarities, dtype=np.float32)
    if values.shape != (2 * len(FINDINGS),) or not np.isfinite(values).all():
        raise RuntimeError("BioViL-T returned invalid positive/negative similarities")
    margins = values[:len(FINDINGS)] - values[len(FINDINGS):]
    if not np.isfinite(margins).all():
        raise RuntimeError("BioViL-T returned nonfinite finding margins")
    return margins


@dataclass(frozen=True)
class _Runtime:
    image_engine: Any
    text_engine: Any
    text_embeddings: Any


class BioViLTool(BaseTool):
    name = "triage"
    label = "BioViL-T chest candidates"

    def __init__(self, settings):
        super().__init__(settings)
        self.checkpoint_dir = Path(settings.models.biovil_checkpoint_dir)
        self._runtime: _Runtime | None = None
        self._lock = threading.RLock()
        self._device = "cpu"
        self._tested = False

    def _create_runtime(self, device: str) -> _Runtime:
        import torch
        # The optional detector package is installed in the cloud screening
        # image. Import lazily so the main application can run without it.
        ImageModel = import_module("health_multimodal.image.model.model").ImageModel
        ImageEncoderType = import_module("health_multimodal.image.model.types").ImageEncoderType
        create_transform = import_module("health_multimodal.image.data.transforms").create_chest_xray_transform_for_inference
        ImageInferenceEngine = import_module("health_multimodal.image.inference_engine").ImageInferenceEngine
        text_models = import_module("health_multimodal.text.model")
        TextInferenceEngine = import_module("health_multimodal.text.inference_engine").TextInferenceEngine

        image_model = ImageModel(
            img_encoder_type=ImageEncoderType.RESNET50_MULTI_IMAGE, joint_feature_size=128,
            pretrained_model_path=self.checkpoint_dir / REQUIRED_FILES[0],
        )
        image_engine = ImageInferenceEngine(
            image_model, create_transform(resize=512, center_crop_size=448),
        )
        text_model = text_models.CXRBertModel.from_pretrained(str(self.checkpoint_dir), local_files_only=True).eval()
        tokenizer = text_models.CXRBertTokenizer.from_pretrained(str(self.checkpoint_dir), local_files_only=True)
        text_engine = TextInferenceEngine(tokenizer, text_model)
        image_engine.to(torch.device(device))
        text_engine.to(torch.device(device))
        with torch.inference_mode():
            text_embeddings = text_engine.get_embeddings_from_prompt(list(PROMPTS), verbose=False)
        return _Runtime(image_engine, text_engine, text_embeddings)

    def _ensure_loaded(self):
        with inference_lock(self._lock):
            if self._runtime is not None:
                return
            missing = [name for name in REQUIRED_FILES
                       if not (self.checkpoint_dir / name).is_file() or (self.checkpoint_dir / name).stat().st_size == 0]
            if missing:
                raise FileNotFoundError("BioViL-T requires complete local checkpoints; missing: " + ", ".join(missing))
            import torch

            torch.set_num_threads(max(1, int(self.settings.models.cpu_threads)))
            device = str(self.settings.models.device)
            if device == "auto":
                device = "cuda" if torch.cuda.is_available() else "cpu"
            runtime = self._create_runtime(device)
            check_cancelled()
            self._device, self._runtime = device, runtime

    def release_models(self):
        with inference_lock(self._lock):
            self._runtime = None

    def _infer_similarities(self, source: np.ndarray) -> np.ndarray:
        import torch
        import torch.nn.functional as functional

        runtime = self._runtime
        if runtime is None:
            raise RuntimeError("BioViL-T runtime was not loaded")
        # The native filepath engine applies exactly these operations. Keep the
        # normalized query in memory rather than saving an intermediate PNG.
        tensor = runtime.image_engine.transform(Image.fromarray(source)).unsqueeze(0).to(self._device)
        with torch.inference_mode():
            projected = runtime.image_engine.model(tensor).projected_global_embedding
            if projected.ndim != 2 or projected.shape[0] != 1:
                raise RuntimeError("BioViL-T returned invalid global image embedding geometry")
            embedding = functional.normalize(projected, dim=-1)[0]
            return (embedding @ runtime.text_embeddings.T).detach().cpu().numpy()

    def run(self, image: np.ndarray, meta: dict, history: str) -> ToolOutput:
        check_cancelled()
        region = str(meta.get("region") or "").strip().lower()
        if region not in {"chest", "thorax", "cxr", "lung", "lungs"}:
            raise ValueError("BioViL-T candidate proposals require an explicitly identified chest radiograph")
        source = np.asarray(image)
        if source.ndim != 2 or source.dtype != np.uint8 or source.size == 0:
            raise ValueError("BioViL-T requires normalized uint8 grayscale study pixels")
        threshold = float(self.settings.models.biovil_margin_threshold)
        if not np.isfinite(threshold) or not -2 <= threshold <= 2:
            raise ValueError("BioViL-T margin threshold must be finite and between -2 and 2")
        with inference_lock(self._lock):
            self._ensure_loaded()
            margins = positive_negative_margins(self._infer_similarities(source))
            check_cancelled()
            score_map = {label: float(score) for label, score in zip(FINDINGS, margins)}
            detections = [{"label": label, "score": score, "threshold": threshold}
                          for label, score in score_map.items() if score >= threshold]
            self._tested = True
            return ToolOutput(
                summary=f"BioViL-T proposed {len(detections)} image-level chest findings at margin {threshold:g}",
                payload={
                    "method": "microsoft/BiomedVLP-BioViL-T", "region": "chest", "device": self._device,
                    "output_type": "image_level_finding_scores", "score_type": "positive_minus_negative_cosine",
                    "pathology_scores": score_map, "threshold": threshold, "detections": detections,
                    "calibrated": False,
                    "prompts": {"positive": "There is {finding}.", "negative": "There is no {finding}."},
                    "limitations": ["Image-level candidates have no lesion coordinates", "Margins are not disease probabilities",
                                    "No guaranteed recall", "Threshold requires independent evaluation"],
                },
            )
