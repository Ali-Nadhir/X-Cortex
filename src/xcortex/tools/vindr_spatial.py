"""Offline box detection and prompted mask refinement for the research pilot."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from hashlib import sha256
from importlib import import_module
from math import isfinite
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


YOLO_REVISION = "e924f6703fdbf999f2aba6a39c985f3744793f63"
YOLO_IMPLEMENTATION = "5905dcd56cfb968ecd00b57506af6365f6a10ff5"
YOLO_BYTES = 22_610_410
YOLO_SHA256 = "005c47688c5f806b533fa3f2ed92caeb57f6d4f70de71831e505339a08c28459"
YOLO_SIZE = 1024
YOLO_SCORE_MIN = 0.25
YOLO_NMS_IOU = 0.7
YOLO_MAX_BOXES = 300
# The publisher's inference code defines this native class order. In particular,
# Nodule/Mass is a single class and must keep its original meaning.
YOLO_CLASSES = (
    "Aortic enlargement", "Atelectasis", "Calcification", "Cardiomegaly",
    "Consolidation", "ILD", "Infiltration", "Lung Opacity", "Nodule/Mass",
    "Other lesion", "Pleural effusion", "Pleural thickening", "Pneumothorax",
    "Pulmonary fibrosis",
)

MEDSAM_REVISION = "de8488bca37bb1d4fb190f612c516126d739ce3b"
MEDSAM_FILES = {
    "config.json": (6_517, "930245d4ff7203cc9c10a69dba5a87c251a0be79a8b1448eea7412d4a0ef1432"),
    "preprocessor_config.json": (466, "225545a743c654e3c495ec6f545a0eaba57c8ba3fbbd8483b3cb1c0fc58db517"),
    "pytorch_model.bin": (375_045_749, "0ef67838fba16f16c0e308eaf7a3ae6fbf4fe8e13d7a120ca932671ed9c47db0"),
}
MEDSAM_PROMPT_BATCH = 16
MEDSAM_MASK_LOGIT_THRESHOLD = 0.0


@dataclass(frozen=True)
class BoxDetection:
    """A detector proposal in original-image, fraction-of-width/height coordinates."""

    detection_id: str
    label: str
    box_xyxy_norm: tuple[float, float, float, float]
    score: float

    def __post_init__(self) -> None:
        x0, y0, x1, y1 = self.box_xyxy_norm
        if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
            raise ValueError("Detector box must be a nonempty normalized xyxy rectangle.")
        if not (isfinite(self.score) and 0 <= self.score <= 1):
            raise ValueError("Detector score must be finite and in [0, 1].")
        if not self.detection_id or not self.label:
            raise ValueError("Detector boxes require an ID and the source label.")


@dataclass(frozen=True)
class MaskRefinement:
    """A mask linked to the detector box that prompted it."""

    detection_id: str
    label: str
    mask: np.ndarray
    score: float


def _verify_file(path: Path, expected_size: int, expected_hash: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Missing local model file: {path}")
    if path.stat().st_size != expected_size:
        raise ValueError(f"Wrong byte size for {path.name}")
    digest = sha256()
    with path.open("rb") as file:
        while chunk := file.read(4 * 1024 * 1024):
            digest.update(chunk)
    if digest.hexdigest() != expected_hash:
        raise ValueError(f"Wrong SHA-256 for {path.name}")


class VinDrYOLO:
    """Detect from the original image with the publisher's checkpoint and class names."""

    def __init__(self, checkpoint: str | Path, *, device: str = "cpu") -> None:
        path = Path(checkpoint).resolve()
        _verify_file(path, YOLO_BYTES, YOLO_SHA256)
        yolo = import_module("ultralytics").YOLO
        tasks = import_module("ultralytics.nn.tasks")
        settings = import_module("ultralytics.utils")

        if not tasks.SAFE_LOAD or not tasks._SafeLoad.SUPPORTED or settings.AUTOINSTALL:
            raise RuntimeError(
                "Start the isolated YOLO worker with ULTRALYTICS_SAFE_LOAD=true "
                "and YOLO_AUTOINSTALL=false before importing Ultralytics."
            )
        self._model = yolo(str(path), task="detect")
        if len(self._model.names) != len(YOLO_CLASSES):
            raise ValueError("YOLO checkpoint has an unexpected class count.")
        self._device = device

    def predict(self, image: Image.Image, *, score_min: float = YOLO_SCORE_MIN) -> tuple[BoxDetection, ...]:
        if not 0 < score_min <= 1:
            raise ValueError("YOLO confidence threshold must be in (0, 1]")
        (result,) = self._model.predict(
            source=image.convert("RGB"),
            imgsz=YOLO_SIZE,
            conf=score_min,
            iou=YOLO_NMS_IOU,
            agnostic_nms=False,
            max_det=YOLO_MAX_BOXES,
            device=self._device,
            verbose=False,
        )
        if tuple(result.orig_shape) != (image.height, image.width):
            raise ValueError("YOLO results are not aligned to the original image.")
        if result.boxes is None:
            return ()
        coordinates = result.boxes.xyxy.detach().cpu().tolist()
        scores = result.boxes.conf.detach().cpu().tolist()
        classes = result.boxes.cls.detach().cpu().tolist()
        detections = []
        for index, (xyxy, score, cls_id) in enumerate(zip(coordinates, scores, classes, strict=True), 1):
            if not isfinite(cls_id) or not 0 <= int(cls_id) == cls_id < len(YOLO_CLASSES):
                raise ValueError(f"Invalid native YOLO class ID: {cls_id}")
            x0, y0, x1, y1 = xyxy
            detections.append(
                BoxDetection(
                    f"B{index:02d}",
                    YOLO_CLASSES[int(cls_id)],
                    (x0 / image.width, y0 / image.height, x1 / image.width, y1 / image.height),
                    score,
                )
            )
        return tuple(detections)


class MedSAMRefiner:
    """Trace existing detector boxes on one image using WangLab's Hugging Face model."""

    def __init__(self, model_dir: str | Path, *, device: str = "cpu") -> None:
        import torch
        from packaging.version import Version
        from transformers import SamModel, SamProcessor

        if Version(torch.__version__) < Version("2.6"):
            raise RuntimeError("MedSAM's pinned PyTorch weights require torch 2.6 or newer.")
        path = Path(model_dir).resolve()
        for name, (size, digest) in MEDSAM_FILES.items():
            _verify_file(path / name, size, digest)
        self._processor = SamProcessor.from_pretrained(path, local_files_only=True)
        model: Any = SamModel.from_pretrained(
            path, local_files_only=True, use_safetensors=False, weights_only=True
        )
        self._model = model.to(device).eval()
        self._device = device

    def predict(self, image: Image.Image, boxes: Sequence[BoxDetection]) -> tuple[MaskRefinement, ...]:
        if not boxes:
            return ()
        if len({box.detection_id for box in boxes}) != len(boxes):
            raise ValueError("MedSAM requires distinct detector box IDs.")

        import torch

        width, height = image.size
        pixel_boxes = [
            [x0 * width, y0 * height, x1 * width, y1 * height]
            for x0, y0, x1, y1 in (box.box_xyxy_norm for box in boxes)
        ]
        inputs = self._processor(
            images=image.convert("RGB"), input_boxes=[pixel_boxes], return_tensors="pt"
        )
        refinements = []
        with torch.inference_mode():
            embeddings = self._model.get_image_embeddings(inputs["pixel_values"].to(self._device))
            for start in range(0, len(boxes), MEDSAM_PROMPT_BATCH):
                stop = start + MEDSAM_PROMPT_BATCH
                output = self._model(
                    image_embeddings=embeddings,
                    input_boxes=inputs["input_boxes"][:, start:stop].to(self._device),
                    multimask_output=False,
                )
                scores = output.iou_scores.detach().cpu().reshape(-1).tolist()
                (processed,) = self._processor.post_process_masks(
                    output.pred_masks.detach().float().cpu(),
                    inputs["original_sizes"],
                    inputs["reshaped_input_sizes"],
                    mask_threshold=MEDSAM_MASK_LOGIT_THRESHOLD,
                )
                expected = (len(boxes[start:stop]), 1, height, width)
                if tuple(processed.shape) != expected:
                    raise ValueError("MedSAM did not return one original-size mask for each detector box.")
                for box, mask, score in zip(boxes[start:stop], processed[:, 0], scores, strict=True):
                    if not isfinite(score):
                        raise ValueError("MedSAM returned a nonfinite mask quality score.")
                    refinements.append(MaskRefinement(box.detection_id, box.label, mask.numpy(), score))
        return tuple(refinements)
