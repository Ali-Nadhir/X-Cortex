"""CPU-capable chest finding classifier for integration smoke tests.

The maximum pathology score is an uncalibrated triage heuristic, not a validated
probability of any disease. This tool is deliberately restricted to chest inputs.
"""
from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import numpy as np

from .base import BaseTool, ToolOutput
from ..core.execution import check_cancelled, inference_lock
from ..downloads import DETECTOR_FILENAME
from ..model_files import inspect_checkpoint


class ChestXRayTool(BaseTool):
    name = "triage"
    label = "Chest findings"

    def __init__(self, settings):
        super().__init__(settings)
        self._model: Any = None
        self._lock = threading.RLock()
        self._tested = False
        self._device = "cpu"
        self._operating_points: dict[str, float] = {}

    @property
    def checkpoint_path(self):
        return Path(self.settings.models.detector_cache) / DETECTOR_FILENAME

    def _ensure_loaded(self):
        if self._model is not None:
            return
        with self._lock:
            if self._model is not None:
                return
            if not inspect_checkpoint(self.checkpoint_path)["installed"]:
                raise FileNotFoundError(f"Detector weights missing/incomplete at {self.checkpoint_path}. Run xcortex download detector.")
            import torch
            import torchxrayvision as xrv
            torch.set_num_threads(max(1, self.settings.models.cpu_threads))
            model: Any = xrv.models.DenseNet(weights=self.settings.models.detector_weights, cache_dir=self.settings.models.detector_cache)
            self._operating_points = {
                str(name): float(value) for name, value in zip(model.pathologies, model.op_threshs)
                if np.isfinite(float(value))
            }
            # Disable library operating-point renormalization; return sigmoid
            # class scores with explicit, unvalidated deployment threshold.
            model.op_threshs = None
            model.apply_sigmoid = True
            self._device = self.settings.models.device
            if self._device == "auto":
                self._device = "cuda" if torch.cuda.is_available() else "cpu"
            model.eval().to(self._device)
            self._model = model

    def run(self, image, meta, history):
        check_cancelled()
        region = str(meta.get("region") or "").strip().lower()
        if region not in {"chest", "thorax", "cxr", "lung", "lungs"}:
            raise ValueError("Chest detector requires an explicitly identified chest radiograph; it cannot assess musculoskeletal studies.")
        self._ensure_loaded()
        import torch
        import torchxrayvision as xrv
        normalized = xrv.datasets.normalize(np.asarray(image, dtype=np.float32), 255)[None, ...]
        normalized = xrv.datasets.XRayCenterCrop()(normalized)
        normalized = xrv.datasets.XRayResizer(224)(normalized)
        tensor = torch.from_numpy(normalized.astype(np.float32))[None].to(self._device)
        with inference_lock(self._lock), torch.inference_mode():
            scores = self._model(tensor)[0].cpu().numpy()
        if not np.isfinite(scores).all():
            raise RuntimeError("Detector produced nonfinite scores")
        threshold = float(self.settings.models.triage_threshold)
        multiplier = self.settings.models.detector_threshold_multiplier
        if multiplier is not None and (not np.isfinite(multiplier) or not 0 < multiplier <= 1):
            raise ValueError("Detector threshold multiplier must be finite and in (0, 1]")
        score_map = {str(name): float(value) for name, value in zip(self._model.pathologies, scores)}
        maximum = round(float(scores.max()), 4)
        band = "high" if maximum >= max(0.66, threshold) else ("indeterminate" if maximum >= threshold else "low")
        operating_points = ({name: value * multiplier for name, value in self._operating_points.items()}
                            if multiplier is not None else {name: threshold for name in score_map})
        detections = [{"label": name, "score": value, "threshold": operating_points[name]}
                      for name, value in score_map.items()
                      if name in operating_points and value >= operating_points[name]]
        self._tested = True
        return ToolOutput(summary=f"Maximum chest finding score = {maximum} ({band}; uncalibrated screening heuristic)", payload={
            "abnormality_probability": maximum, "threshold": threshold, "prediction": "abnormal" if maximum >= threshold else "normal",
            "band": band, "method": f"TorchXRayVision {self.settings.models.detector_weights}", "calibrated": False,
            "score_type": "max_pathology_score", "region": "chest", "pathology_scores": score_map, "detections": detections,
            "detection_score_type": "raw_sigmoid_score", "operating_points": operating_points,
            "threshold_multiplier": multiplier,
            "threshold_role": "Legacy triage summary; candidate selection uses each detection's threshold",
            "device": self._device, "output_type": "image_level_finding_scores",
            "limitations": ["Chest radiographs only", "Threshold is not clinically validated", "No guaranteed sensitivity", "Scores are not calibrated disease probabilities"],
        })

    def release_models(self):
        with self._lock:
            self._model = None
            self._operating_points = {}
