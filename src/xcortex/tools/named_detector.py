"""Preserve source identity and artifact names when collecting several detectors."""
from __future__ import annotations

from .base import BaseTool, ToolOutput


class NamedDetector(BaseTool):
    def __init__(self, detector: BaseTool, backend: str, *, primary: bool):
        super().__init__(detector.settings)
        self.detector = detector
        self.backend = backend
        self.name = "triage" if primary else f"triage_{backend}"
        self.label = f"{detector.label} ({backend})"

    def run(self, image, meta, history):
        output = self.detector.run(image, meta, history)
        names = {name: name if self.name == "triage" else f"{name.rsplit('.', 1)[0]}_{self.backend}.{name.rsplit('.', 1)[1]}"
                 for name, _ in output.images}

        def rebase(value):
            if isinstance(value, str):
                return names.get(value, value)
            if isinstance(value, dict):
                return {key: rebase(item) for key, item in value.items()}
            if isinstance(value, list):
                return [rebase(item) for item in value]
            return value

        rebased = rebase(output.payload)
        if not isinstance(rebased, dict):
            raise ValueError("Detector payload must be a mapping")
        payload = {**rebased, "detector_backend": self.backend}
        return ToolOutput(output.summary, payload, [(names[name], data) for name, data in output.images])

    def release_models(self):
        release = getattr(self.detector, "release_models", None)
        if release is not None:
            release()
