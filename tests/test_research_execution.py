"""Actual evidence interventions and cached detector execution, without weights."""
from __future__ import annotations


def test_medsiglip_is_not_a_detector_backend(settings):
    import pytest
    from xcortex.config import ModelSettings
    from xcortex.tools.registry import build_registry
    assert ModelSettings().triage_backend == "anomalyclip"
    settings.models.detector_backends = ["zeroshot"]
    with pytest.raises(ValueError, match="reserved for reference retrieval"):
        build_registry(settings)

import json

import numpy as np
import pytest
from PIL import Image
from pydantic import ValidationError

from xcortex.config import Settings
from xcortex.core.messages import Study
from xcortex.core.pipeline import AnalysisPipeline
from xcortex.evaluation.conditions import configure_condition, check_context_condition
from xcortex.evaluation.detectors import DetectorInput, collect_detector_outputs
from xcortex.evaluation.gpu import GPUCaseMonitor
from xcortex.tools.base import BaseTool, ToolOutput
from xcortex.tools.named_detector import NamedDetector
from xcortex.tools.registry import ToolRegistry, build_registry


@pytest.mark.parametrize("condition,expected", [
    ("baseline", []), ("retrieval_only", ["rag"]),
    ("anomaly_only", ["triage", "triage_chestxray"]),
    ("full_context", ["triage", "triage_chestxray", "rag"]),
])
def test_conditions_change_actual_registry_without_mutating_production(condition, expected):
    settings = Settings()
    settings.app.mode = "mock"
    settings.models.segmentation_enabled = False
    settings.models.detector_backends = ["anomalyclip", "chestxray"]
    configured = configure_condition(settings, condition)
    assert build_registry(configured).names() == expected
    assert settings.rag.enabled is True
    assert settings.models.detector_backends == ["anomalyclip", "chestxray"]


def test_ablations_reject_hidden_reference_text_as_well_as_images():
    with pytest.raises(ValueError, match="Unexpected evidence"):
        check_context_condition({"evidence": [{"tool": "rag", "payload": {"reference": "answer hint"}}]}, "baseline")
    with pytest.raises(ValueError, match="Unexpected auxiliary"):
        check_context_condition({"context_manifest": [{"role": "auxiliary"}]}, "retrieval_only")


class FixtureDetector(BaseTool):
    name = "triage"
    label = "fixture"
    def run(self, image, meta, history):
        return ToolOutput("fixture", {"overlay": "overlay.png", "raw": "map.npy"},
                          [("overlay.png", Image.fromarray(image)), ("map.npy", np.zeros_like(image))])


def test_multiple_detectors_preserve_every_artifact_and_distinct_evidence(tmp_path):
    settings = Settings()
    registry = ToolRegistry()
    registry.register(NamedDetector(FixtureDetector(settings), "anomalyclip", primary=True))
    registry.register(NamedDetector(FixtureDetector(settings), "chestxray", primary=False))
    image = tmp_path / "query.png"
    Image.new("L", (16, 16)).save(image)
    out = tmp_path / "artifacts"
    bundle = AnalysisPipeline(registry, settings).run(Study("fixture", str(image)), out, lambda *args: None)
    assert bundle.ids() == ["TRI-1", "TRI-2"]
    assert {a.name for item in bundle.items for a in item.artifacts} == {"overlay.png", "map.npy", "overlay_chestxray.png", "map_chestxray.npy"}
    assert bundle.items[1].payload["overlay"] == "overlay_chestxray.png"
    assert all((out / a.name).exists() for item in bundle.items for a in item.artifacts)


def _detector_job(tmp_path):
    settings = Settings()
    settings.app.mode = "mock"
    settings.models.detector_backends = ["anomalyclip", "chestxray"]
    settings.paths.db = str(tmp_path / "db")
    settings.paths.weights = str(tmp_path / "weights")
    source = tmp_path / "source"
    source.mkdir()
    Image.new("L", (32, 32), 100).save(source / "query.png")
    manifest = source / "inputs.jsonl"
    manifest.write_text(json.dumps({"image_id": "img1", "case_id": "case1", "image_path": "query.png", "split": "development"}) + "\n")
    return settings, source, manifest, tmp_path / "out"


def test_detector_collection_is_cached_and_does_not_need_reasoner(tmp_path, monkeypatch):
    settings, source, manifest, out = _detector_job(tmp_path)
    def forbidden(*args, **kwargs):
        pytest.fail("detector collection must not construct a reasoner")
    monkeypatch.setattr("xcortex.core.agent.Agent.__init__", forbidden)
    summary = collect_detector_outputs(settings, manifest, out)
    assert summary["completed"] == 2 and summary["clinical_recall_measured"] is False
    old = (out / "detectors.jsonl").read_bytes()
    collect_detector_outputs(settings, manifest, out, resume=True)
    assert (out / "detectors.jsonl").read_bytes() == old
    (source / "query.png").write_bytes(b"changed")
    with pytest.raises(ValueError, match="resume rejected"):
        collect_detector_outputs(settings, manifest, out, resume=True)


def test_detector_inputs_exclude_answer_fields_and_path_escape(tmp_path):
    with pytest.raises(ValidationError):
        DetectorInput.model_validate({"case_id": "case", "image_id": "image", "image_path": "image.png", "split": "development", "answer": "A"})
    settings, source, manifest, out = _detector_job(tmp_path)
    manifest.write_text(json.dumps({"image_id": "img1", "case_id": "case1", "image_path": "../outside.png", "split": "development"}))
    Image.new("L", (16, 16)).save(tmp_path / "outside.png")
    with pytest.raises(ValueError, match="outside"):
        collect_detector_outputs(settings, manifest, out)


def test_requested_cuda_never_silently_falls_back(monkeypatch):
    import torch
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="fall back"):
        GPUCaseMonitor("cuda").start()
