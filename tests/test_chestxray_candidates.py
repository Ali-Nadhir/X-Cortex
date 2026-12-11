"""Candidate operating points preserve raw scores and supported finding identities."""
import numpy as np
import pytest

from xcortex.tools.chestxray import ChestXRayTool


def _tool(settings):
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchxrayvision")

    class Model:
        pathologies = ["Effusion", "Consolidation", "Nodule"]

        def __call__(self, tensor):
            assert tensor.shape == (1, 1, 224, 224)
            return torch.tensor([[.007796193, .008400814, .1]])

    tool = ChestXRayTool(settings)
    tool._model = Model()
    tool._operating_points = {"Effusion": .103246614, "Consolidation": .038290843, "Nodule": .023985857}
    return tool


def test_per_class_operating_points_are_used_without_changing_score_meaning(settings):
    tool = _tool(settings)
    settings.models.detector_threshold_multiplier = .0625
    result = tool.run(np.full((32, 32), 80, np.uint8), {"region": "chest"}, "")
    assert {row["label"] for row in result.payload["detections"]} == {"Effusion", "Consolidation", "Nodule"}
    effusion = next(row for row in result.payload["detections"] if row["label"] == "Effusion")
    assert effusion["threshold"] == pytest.approx(.103246614 * .0625)
    assert effusion["score"] == pytest.approx(.007796193)
    assert result.payload["detection_score_type"] == "raw_sigmoid_score"
    settings.models.detector_threshold_multiplier = .5
    assert [row["label"] for row in tool.run(np.full((32, 32), 80, np.uint8), {"region": "chest"}, "").payload["detections"]] == ["Nodule"]
    tool.release_models()
    assert tool._model is None and tool._operating_points == {}


def test_legacy_global_threshold_and_invalid_operating_point(settings):
    tool = _tool(settings)
    settings.models.triage_threshold = .05
    assert [row["label"] for row in tool.run(np.full((32, 32), 80, np.uint8), {"region": "chest"}, "").payload["detections"]] == ["Nodule"]
    settings.models.detector_threshold_multiplier = 0
    with pytest.raises(ValueError, match="multiplier"):
        tool.run(np.full((32, 32), 80, np.uint8), {"region": "chest"}, "")
