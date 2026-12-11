"""The reasoner receives the original, one combined detector view, and references."""
import json

import numpy as np
from PIL import Image
import pytest

from xcortex.core.messages import Artifact, EvidenceBundle, EvidenceItem
from xcortex.core.workflow import assemble_packet


def _bundle(tmp_path):
    path = tmp_path / "normalized.png"
    Image.fromarray(np.full((32, 32), 80, np.uint8)).save(path)
    return EvidenceBundle("fusion", normalized_image_path=str(path))


def test_mixed_sources_become_one_actual_overlay_without_changing_query_or_references(tmp_path):
    bundle = _bundle(tmp_path)
    original = (tmp_path / "normalized.png").read_bytes()
    masks = np.zeros((1, 32, 32), np.uint8)
    masks[0, 4:12, 4:12] = 1
    np.save(tmp_path / "masks.npy", masks)
    response = np.zeros((32, 32), np.float32)
    response[12:20, 12:20] = 2
    np.save(tmp_path / "response.npy", response)
    bundle.items = [
        EvidenceItem("TRI-1", "triage", "classifier", {
            "output_type": "image_level_finding_scores", "threshold": .2,
            "detections": [{"label": "Mass", "score": .4}], "pathology_scores": {"Mass": .4},
        }),
        EvidenceItem("TRI-2", "triage_native", "native box", {
            "output_type": "native_detections", "detections": [
                {"label": "Mass", "score": .7, "box_xyxy": [2, 2, 16, 16]}],
        }, [Artifact("overlay_old.png", "old-box", "overlay")]),
        EvidenceItem("SEG-1", "segmentation", "unnamed region", {
            "structures": [{"index": 0, "score": .9, "area_px": 64, "contour": [[1, 2], [3, 4]]}],
            "calibration": "uncalibrated (pixel units)",
        }, [Artifact("masks.npy", "masks", "masks"), Artifact("overlay_sam.png", "old-mask", "overlay")]),
        EvidenceItem("TRI-3", "triage_map", "generic map", {
            "output_type": "spatial_anomaly_response", "anomaly_score": .6,
            "score_type": "anomalyclip_normal_abnormal_softmax", "map": {
                "artifact": "response.npy", "score_range": [0, 4]},
        }, [Artifact("response.npy", "response", "image"), Artifact("overlay_map.png", "old-map", "overlay")]),
        EvidenceItem("RAG-1", "rag", "reference", {"matches": [{"case_id": "reference-1"}]}, [
            Artifact("ref_0.png", "reference", "reference")]),
    ]
    packet = assemble_packet(bundle, tmp_path)
    assert [image.id for image in packet.images] == ["Q0", "Q1", "R1"]
    assert packet.reference_count == 1
    derived = [image for image in packet.images if image.role == "auxiliary"]
    assert len(derived) == 1 and derived[0].source_evidence_id == "DET-1"
    assert Image.open(derived[0].path).size == (32, 32)
    assert (tmp_path / "normalized.png").read_bytes() == original
    union = bundle.by_tool("detector_union")
    assert union is not None
    candidates = union.payload["candidate_ledger"]["candidates"]
    mass = next(candidate for candidate in candidates if candidate["label"] == "Mass")
    assert len(mass["proposals"]) == 2
    assert next(p for p in mass["proposals"] if p["kind"] == "classification")["box_xyxy_norm"] is None
    assert all(candidate["label"] is None for candidate in candidates if candidate["scope"] == "unknown")
    prompt = json.dumps(bundle.to_prompt_dict())
    assert "contour" not in prompt and "pathology_scores" not in prompt and "response.npy" not in prompt
    assert '"area_px": 64' in prompt and '"proposals_in": "DET-1"' in prompt
    saved = json.loads((tmp_path / "detector_candidates.json").read_text())
    assert len(saved["candidates"]) == len(candidates)
    assemble_packet(bundle, tmp_path)
    assert len([item for item in bundle.items if item.tool == "detector_union"]) == 1


def test_classifier_only_has_no_invented_spatial_view_and_empty_does_not_mean_normal(tmp_path):
    bundle = _bundle(tmp_path)
    bundle.items = [EvidenceItem("TRI-1", "triage", "none proposed", {
        "output_type": "image_level_finding_scores", "detections": []})]
    packet = assemble_packet(bundle, tmp_path)
    assert [image.id for image in packet.images] == ["Q0"]
    assert bundle.by_tool("detector_union").payload["candidate_ledger"]["candidates"] == []
    assert "do not establish normality" in bundle.by_tool("detector_union").payload["semantics"]


def test_unrecognized_auxiliary_view_is_preserved(tmp_path):
    bundle = _bundle(tmp_path)
    bundle.items = [EvidenceItem("OTHER-1", "future_tool", "custom view", {}, [
        Artifact("overlay_other.png", "other", "overlay")])]
    assert [image.id for image in assemble_packet(bundle, tmp_path).images] == ["Q0", "Q1"]
    assert bundle.by_tool("detector_union") is None


def test_legacy_segmentation_without_numeric_masks_retains_its_original_view(tmp_path):
    bundle = _bundle(tmp_path)
    bundle.items = [EvidenceItem("SEG-1", "segmentation", "legacy contour", {
        "structures": [{"contour": [[1, 2], [3, 4]], "score": .9}]}, [
            Artifact("overlay.png", "legacy-view", "overlay")])]
    assert [image.id for image in assemble_packet(bundle, tmp_path).images] == ["Q0", "Q1"]
    assert bundle.by_tool("detector_union") is None


def test_spatial_artifact_cannot_escape_run_directory(tmp_path):
    bundle = _bundle(tmp_path)
    bundle.items = [EvidenceItem("TRI-1", "triage", "map", {
        "output_type": "spatial_anomaly_response", "map": {"artifact": "../outside.npy"},
    }, [Artifact("../outside.npy", "outside", "image")])]
    with pytest.raises(ValueError, match="own local"):
        assemble_packet(bundle, tmp_path)
