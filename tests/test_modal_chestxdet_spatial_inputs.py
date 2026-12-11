import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
from PIL import Image
import pytest

from infra import modal_chestxdet_spatial as runner
from xcortex.tools.evidence_fusion import (
    anomaly_response,
    classification,
    detection,
    fuse_predictions,
    render_combined_overlay,
    segmentation,
)


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _saved_detector_run(tmp_path, *, has_boxes=True):
    root = tmp_path / "images"
    detector_out = tmp_path / "detectors"
    case_dir = detector_out / "1"
    root.mkdir()
    case_dir.mkdir(parents=True)
    source = Image.new("L", (160, 144), 96)
    source.save(root / "1.png")
    q0_sha = runner.digest_bytes((root / "1.png").read_bytes())

    response = np.zeros((source.height, source.width), dtype=np.float32)
    response[24:70, 20:60] = 0.8
    predictions = [
        anomaly_response("qfae-map", "QFAE", response, image_size=source.size,
                         artifact="rasters.npz:qfae_raw", score=0.8, score_type="QFAE difference",
                         display_range=(0, 1)),
        classification("dense:Atelectasis", "DenseNet", "Atelectasis", 0.7,
                       score_type="raw sigmoid", threshold=0.5),
        classification("other:Effusion", "Other classifier", "Effusion", 0.6,
                       score_type="raw sigmoid", threshold=0.5),
    ]
    if has_boxes:
        mask = np.zeros_like(response, dtype=bool)
        mask[52:80, 44:74] = True
        predictions.extend([
            detection("yolo-box", "VinDr YOLO", "Effusion", 0.8, [36, 44, 82, 87],
                      image_size=source.size, threshold=0.25),
            segmentation("mask:yolo-box", "MedSAM", "Effusion", mask, image_size=source.size,
                         parent_proposal_id="yolo-box", artifact="rasters.npz:medsam_1"),
        ])
    packet = fuse_predictions(predictions, source.size)
    rasters = {p.proposal.proposal_id: p.raster for p in predictions if p.raster is not None}
    render_combined_overlay(source, packet, rasters).save(case_dir / "Q1.png")
    runner.write_json(case_dir / "evidence.json", packet.compact_ledger())
    runner.write_json(case_dir / "full-proposals.json", packet.model_dump(mode="json"))
    plan = {"id": "dev20-1Z", "cases": [{"id": "1.png", "sha256": q0_sha}]}
    runner.write_json(detector_out / "detectors.json", {
        "state": "complete",
        "run_id": plan["id"],
        "cases": [{"case_id": "1.png", "q0_sha256": q0_sha,
                   "q1_sha256": runner.digest_bytes((case_dir / "Q1.png").read_bytes()),
                   "evidence_sha256": runner.digest_bytes((case_dir / "evidence.json").read_bytes()),
                   "boxes": int(has_boxes), "masks": int(has_boxes)}],
    })
    return plan, root, detector_out


def _proposals(ledger):
    return {proposal["proposal_id"]: proposal for candidate in ledger["candidates"]
            for proposal in candidate["proposals"]}


def test_prepares_boxes_ablation_from_verified_detector_artifacts(tmp_path):
    plan, root, detector_out = _saved_detector_run(tmp_path)
    original_paths = [root / "1.png", *detector_out.glob("**/*.*")]
    originals = {path: path.read_bytes() for path in original_paths}
    volume = Mock()

    runner._prepare_reasoner(plan, root, detector_out, volume)

    ablation = detector_out / "ablation-v1"
    assert _read_json(ablation / "prepared.json")["state"] == "complete"
    subset = _proposals(_read_json(ablation / "1" / "boxes-evidence.json"))
    full = _proposals(_read_json(detector_out / "1" / "evidence.json"))
    assert subset == {key: full[key] for key in ("dense:Atelectasis", "yolo-box")}
    assert subset["yolo-box"]["mark_id"] == "B01"
    assert subset["yolo-box"]["mark_text"] == "B01 Effusion"
    with Image.open(ablation / "1" / "Q1-boxes.png") as overlay:
        assert overlay.size == (160, 144)
        assert overlay.getpixel((32, 35)) == (96, 96, 96)
        assert overlay.getpixel((36, 74)) == (0, 211, 255)
    assert originals == {path: path.read_bytes() for path in original_paths}
    volume.commit.assert_called()


def test_classifier_only_ablation_saves_ledger_and_unmarked_copy(tmp_path):
    plan, root, detector_out = _saved_detector_run(tmp_path, has_boxes=False)

    runner._prepare_reasoner(plan, root, detector_out, Mock())

    ablation = detector_out / "ablation-v1"
    assert _read_json(ablation / "prepared.json")["state"] == "complete"
    assert set(_proposals(_read_json(ablation / "1" / "boxes-evidence.json"))) == {"dense:Atelectasis"}
    with Image.open(root / "1.png") as original, Image.open(ablation / "1" / "Q1-boxes.png") as copy:
        np.testing.assert_array_equal(np.asarray(copy.convert("RGB")), np.asarray(original.convert("RGB")))


def test_verifies_prepared_inputs_when_reusing_ablation(tmp_path):
    plan, root, detector_out = _saved_detector_run(tmp_path)
    volume = Mock()
    result = runner._prepare_reasoner(plan, root, detector_out, volume)
    ledger = detector_out / "ablation-v1" / "1" / "boxes-evidence.json"
    assert result["cases"][0]["boxes_evidence_sha256"] == runner.digest_bytes(ledger.read_bytes())
    assert runner._prepare_reasoner(plan, root, detector_out, volume) == result
    ledger.write_bytes(b"{}")

    with pytest.raises(ValueError):
        runner._prepare_reasoner(plan, root, detector_out, volume)

    assert ledger.read_bytes() == b"{}"
    volume.commit.assert_called_once()


@pytest.mark.parametrize("changed", ["Q0", "Q1", "ledger", "proposal", "plan"])
def test_rejects_changes_to_verified_inputs(tmp_path, changed):
    plan, root, detector_out = _saved_detector_run(tmp_path)
    case_dir = detector_out / "1"
    if changed == "Q0":
        (root / "1.png").write_bytes(b"changed")
    elif changed == "Q1":
        (case_dir / "Q1.png").write_bytes(b"changed")
    elif changed == "ledger":
        (case_dir / "evidence.json").write_bytes(b"{}")
    elif changed == "proposal":
        path = case_dir / "full-proposals.json"
        packet = _read_json(path)
        _proposals(packet)["yolo-box"]["score"] = 0.95
        runner.write_json(path, packet)
    else:
        plan["cases"][0]["sha256"] = "0" * 64
    volume = Mock()

    with pytest.raises(ValueError):
        runner._prepare_reasoner(plan, root, detector_out, volume)

    assert not (detector_out / "ablation-v1" / "prepared.json").exists()
    volume.commit.assert_not_called()


def test_reasoner_resumes_after_failed_batch_and_reuses_final_answers(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    from infra.chestxdet_spatial_eval import ANSWER_SCHEMA, CONDITIONS
    from xcortex.config import Settings
    from xcortex.core.backends.medgemma_batch import MedGemmaBatchBackend

    plan, root, detector_out = _saved_detector_run(tmp_path)
    runner._prepare_reasoner(plan, root, detector_out, Mock())
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "model.safetensors.index.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(Settings, "resolve_model", lambda self, repo: str(model_dir))
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda _: "Mock GPU")
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: SimpleNamespace(total_memory=24 * 1024**3))
    gold = Mock(return_value={"1.png": {"syms": ["Effusion"]}})
    monkeypatch.setattr(runner, "verified_gold", gold)

    seen = []

    def generate_batch(self, conversations, *, response_schema):
        assert response_schema == ANSWER_SCHEMA
        assert len(conversations) == 1
        images = tuple(Path(part["path"]).name for part in conversations[0][1]["content"]
                       if part["type"] == "image")
        seen.append(images)
        if len(seen) == 2:
            return [{"status": "failed", "finish_reason": "timeout", "image_count": len(images)}]
        return [{"status": "completed", "finish_reason": "eos", "image_count": len(images),
                 "text": '{"finding":"Effusion"}'}]

    monkeypatch.setattr(MedGemmaBatchBackend, "generate_batch", generate_batch)
    volume = Mock()
    old_report = detector_out / runner.ABLATION / "reasoner.json"
    runner.write_json(old_report, {"state": "complete", "protocol": "prior version"})
    old_receipt = old_report.read_bytes()
    report_dir = detector_out / runner.RESULTS
    with pytest.raises(TimeoutError, match="boxes_and_named"):
        runner._run_reasoner(plan, root, detector_out, volume)
    checkpoint = _read_json(report_dir / "reasoner-progress.json")
    assert [record["condition"] for record in checkpoint["records"]] == ["image_only"]
    assert not (report_dir / "reasoner.json").exists()
    volume.commit.assert_called_once()
    gold.assert_not_called()

    result = runner._run_reasoner(plan, root, detector_out, volume)
    assert result["state"] == "complete"
    assert [(row["condition"], row["answer"]) for row in result["records"]] == [
        (condition, "Effusion") for condition in CONDITIONS
    ]
    assert result["records"][0] == checkpoint["records"][0]
    assert [len(row["image_sha256"]) for row in result["records"]] == [1, 2, 2]
    assert seen == [("1.png",), ("1.png", "Q1-boxes.png"), ("1.png", "Q1-boxes.png"), ("1.png", "Q1.png")]
    assert runner._run_reasoner(plan, root, detector_out, volume) == _read_json(report_dir / "reasoner.json")
    assert old_report.read_bytes() == old_receipt
    assert len(seen) == 4
    assert volume.commit.call_count == 4
    gold.assert_called_once()
