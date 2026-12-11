"""Tiny local-only fixtures for asset allowlisting and pinned archive extraction."""
from __future__ import annotations

import json
from pathlib import Path
import stat
import zipfile

import pytest

from xcortex.cloud import assets


def _write(path: Path, value: str | bytes):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(value.encode() if isinstance(value, str) else value)


def _archive(path: Path, entries: dict[str, bytes]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as bundle:
        for name, content in entries.items():
            bundle.writestr(name, content)
    return {"expected_sha256": assets.sha256_file(path), "expected_bytes": path.stat().st_size}


def test_only_referenced_figures_are_extracted_and_existing_pilot_is_preserved(tmp_path):
    archive = tmp_path / "figures.zip"
    pin = _archive(archive, {"figures/a/one.png": b"first", "figures/b/two.jpg": b"second"})
    existing = tmp_path / "pilot"
    _write(existing / "figures/a/one.png", b"first")
    result = assets.extract_referenced_figures(archive, tmp_path / "scratch", ["figures/a/one.png"], existing_root=existing, **pin)
    assert result["referenced_images"] == 1
    assert result["existing_pilot_images_verified"] == 1
    assert (tmp_path / "scratch/figures/a/one.png").read_bytes() == b"first"
    assert not (tmp_path / "scratch/figures/b/two.jpg").exists()
    assert (existing / "figures/a/one.png").read_bytes() == b"first"


def test_archive_pin_is_checked_before_extraction(tmp_path):
    archive = tmp_path / "figures.zip"
    pin = _archive(archive, {"figures/a/one.png": b"first"})
    pin["expected_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="SHA256"):
        assets.extract_referenced_figures(archive, tmp_path / "scratch", ["figures/a/one.png"], **pin)
    assert not (tmp_path / "scratch").exists()


@pytest.mark.parametrize("bad", ["../escape.png", "/absolute.png", "figures/a/../escape.png"])
def test_zip_traversal_is_rejected_even_in_unrequested_members(tmp_path, bad):
    archive = tmp_path / "figures.zip"
    pin = _archive(archive, {"figures/a/one.png": b"first", bad: b"bad"})
    with pytest.raises(ValueError, match="Unsafe archive"):
        assets.extract_referenced_figures(archive, tmp_path / "scratch", ["figures/a/one.png"], **pin)


def test_metadata_does_not_normalize_windows_paths_into_eligible_image_paths():
    with pytest.raises(ValueError, match="portable relative"):
        assets.relative_image_name("figures\\a\\one.png")


def test_zip_symlink_and_member_size_are_rejected(tmp_path):
    archive = tmp_path / "link.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        info = zipfile.ZipInfo("figures/a/one.png")
        info.create_system = 3
        info.external_attr = (stat.S_IFLNK | 0o777) << 16
        bundle.writestr(info, b"../../target")
    pin = {"expected_sha256": assets.sha256_file(archive), "expected_bytes": archive.stat().st_size}
    with pytest.raises(ValueError, match="Symlink"):
        assets.extract_referenced_figures(archive, tmp_path / "scratch", ["figures/a/one.png"], **pin)
    normal = tmp_path / "normal.zip"
    pin = _archive(normal, {"figures/a/one.png": b"too large"})
    with pytest.raises(ValueError, match="expanded size"):
        assets.extract_referenced_figures(normal, tmp_path / "scratch", ["figures/a/one.png"], max_member_bytes=2, **pin)


def test_existing_pilot_mismatch_is_not_overwritten(tmp_path):
    archive = tmp_path / "figures.zip"
    pin = _archive(archive, {"figures/a/one.png": b"original"})
    pilot = tmp_path / "pilot"
    _write(pilot / "figures/a/one.png", b"changed")
    with pytest.raises(ValueError, match="pilot figure differs"):
        assets.extract_referenced_figures(archive, tmp_path / "scratch", ["figures/a/one.png"], existing_root=pilot, **pin)
    assert (pilot / "figures/a/one.png").read_bytes() == b"changed"


def test_complete_small_inventory_excludes_cache_and_separates_private_answers(tmp_path, monkeypatch):
    root = tmp_path
    for model in assets.HF_DIRECTORIES:
        directory = root / "weights/hf" / model
        _write(directory / "config.json", "{}")
        _write(directory / "model.safetensors", b"tiny fixture, not model weights")
        _write(directory / ".cache/huggingface/secret.env", b"excluded fixture")
        _write(directory / "private_credentials.json", b"excluded fixture")
    for relative in ["anomalyclip/epoch_15.pth", "anomalyclip/ViT-L-14-336px.pt", "anomalyclip/manifest.json",
                     f"torchxrayvision/{assets.DETECTOR_FILENAME}", "download_manifest.json"]:
        _write(root / "weights" / relative, b"fixture")
    _write(root / "weights/offload/unrelated.dat", b"excluded fixture")
    dataset = root / "data/benchmarks/chestagentbench"
    entries = {"figures/a/one.png": b"first", "figures/b/two.jpg": b"second", "figures/z/unreferenced.jpg": b"not selected"}
    pin = _archive(dataset / "archive/figures.zip", entries)
    monkeypatch.setattr(assets, "ARCHIVE_BYTES", pin["expected_bytes"])
    monkeypatch.setattr(assets, "ARCHIVE_SHA256", pin["expected_sha256"])
    _write(dataset / "metadata.jsonl", json.dumps({"images": ["figures/a/one.png", "figures/b/two.jpg"], "answer": "PRIVATE_FIXTURE_ANSWER"}) + "\n")
    _write(dataset / "README.md", "fixture")
    _write(dataset / "download_provenance.json", "{}")
    _write(dataset / "raw/figures/a/one.png", b"first")
    preparation = dataset / "preparations/pilot-v2-seed20261027"
    for name in ["development.questions.jsonl", "image_audit.audited.jsonl", "preparation.json",
                 "private_answer_keys/development.answers.jsonl", "reference_manifest.csv"]:
        _write(preparation / name, "fixture")
    _write(root / "infra/requests/chestagentbench-development.json", "{}")
    _write(root / "infra/requests/chestagentbench-detectors.example.jsonl", "{}")
    result = assets.prepare_assets(root, root / "temp/modal-storage")
    assert result["total_files"] == len(result["files"]) == 21
    assert result["total_bytes"] == sum(row["bytes"] for row in result["files"])
    assert result["counts"]["dataset_images"] == 2
    assert result["counts"]["existing_pilot_images_verified"] == 1
    assert result["counts"]["by_volume"][assets.OUTPUT_VOLUME]["files"] == 0
    names = [row["remote_path"] for row in result["files"]]
    assert "/private/cab-dev/answers.jsonl" in names
    assert not any("cache" in name or "credentials" in name or "offload" in name or name.endswith(".zip") for name in names)
    assert "PRIVATE_FIXTURE_ANSWER" not in json.dumps(result)
    assert all(len(row["sha256"]) == 64 and not Path(row["local_path"]).is_absolute() for row in result["files"])
    assert not (root / "data/benchmarks/chestagentbench/raw/figures/b/two.jpg").exists()
    assert (root / "temp/modal-storage/dataset/raw/figures/b/two.jpg").read_bytes() == b"second"


def test_asset_scratch_cannot_escape_project_temp(tmp_path):
    with pytest.raises(ValueError, match="project's temp"):
        assets.prepare_assets(tmp_path, tmp_path / "outside")
