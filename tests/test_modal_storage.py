"""Transfer integrity and conflict handling without credentials or Modal calls."""
from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path

import pytest


def _module(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("storage_test_module", Path("infra/modal_storage.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "ROOT", tmp_path)
    monkeypatch.setattr(module, "WORK", tmp_path / "temp/storage")
    monkeypatch.setattr(module, "emit", lambda *args, **kwargs: None)
    return module


class Volume:
    def __init__(self, files=None):
        self.files = files or {}
        self.writes = []
    def iterdir(self, path, recursive=True):
        from types import SimpleNamespace
        return [SimpleNamespace(path=key, size=len(value)) for key, value in self.files.items()]
    def read_file(self, path):
        yield self.files[path][:2]
        yield self.files[path][2:]
    def batch_upload(self, force=False):
        assert force is False
        return self
    def __enter__(self):
        return self
    def __exit__(self, *args):
        return False
    def put_file(self, source, destination):
        if destination in self.files:
            raise FileExistsError(destination)
        self.files[destination] = Path(source).read_bytes()
        self.writes.append(destination)


def _plan(module, root):
    source = root / "weights" / "fixture.bin"
    source.parent.mkdir()
    source.write_bytes(b"good")
    row = {"volume": module.VOLUMES[0], "local_path": "weights/fixture.bin", "remote_path": "/fixture.bin",
           "bytes": 4, "sha256": hashlib.sha256(b"good").hexdigest(), "mtime_ns": source.stat().st_mtime_ns}
    return {"files": [row], "total_files": 1, "total_bytes": 4}


def test_transfer_reads_back_every_file_and_receipt_then_skips_matching_existing_file(tmp_path, monkeypatch):
    module = _module(tmp_path, monkeypatch)
    plan = _plan(module, tmp_path)
    volumes = {name: Volume() for name in module.VOLUMES}
    module.transfer(volumes, plan)
    assert volumes[module.VOLUMES[0]].files["/fixture.bin"] == b"good"
    assert len(volumes[module.VOLUMES[2]].files) == 1
    assert volumes[module.VOLUMES[0]].writes == ["/fixture.bin"]
    module.transfer(volumes, plan, verify_only=True)
    assert volumes[module.VOLUMES[0]].writes == ["/fixture.bin"]
    assert len(volumes[module.VOLUMES[2]].files) == 2


def test_same_size_wrong_remote_content_is_rejected_without_overwrite(tmp_path, monkeypatch):
    module = _module(tmp_path, monkeypatch)
    plan = _plan(module, tmp_path)
    volumes = {name: Volume() for name in module.VOLUMES}
    volumes[module.VOLUMES[0]].files["/fixture.bin"] = b"evil"
    with pytest.raises(ValueError, match="checksum mismatch"):
        module.transfer(volumes, plan)
    assert volumes[module.VOLUMES[0]].writes == []
    assert volumes[module.VOLUMES[0]].files["/fixture.bin"] == b"evil"


def test_changed_source_or_credential_paths_never_upload(tmp_path, monkeypatch):
    module = _module(tmp_path, monkeypatch)
    plan = _plan(module, tmp_path)
    (tmp_path / "weights/fixture.bin").write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        module.validate_manifest(plan)
    plan["files"][0]["local_path"] = "../outside.toml"
    with pytest.raises(ValueError, match="unauthorized"):
        module.validate_manifest(plan)


def test_cpu_verification_checks_full_result_and_reads_back_receipt(tmp_path, monkeypatch):
    module = _module(tmp_path, monkeypatch)
    plan = _plan(module, tmp_path)
    volumes = {name: Volume() for name in module.VOLUMES}
    def verify(mounted_volumes, manifest):
        item = manifest["files"][0]
        assert mounted_volumes[item["volume"]].files[item["remote_path"]] == b"good"
        return [{"volume": item["volume"], "path": item["remote_path"],
                 "bytes": 4, "sha256": item["sha256"], "verified_at": "fixture"}]
    module.transfer(volumes, plan, cpu_verifier=verify)
    import json
    report = json.loads((module.WORK / "verification.json").read_text())
    assert report["verified_files"] == 1
    assert report["cpu_verification_functions_started"] == 1
    assert report["gpu_functions_started"] == 0
    assert report["receipt_path"] in volumes[module.VOLUMES[2]].files


@pytest.mark.parametrize("results", [[], [{"volume": "xcortex-research-weights", "path": "/fixture.bin",
                                         "bytes": 4, "sha256": "wrong"}]])
def test_cpu_missing_or_wrong_result_never_produces_completion_receipt(tmp_path, monkeypatch, results):
    module = _module(tmp_path, monkeypatch)
    plan = _plan(module, tmp_path)
    volumes = {name: Volume() for name in module.VOLUMES}
    with pytest.raises(ValueError, match="mismatch"):
        module.transfer(volumes, plan, cpu_verifier=lambda *_: results)
    assert volumes[module.VOLUMES[2]].files == {}
    assert not (module.WORK / "verification.json").exists()
