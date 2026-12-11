"""CPU storage verifier safety and result coverage, without cloud calls."""
from __future__ import annotations

from contextlib import nullcontext
import copy
import hashlib
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def module():
    spec = importlib.util.spec_from_file_location("storage_hash_test_module", Path("infra/modal_storage_hash.py"))
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


def _manifest():
    return {"total_files": 1, "total_bytes": 4, "files": [{
        "volume": "xcortex-research-weights", "remote_path": "/model.bin", "bytes": 4,
        "sha256": hashlib.sha256(b"good").hexdigest(),
        "local_path": "never-send-local-path", "credential": "never-send-extra-fields",
    }]}


class _Volume:
    def with_mount_options(self, **options):
        assert options == {"read_only": True}
        return self


class _SDK:
    Image = SimpleNamespace(debian_slim=lambda **kwargs: {"stdlib_image": kwargs})

    def __init__(self, mutate=None):
        self.mutate = mutate
        self.sent = None
        self.function_options = None
        self.raw = None

    def App(self, name, **options):
        assert name == "xcortex-storage-verification"
        assert options == {"include_source": False}
        return self

    def function(self, **options):
        self.function_options = options
        def decorate(raw):
            self.raw = raw
            return SimpleNamespace(remote=self._remote)
        return decorate

    def run(self, **options):
        assert options == {"environment_name": "xcortex-research", "detach": False}
        return nullcontext()

    def _remote(self, entries):
        self.sent = copy.deepcopy(entries)
        results = [dict(entry, verified_at="2026-11-03T00:00:00+00:00") for entry in entries]
        if self.mutate:
            self.mutate(results)
        return results


def _volumes():
    return {name: _Volume() for name in ("xcortex-research-weights", "xcortex-research-data",
                                        "xcortex-research-output")}


def test_cpu_verifier_sends_only_remote_identity_and_has_bounded_readonly_resources(module):
    sdk = _SDK()
    records = module.verify_on_cpu(sdk, _volumes(), _manifest())
    assert len(records) == 1
    assert set(sdk.sent[0]) == {"volume", "path", "bytes", "sha256"}
    options = sdk.function_options
    assert set(options["volumes"]) == {"/verify/weights", "/verify/data"}
    assert options["gpu"] is None
    assert options["cpu"] == 1 and options["memory"] == 512
    assert options["timeout"] == 600 and options["retries"] == 0
    assert options["min_containers"] == 0 and options["max_containers"] == 1
    assert options["single_use_containers"] is True
    assert options["serialized"] is True and options["include_source"] is False
    assert sdk.raw.__closure__ is None


@pytest.mark.parametrize("path", ["/../outside", "/model/../../outside", "relative.bin",
                                  "/a/./model.bin", "/a\\model.bin", "/", "//model.bin"])
def test_path_escape_and_noncanonical_paths_fail_before_sdk_call(module, path):
    plan = _manifest()
    plan["files"][0]["remote_path"] = path
    with pytest.raises(ValueError, match="verification path"):
        module.verify_on_cpu(None, {}, plan)


@pytest.mark.parametrize("mutate", [lambda rows: rows.clear(),
                                    lambda rows: rows[0].update(sha256="0" * 64),
                                    lambda rows: rows[0].update(bytes=5),
                                    lambda rows: rows[0].update(path="/unexpected.bin"),
                                    lambda rows: rows[0].update(verified_at="")])
def test_missing_or_mismatched_remote_results_are_rejected(module, mutate):
    with pytest.raises(ValueError, match="Remote verification"):
        module.verify_on_cpu(_SDK(mutate), _volumes(), _manifest())


def test_duplicate_manifest_or_wrong_totals_are_rejected_before_cloud(module):
    plan = _manifest()
    plan["files"].append(copy.deepcopy(plan["files"][0]))
    with pytest.raises(ValueError, match="duplicate"):
        module.verify_on_cpu(None, {}, plan)
    plan = _manifest()
    plan["total_bytes"] += 1
    with pytest.raises(ValueError, match="totals mismatch"):
        module.verify_on_cpu(None, {}, plan)


def test_remote_body_hashes_actual_bytes_and_rejects_wrong_content(module, tmp_path, monkeypatch):
    import pathlib

    sdk = _SDK()
    module.verify_on_cpu(sdk, _volumes(), _manifest())
    weights = tmp_path / "weights"
    data = tmp_path / "data"
    weights.mkdir()
    data.mkdir()
    target = weights / "model.bin"
    target.write_bytes(b"good")
    roots = {"/verify/weights": weights, "/verify/data": data}
    with monkeypatch.context() as scoped:
        scoped.setattr(pathlib, "Path", lambda value: roots[value])
        records = sdk.raw(sdk.sent)
    assert records[0]["sha256"] == hashlib.sha256(b"good").hexdigest()
    assert records[0]["bytes"] == 4
    target.write_bytes(b"evil")
    with monkeypatch.context() as scoped:
        scoped.setattr(pathlib, "Path", lambda value: roots[value])
        with pytest.raises(ValueError, match="checksum mismatch"):
            sdk.raw(sdk.sent)


@pytest.mark.parametrize("existing", [False, True])
def test_remote_body_rejects_missing_files_and_directories(module, tmp_path, monkeypatch, existing):
    import pathlib

    sdk = _SDK()
    module.verify_on_cpu(sdk, _volumes(), _manifest())
    weights = tmp_path / "weights"
    data = tmp_path / "data"
    weights.mkdir()
    data.mkdir()
    if existing:
        (weights / "model.bin").mkdir()
    roots = {"/verify/weights": weights, "/verify/data": data}
    with monkeypatch.context() as scoped:
        scoped.setattr(pathlib, "Path", lambda value: roots[value])
        with pytest.raises((FileNotFoundError, ValueError)):
            sdk.raw(sdk.sent)
