"""Public download allowlist and safe fallback without cloud/network calls."""
from contextlib import nullcontext
import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def setup(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("storage_fetch_test_module", Path("infra/modal_storage_fetch.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "ROOT", tmp_path)
    directory = tmp_path / "weights/anomalyclip"
    directory.mkdir(parents=True)
    digest = hashlib.sha256(b"good").hexdigest()
    anomaly = {"artifacts": [{"filename": name, "url": url, "size_bytes": 4, "sha256": digest} for name, url in [
        ("epoch_15.pth", "https://raw.githubusercontent.com/org/repo/epoch_15.pth"),
        ("ViT-L-14-336px.pt", "https://openaipublic.azureedge.net/ViT-L-14-336px.pt")]]}
    detector_name = "nih-pc-chex-mimic_ch-google-openi-kaggle-densenet121-d121-tw-lr001-rot45-tr15-sc15-seed0-best.pt"
    detector = {"detector": {"path": "D:\\weights\\" + detector_name,
                "source": "https://github.com/org/repo/releases/download/v1/" + detector_name,
                "bytes": 4, "sha256": digest}}
    (directory / "manifest.json").write_text(json.dumps(anomaly), encoding="utf-8")
    (directory.parent / "download_manifest.json").write_text(json.dumps(detector), encoding="utf-8")
    paths = ["/anomalyclip/epoch_15.pth", "/anomalyclip/ViT-L-14-336px.pt", "/torchxrayvision/" + detector_name]
    manifest = {"files": [{"volume": module.WEIGHTS, "remote_path": path, "bytes": 4, "sha256": digest} for path in paths]}
    return module, manifest, tmp_path


class SDK:
    Image = SimpleNamespace(debian_slim=lambda **kwargs: kwargs)
    def __init__(self, failed=False):
        self.failed = failed
    def App(self, *args, **kwargs):
        assert kwargs == {"include_source": False}
        return self
    def function(self, **kwargs):
        self.options = kwargs
        def decorate(raw):
            self.raw = raw
            return SimpleNamespace(remote=self.remote)
        return decorate
    def run(self, **kwargs):
        return nullcontext()
    def remote(self, plan):
        self.plan = plan
        return [{"path": row["path"], "status": "failed", "error_type": "HTTPError"} if self.failed else
                {"path": row["path"], "status": "downloaded_verified", "bytes": row["bytes"], "sha256": row["sha256"]}
                for row in plan]


def test_writer_must_stop_before_any_remote_definition(setup):
    module, manifest, _ = setup
    with pytest.raises(RuntimeError, match="Stop the main uploader"):
        module.fetch_public_on_cpu(None, {}, manifest)


def test_public_sources_match_exact_assets_and_only_weights_are_mounted(setup):
    module, manifest, _ = setup
    sdk = SDK()
    volume = object()
    result = module.fetch_public_on_cpu(sdk, {module.WEIGHTS: volume}, manifest, uploader_stopped=True)
    assert result["downloaded_files"] == 3 and result["failed_files"] == 0
    assert sdk.options["volumes"] == {"/fetch/weights": volume}
    assert sdk.options["gpu"] is None and sdk.options["cpu"] == 1
    assert sdk.options["timeout"] == 600 and sdk.options["retries"] == 0
    assert sdk.options["serialized"] and not sdk.options["include_source"]
    assert sdk.raw.__closure__ is None
    assert all(set(row) == {"path", "url", "bytes", "sha256"} for row in sdk.plan)


def test_mismatched_manifest_is_rejected_before_cloud(setup):
    module, manifest, _ = setup
    manifest["files"][0]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="disagree"):
        module.fetch_public_on_cpu(None, {}, manifest, uploader_stopped=True)


@pytest.mark.parametrize("url", ["http://github.com/file", "https://example.com/file",
                                 "https://secret@github.com/file", "https://github.com/file?token=hidden"])
def test_authenticated_or_nonpublic_sources_are_rejected(setup, url):
    module, manifest, root = setup
    source = root / "weights/anomalyclip/manifest.json"
    body = json.loads(source.read_text(encoding="utf-8"))
    body["artifacts"][0]["url"] = url
    source.write_text(json.dumps(body), encoding="utf-8")
    with pytest.raises(ValueError, match="disagree"):
        module.fetch_public_on_cpu(None, {}, manifest, uploader_stopped=True)


def test_sanitized_failures_allow_local_upload_fallback(setup):
    module, manifest, _ = setup
    result = module.fetch_public_on_cpu(SDK(failed=True), {module.WEIGHTS: object()}, manifest, uploader_stopped=True)
    assert result["failed_files"] == 3
    assert result["downloaded_files"] == 0
    assert all(set(row) == {"path", "status", "error_type"} for row in result["files"])
