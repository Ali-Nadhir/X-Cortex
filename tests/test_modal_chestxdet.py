"""Exercise real extraction/verification code locally, without Modal or credentials."""
from __future__ import annotations

from contextlib import nullcontext
import copy
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import re
import struct
import sys
from types import SimpleNamespace
import warnings
import zipfile
import zlib

import pytest


@pytest.fixture
def module():
    spec = importlib.util.spec_from_file_location("chestxdet_test_module", Path("infra/modal_chestxdet.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _png():
    def chunk(kind, content):
        return struct.pack(">I", len(content)) + kind + content + struct.pack(">I", zlib.crc32(kind + content))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 0, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(b"\x00\x00")) + chunk(b"IEND", b""))


def _zip(entries):
    output = io.BytesIO()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        with zipfile.ZipFile(output, "w") as archive:
            for path, contents in entries:
                archive.writestr(path, contents)
    return output.getvalue()


def _fixture(module, tmp_path, monkeypatch, *, bad_entries=None, metadata_bad_hash=False):
    plan = module.acquisition_plan()
    mapping = {}
    for row in plan["metadata"]:
        if row["name"].endswith(".json"):
            content = json.dumps([{"file_name": "1.png", "syms": ["Mass"], "boxes": [[0, 0, 1, 1]],
                                   "polygons": [[[0, 0], [1, 1], [0, 1]]]}]).encode()
        else:
            content = b"source metadata"
        row.update(bytes=len(content), sha256=hashlib.sha256(content).hexdigest())
        mapping[row["url"]] = content
    if metadata_bad_hash:
        plan["metadata"][0]["sha256"] = "0" * 64
    for row in plan["archives"]:
        entries = bad_entries if row["split"] == "train" and bad_entries is not None else [("images/1.png", _png())]
        content = _zip(entries)
        row.update(bytes=len(content), images=1)
        mapping[row["url"]] = content
    import pathlib
    import urllib.request
    original_path = pathlib.Path
    root = tmp_path / "data"
    root.mkdir()
    class Response(io.BytesIO):
        def __init__(self, contents, *, status=200, content_range=None):
            super().__init__(contents)
            self.headers = {"Content-Length": str(len(contents))}
            self.status = status
            if content_range:
                self.headers["Content-Range"] = content_range
    class Opener:
        def open(self, request, timeout):
            assert timeout == 45
            contents = mapping[request.full_url]
            byte_range = request.headers.get("Range")
            if byte_range:
                start, end = map(int, re.fullmatch(r"bytes=([0-9]+)-([0-9]+)", byte_range).groups())
                return Response(contents[start:end + 1], status=206,
                                content_range=f"bytes {start}-{end}/{len(contents)}")
            return Response(contents)
    monkeypatch.setattr(urllib.request, "build_opener", lambda *args: Opener())
    commits = []
    monkeypatch.setitem(sys.modules, "modal", SimpleNamespace(
        Volume=SimpleNamespace(from_name=lambda *args, **kwargs: SimpleNamespace(commit=lambda: commits.append(True)))))
    def run(action="fetch", prior=None):
        with monkeypatch.context() as scoped:
            scoped.setattr(pathlib, "Path", lambda value: root if value == "/acquire/data" else original_path(value))
            return module.worker_body()(plan, action, prior)
    return plan, root, run, commits


def test_fetch_and_fresh_readonly_verifier_hash_every_file_and_keep_version_stable(module, tmp_path, monkeypatch):
    plan, root, run, commits = _fixture(module, tmp_path, monkeypatch)
    report = run()
    assert report["state"] == "acquired"
    assert report["image_counts"] == {"train": 1, "test": 1}
    assert report["total_files"] == 12
    assert report["total_bytes"] == sum(row["bytes"] for row in report["files"])
    baseline_commits = len(commits)
    assert baseline_commits == 3
    verified = run("verify", report)
    assert verified["state"] == "verified" and verified["verified_files"] == 12
    assert verified["files"] == report["files"]
    assert len(commits) == baseline_commits
    again = run()
    assert again["state"] == "verified" and again["files"] == report["files"]
    assert again["total_bytes"] == report["total_bytes"]
    assert len(commits) == baseline_commits
    assert all("observed SHA256" in row["checksum_status"] for row in report["source_archives"])
    assert (root / plan["remote_root"].lstrip("/") / "test/1.png").read_bytes() == _png()


@pytest.mark.parametrize("entries, message", [
    ([("../escaped.png", b"bad")], "Unsafe"),
    ([("/escaped.png", b"bad")], "Unsafe"),
    ([("images\\escaped.png", b"bad")], "Unsafe|Unexpected"),
    ([("images/1.png", _png()), ("images/1.png", _png())], "duplicate"),
    ([("a/1.png", _png()), ("b/1.png", _png())], "duplicate"),
    ([], "every referenced"),
    ([("2.png", _png())], "Unexpected"),
    ([("1.png", b"not a PNG")], "not a PNG"),
])
def test_bad_archive_never_publishes_dataset(module, tmp_path, monkeypatch, entries, message):
    plan, root, run, commits = _fixture(module, tmp_path, monkeypatch, bad_entries=entries)
    with pytest.raises((ValueError, RuntimeError), match=message):
        run()
    assert not (root / plan["remote_root"].lstrip("/")).exists()
    assert not (tmp_path / "escaped.png").exists()


def test_pinned_metadata_checksum_mismatch_fails_before_publication(module, tmp_path, monkeypatch):
    plan, root, run, commits = _fixture(module, tmp_path, monkeypatch, metadata_bad_hash=True)
    with pytest.raises(ValueError, match="pinned metadata checksum"):
        run()
    assert not (root / plan["remote_root"].lstrip("/")).exists()
    assert commits == []


def test_existing_or_verified_wrong_content_is_rejected_without_overwrite(module, tmp_path, monkeypatch):
    plan, root, run, commits = _fixture(module, tmp_path, monkeypatch)
    report = run()
    target = root / plan["remote_root"].lstrip("/") / "train/1.png"
    target.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="checksum mismatch"):
        run("verify", report)
    with pytest.raises(ValueError, match="checksum mismatch"):
        run()
    assert target.read_bytes() == b"corrupt" and len(commits) == 3


def test_verifier_rejects_duplicate_or_escaping_paths(module, tmp_path, monkeypatch):
    _, _, run, _ = _fixture(module, tmp_path, monkeypatch)
    report = run()
    duplicate = copy.deepcopy(report)
    duplicate["files"].append(duplicate["files"][0])
    with pytest.raises(ValueError, match="Invalid dataset verification path"):
        run("verify", duplicate)
    escaping = copy.deepcopy(report)
    escaping["files"][0]["path"] = "/../../outside"
    with pytest.raises(ValueError, match="Invalid dataset verification path"):
        run("verify", escaping)


def test_cloud_options_are_cpu_bounded_and_verification_mount_is_readonly(module):
    functions, mounts = [], []
    class Volume:
        def hydrate(self):
            return None
        def with_mount_options(self, **options):
            mounts.append(options)
            return self
    class App:
        def function(self, **options):
            functions.append(options)
            def decorate(raw):
                assert raw.__closure__ is None
                return SimpleNamespace(remote=lambda *args: {"fixture": True})
            return decorate
        def run(self, **options):
            assert options == {"environment_name": "xcortex-research", "detach": False}
            return nullcontext()
    sdk = SimpleNamespace(Volume=SimpleNamespace(from_name=lambda *args, **kwargs: Volume()),
                          Image=SimpleNamespace(debian_slim=lambda **kwargs: kwargs),
                          App=lambda *args, **kwargs: App())
    assert module.run_on_modal(sdk, module.acquisition_plan(), action="verify", prior={}) == {"fixture": True}
    options = functions[0]
    assert mounts == [{"read_only": True}]
    assert set(options["volumes"]) == {"/acquire/data"}
    assert options["gpu"] is None and options["cpu"] == 1 and options["memory"] == 1024
    assert options["timeout"] == 1200 and options["retries"] == 0 and options["max_containers"] == 1
    assert options["single_use_containers"] and options["serialized"] and not options["include_source"]


@pytest.mark.parametrize("bad_response", ["status", "range", "truncated"])
def test_invalid_or_incomplete_server_byte_range_is_never_published(module, tmp_path, monkeypatch, bad_response):
    plan, root, run, commits = _fixture(module, tmp_path, monkeypatch)
    import urllib.request
    original = urllib.request.build_opener()
    class BrokenRanges:
        def open(self, request, timeout):
            response = original.open(request, timeout)
            if request.headers.get("Range"):
                if bad_response == "status":
                    response.status = 200
                elif bad_response == "range":
                    response.headers["Content-Range"] = "bytes 1-2/3"
                else:
                    contents = response.read()[:-1]
                    response.seek(0)
                    response.truncate()
                    response.write(contents)
                    response.seek(0)
            return response
    monkeypatch.setattr(urllib.request, "build_opener", lambda *args: BrokenRanges())
    with pytest.raises(RuntimeError, match="XCORTEX_PUBLIC_FETCH:train_data.zip:ValueError"):
        run()
    assert not (root / plan["remote_root"].lstrip("/")).exists() and not commits


@pytest.mark.parametrize("recover", [True, False])
def test_range_network_retries_are_bounded_and_failed_download_stays_unpublished(module, tmp_path, monkeypatch, recover):
    plan, root, run, commits = _fixture(module, tmp_path, monkeypatch)
    import urllib.error
    import urllib.request
    import time
    original = urllib.request.build_opener()
    attempts = []
    class InterruptedRanges:
        def open(self, request, timeout):
            if request.headers.get("Range") and "train_data.zip" in request.full_url:
                attempts.append(True)
                if not recover or len(attempts) < 3:
                    raise urllib.error.URLError(TimeoutError("simulated interrupted storage request"))
            return original.open(request, timeout)
    monkeypatch.setattr(urllib.request, "build_opener", lambda *args: InterruptedRanges())
    monkeypatch.setattr(time, "sleep", lambda *_: None)
    if recover:
        assert run()["state"] == "acquired"
    else:
        with pytest.raises(RuntimeError, match="train_data.zip:URLError:TimeoutError"):
            run()
        assert not (root / plan["remote_root"].lstrip("/")).exists() and not commits
    assert len(attempts) == 3


@pytest.mark.parametrize("failure", ["invalid_range", "incomplete_read"])
def test_transient_bad_range_or_incomplete_read_recovers_without_false_completion(module, tmp_path, monkeypatch, failure):
    _, _, run, _ = _fixture(module, tmp_path, monkeypatch)
    import http.client
    import time
    import urllib.request
    original = urllib.request.build_opener()
    attempts = []
    class FlakyRanges:
        def open(self, request, timeout):
            response = original.open(request, timeout)
            if request.headers.get("Range") and "train_data.zip" in request.full_url:
                attempts.append(True)
                if len(attempts) < 3:
                    if failure == "incomplete_read":
                        raise http.client.IncompleteRead(b"partial", 123)
                    response.headers["Content-Range"] = "bytes 1-2/3"
            return response
    monkeypatch.setattr(urllib.request, "build_opener", lambda *args: FlakyRanges())
    monkeypatch.setattr(time, "sleep", lambda *_: None)
    assert run()["state"] == "acquired"
    assert len(attempts) == 3


@pytest.mark.parametrize("mutate", [False, True])
def test_resume_rehashes_recorded_blocks_and_refetches_corrupt_bytes(module, tmp_path, monkeypatch, mutate):
    plan, root, run, _ = _fixture(module, tmp_path, monkeypatch)
    import time
    import urllib.error
    import urllib.request
    original = urllib.request.build_opener()
    state = {"fail_test": True, "requests": []}
    class InterruptedRun:
        def open(self, request, timeout):
            if request.headers.get("Range"):
                state["requests"].append(request.full_url)
                if "test_data.zip" in request.full_url and state["fail_test"]:
                    raise urllib.error.URLError(TimeoutError("simulated end of first run"))
            return original.open(request, timeout)
    monkeypatch.setattr(urllib.request, "build_opener", lambda *args: InterruptedRun())
    monkeypatch.setattr(time, "sleep", lambda *_: None)
    with pytest.raises(RuntimeError, match="test_data.zip:URLError"):
        run()
    staging = root / "benchmarks/chestxdet" / (".staging-" + plan["revision"] + "-ranges-v2")
    archive = staging / "train_data.zip"
    expected_digest = json.loads((staging / "train_data.zip.blocks.json").read_text())["blocks"]["0"]["sha256"]
    if mutate:
        with archive.open("r+b") as stream:
            stream.write(b"X")
    state.update(fail_test=False, requests=[])
    report = run()
    assert report["state"] == "acquired"
    train_requests = [url for url in state["requests"] if "train_data.zip" in url]
    assert len(train_requests) == int(mutate)
    assert report["source_archives"][0]["sha256"] == expected_digest
    assert run("verify", report)["state"] == "verified"
