"""Fetch exactly three public detector files directly into research storage."""
from __future__ import annotations

import json
from pathlib import Path, PureWindowsPath
from urllib.parse import urlsplit


ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = "xcortex-research-weights"
_HOSTS = {"raw.githubusercontent.com", "openaipublic.azureedge.net", "github.com"}


def _public_plan(manifest):
    anomaly = json.loads((ROOT / "weights/anomalyclip/manifest.json").read_text(encoding="utf-8"))
    downloads = json.loads((ROOT / "weights/download_manifest.json").read_text(encoding="utf-8"))
    sources = [{"path": "/anomalyclip/" + item["filename"], "url": item["url"],
                "bytes": item["size_bytes"], "sha256": item["sha256"]} for item in anomaly["artifacts"]]
    detector = downloads["detector"]
    sources.append({"path": "/torchxrayvision/" + PureWindowsPath(detector["path"]).name,
                    "url": detector["source"], "bytes": detector["bytes"], "sha256": detector["sha256"]})
    required = {"/anomalyclip/epoch_15.pth", "/anomalyclip/ViT-L-14-336px.pt",
                "/torchxrayvision/nih-pc-chex-mimic_ch-google-openi-kaggle-densenet121-d121-tw-lr001-rot45-tr15-sc15-seed0-best.pt"}
    if len(sources) != 3 or {row["path"] for row in sources} != required:
        raise ValueError("Public transfer is restricted to the three declared detector files")
    expected = {(row["volume"], row["remote_path"]): row for row in manifest["files"]}
    for row in sources:
        parsed = urlsplit(row["url"])
        asset = expected.get((WEIGHTS, row["path"]))
        if (parsed.scheme != "https" or parsed.hostname not in _HOSTS or parsed.username or parsed.password
                or parsed.query or parsed.fragment or asset is None or asset["bytes"] != row["bytes"]
                or asset["sha256"] != row["sha256"]):
            raise ValueError("Public source and prepared asset manifest disagree")
    return sources


def fetch_public_on_cpu(sdk, volumes, manifest, *, uploader_stopped=False):
    """Caller verifies identity and stops every other weight-volume writer first.

    Failures are returned by class only so the regular local uploader can resume.
    """
    if uploader_stopped is not True:
        raise RuntimeError("Stop the main uploader before public artifact publication")
    plan = _public_plan(manifest)

    def fetch_detector_files(items):
        import hashlib
        import importlib
        import os
        import stat
        import tempfile
        import time
        import urllib.request
        from pathlib import Path, PurePosixPath
        from urllib.parse import urlsplit

        root = Path("/fetch/weights")
        allowed = {"/anomalyclip/epoch_15.pth", "/anomalyclip/ViT-L-14-336px.pt",
                   "/torchxrayvision/nih-pc-chex-mimic_ch-google-openi-kaggle-densenet121-d121-tw-lr001-rot45-tr15-sc15-seed0-best.pt"}
        hosts = {"raw.githubusercontent.com", "openaipublic.azureedge.net", "github.com",
                 "release-assets.githubusercontent.com", "objects.githubusercontent.com"}
        deadline = time.monotonic() + 570

        class PublicRedirect(urllib.request.HTTPRedirectHandler):
            def redirect_request(self, request, fp, code, message, headers, newurl):
                parsed = urlsplit(newurl)
                if parsed.scheme != "https" or parsed.hostname not in hosts or parsed.username or parsed.password:
                    raise ValueError("Public artifact redirect is not allowlisted")
                return super().redirect_request(request, fp, code, message, headers, newurl)

        opener = urllib.request.build_opener(PublicRedirect())
        records = []
        for item in items:
            stage = None
            path = item["path"]
            try:
                parsed = urlsplit(item["url"])
                if (path not in allowed or parsed.scheme != "https" or parsed.hostname not in hosts
                        or parsed.username or parsed.password or parsed.query or parsed.fragment):
                    raise ValueError("Unauthorized public artifact")
                target = root.joinpath(*PurePosixPath(path).parts[1:])
                target.parent.mkdir(parents=True, exist_ok=True)
                if not target.parent.resolve().is_relative_to(root.resolve()):
                    raise ValueError("Artifact path escapes its volume")
                if target.exists() or target.is_symlink():
                    if not stat.S_ISREG(target.lstat().st_mode):
                        raise ValueError("Existing artifact is not a regular file")
                    digest = hashlib.sha256()
                    with target.open("rb") as stream:
                        while chunk := stream.read(4 * 1024 * 1024):
                            if time.monotonic() > deadline:
                                raise TimeoutError("Public artifact time limit reached")
                            digest.update(chunk)
                    if target.stat().st_size != item["bytes"] or digest.hexdigest() != item["sha256"]:
                        raise ValueError("Refusing to overwrite mismatched existing artifact")
                    records.append({"path": path, "status": "existing_verified", "bytes": item["bytes"], "sha256": digest.hexdigest()})
                    continue
                descriptor, temporary = tempfile.mkstemp(prefix=".xcortex-fetch-", suffix=".partial", dir=target.parent)
                stage = Path(temporary)
                digest, size = hashlib.sha256(), 0
                request = urllib.request.Request(item["url"], headers={"User-Agent": "xcortex-research-transfer"})
                with os.fdopen(descriptor, "wb") as output, opener.open(request, timeout=30) as response:
                    while True:
                        if time.monotonic() > deadline:
                            raise TimeoutError("Public artifact time limit reached")
                        chunk = response.read(1024 * 1024)
                        if not chunk:
                            break
                        size += len(chunk)
                        if size > item["bytes"]:
                            raise ValueError("Public artifact exceeds expected size")
                        digest.update(chunk)
                        output.write(chunk)
                    output.flush()
                    os.fsync(output.fileno())
                if size != item["bytes"] or digest.hexdigest() != item["sha256"]:
                    raise ValueError("Public artifact checksum mismatch")
                # Exclusive-writer coordination is mandatory; never replace an existing destination.
                if target.exists() or target.is_symlink():
                    raise FileExistsError("Artifact appeared during staged download")
                os.replace(stage, target)
                stage = None
                records.append({"path": path, "status": "downloaded_verified", "bytes": size, "sha256": digest.hexdigest()})
            except Exception as exc:
                records.append({"path": path, "status": "failed", "error_type": type(exc).__name__})
            finally:
                if stage is not None:
                    stage.unlink(missing_ok=True)
        importlib.import_module("modal").Volume.from_name(
            "xcortex-research-weights", environment_name="xcortex-research",
            create_if_missing=False, version=2,
        ).commit()
        return records

    app = sdk.App("xcortex-public-detector-transfer", include_source=False)
    fetcher = app.function(
        image=sdk.Image.debian_slim(python_version="3.10"),
        volumes={"/fetch/weights": volumes[WEIGHTS]}, gpu=None, cpu=1, memory=512,
        timeout=600, min_containers=0, max_containers=1, scaledown_window=2,
        retries=0, single_use_containers=True, serialized=True, include_source=False,
    )(fetch_detector_files)
    with app.run(environment_name="xcortex-research", detach=False):
        records = fetcher.remote(plan)
    expected = {row["path"]: row for row in plan}
    if (not isinstance(records, list) or len(records) != 3
            or {row.get("path") for row in records} != set(expected)):
        raise ValueError("Public transfer returned incomplete artifact coverage")
    for row in records:
        if row.get("status") == "failed":
            continue
        source = expected[row["path"]]
        if (row.get("status") not in {"existing_verified", "downloaded_verified"}
                or row.get("bytes") != source["bytes"] or row.get("sha256") != source["sha256"]):
            raise ValueError("Public transfer returned a mismatched digest")
    return {"files": records, "downloaded_files": sum(row["status"] == "downloaded_verified" for row in records),
            "failed_files": sum(row["status"] == "failed" for row in records), "gpu_functions_started": 0}
