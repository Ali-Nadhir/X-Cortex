"""Fetch the approved ChestX-Det spatial detector assets directly on Modal."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from importlib import import_module
import json
import os
from pathlib import Path
import subprocess
import sys
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
CLIENT = r"D:\software\cond\envs\qwen\python.exe"
WEIGHTS = "xcortex-research-weights"

# Publisher revision and byte count are pinned along with every file digest.
ASSETS = (
    ("qfae/chest.pth", "ebayar/QFAE-checkpoints", "6b6dd71568eb8136c0770e8b83c456278ae3bfd4",
     "chest/last_ckpt.pth", 1424674106, "c91a10cf84931b9c142d45c0e5134432282a40d8d9a0b551a988474d5ed7ae70"),
    ("qfae/mae.safetensors", "timm/vit_large_patch16_224.mae", "126727e9b8ccd632d08a0d75fff095017c225e54",
     "model.safetensors", 1213234508, "d58a1a547a07c3c41917c23069dcaadab6f469a8cf793a3cba5fe404c344ab68"),
    ("vindr_yolov8s/best.pt", "nguyenphanvietnhat/chest-xray-yolov8-detection", "e924f6703fdbf999f2aba6a39c985f3744793f63",
     "best.pt", 22610410, "005c47688c5f806b533fa3f2ed92caeb57f6d4f70de71831e505339a08c28459"),
    ("medsam_vit_b/pytorch_model.bin", "wanglab/medsam-vit-base", "de8488bca37bb1d4fb190f612c516126d739ce3b",
     "pytorch_model.bin", 375045749, "0ef67838fba16f16c0e308eaf7a3ae6fbf4fe8e13d7a120ca932671ed9c47db0"),
    ("medsam_vit_b/config.json", "wanglab/medsam-vit-base", "de8488bca37bb1d4fb190f612c516126d739ce3b",
     "config.json", 6517, "930245d4ff7203cc9c10a69dba5a87c251a0be79a8b1448eea7412d4a0ef1432"),
    ("medsam_vit_b/preprocessor_config.json", "wanglab/medsam-vit-base", "de8488bca37bb1d4fb190f612c516126d739ce3b",
     "preprocessor_config.json", 466, "225545a743c654e3c495ec6f545a0eaba57c8ba3fbbd8483b3cb1c0fc58db517"),
)
DINO = ("qfae/dinov2.safetensors", "timm/vit_large_patch14_reg4_dinov2.lvd142m",
        "f3c408e77602bb412aa65fb03dfa0d5f95cb3832", "model.safetensors", 1217515128,
        "c893d72294d4c327e631ff92f428dbc14c4f93cb5581b6c5f9d89bb5d17def27")


def _matches(path: Path, expected_size: int, expected_digest: str) -> bool:
    if not path.is_file() or path.is_symlink() or path.stat().st_size != expected_size:
        return False
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(4 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest() == expected_digest


def fetch_one(root: Path, asset: tuple, opener=urlopen) -> dict:
    relative, repo, revision, filename, size, expected = asset
    path = root / relative
    if root.resolve() not in path.resolve().parents:
        raise ValueError("Weight path escapes the volume")
    info = {"path": relative, "repo": repo, "revision": revision, "bytes": size, "sha256": expected}
    if path.exists() or path.is_symlink():
        if not _matches(path, size, expected):
            raise ValueError(f"Existing file differs from publisher manifest: {relative}")
        return {**info, "status": "existing_verified"}

    path.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://huggingface.co/{repo}/resolve/{revision}/{filename}"
    stage = path.with_name(f".{path.name}.{os.getpid()}.partial")
    digest, count = hashlib.sha256(), 0
    try:
        with opener(url, timeout=60) as response, stage.open("wb") as output:
            while chunk := response.read(4 * 1024 * 1024):
                count += len(chunk)
                if count > size:
                    raise ValueError(f"Download exceeds expected size: {relative}")
                digest.update(chunk)
                output.write(chunk)
        if count != size or digest.hexdigest() != expected:
            raise ValueError(f"Download did not match size and hash: {relative}")
        if path.exists() or path.is_symlink():
            raise FileExistsError(relative)
        stage.replace(path)
    finally:
        stage.unlink(missing_ok=True)
    return {**info, "status": "downloaded_verified"}


def fetch_worker(assets):
    from infra.modal_detector_assets import WEIGHTS, fetch_one
    from xcortex.cloud.account import RESEARCH_ENVIRONMENT

    root = Path("/weights")
    modal = import_module("modal")
    volume = modal.Volume.from_name(WEIGHTS, environment_name=RESEARCH_ENVIRONMENT, version=2)
    records = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = [pool.submit(fetch_one, root, asset) for asset in assets]
        for asset, future in zip(assets, futures, strict=True):
            try:
                record = future.result()
            except Exception as exc:
                record = {"path": asset[0], "status": "failed", "error_type": type(exc).__name__}
            print(json.dumps(record), flush=True)
            records.append(record)
    volume.commit()
    return {"files": records, "inference_executed": False}


def run_assets(modal, assets):
    from xcortex.cloud.account import RESEARCH_ENVIRONMENT

    image = (modal.Image.debian_slim(python_version="3.10")
             .env({"PYTHONPATH": "/opt/xcortex"})
             .add_local_file(str(Path(__file__)), "/opt/xcortex/infra/modal_detector_assets.py")
             .add_local_dir(str(ROOT / "src" / "xcortex" / "cloud"), "/opt/xcortex/xcortex/cloud",
                            ignore=["**/__pycache__/**", "**/*.pyc"]))
    volume = modal.Volume.from_name(WEIGHTS, environment_name=RESEARCH_ENVIRONMENT,
                                    version=2, create_if_missing=False)
    app = modal.App("xcortex-spatial-weights", include_source=False)
    fetch = app.function(image=image, volumes={"/weights": volume}, cpu=2, memory=1024,
                         timeout=1200, max_containers=1, retries=0, serialized=True,
                         include_source=False, scaledown_window=2)(fetch_worker)
    with modal.enable_output(), app.run(environment_name=RESEARCH_ENVIRONMENT, detach=False):
        return fetch.remote(assets)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only-dino", action="store_true")
    parser.add_argument("--child", action="store_true")
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT / "src"))
    from xcortex.cloud.account import child_environment, require_account_environment, verify_workspace

    if not args.child:
        env = child_environment(root=ROOT, research_environment=True)
        env["PYTHONIOENCODING"] = "utf-8"
        return subprocess.run([CLIENT, str(Path(__file__)), "--child", *(["--only-dino"] if args.only_dino else [])],
                              cwd=ROOT, env=env, timeout=1500).returncode
    require_account_environment()
    modal = import_module("modal")
    print(json.dumps(verify_workspace(modal)), flush=True)
    result = run_assets(modal, (DINO,) if args.only_dino else ASSETS)
    out = ROOT / "temp" / "chestxdet-spatial"
    out.mkdir(parents=True, exist_ok=True)
    receipt = "dino-assets.json" if args.only_dino else "spatial-assets.json"
    (out / receipt).write_text(json.dumps({**result}, indent=2) + "\n", encoding="utf-8")
    return int(any(row["status"] == "failed" for row in result["files"]))


if __name__ == "__main__":
    raise SystemExit(main())
