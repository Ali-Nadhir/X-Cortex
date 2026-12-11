"""Acquire the fixed Montgomery binary pilot directly on the research volume."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
from importlib import import_module
import io
import json
from pathlib import Path
import re
import subprocess
import sys
import time
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
CLIENT = r"D:\software\cond\envs\qwen\python.exe"
COHORT_PATH = Path("benchmarks/montgomery-cxr/binary50-v1")
VOLUME = "xcortex-research-data"
SOURCE = ("https://data.lhncbc.nlm.nih.gov/public/Tuberculosis-Chest-X-ray-Datasets/"
          "Montgomery-County-CXR-Set/MontgomerySet/CXR_png/")
PUBLISHER = "https://lhncbc.nlm.nih.gov/LHC-publications/pubs/TuberculosisChestXrayDatasets.html"
SEED = "xcortex-binary50-v1"
PREPROCESSING = "Grayscale PNG; 16-bit samples divided by 257 if present; aspect preserved; longest edge 1024 with Lanczos"


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def selected_cases(index: bytes) -> list[dict]:
    names = set(re.findall(rb"MCUCXR_\d{4}_[01]\.png", index))
    totals = Counter(name[-5:-4] for name in names)
    if totals != {b"0": 80, b"1": 58}:
        raise ValueError("Official index does not contain the released 80 normals and 58 abnormal images")
    order = lambda name: sha256(SEED.encode() + b":" + name)
    chosen = [name for group in (b"0", b"1")
              for name in sorted((n for n in names if n[-5:-4] == group), key=order)[:25]]
    return [{"id": f"case-{order(name)[:12]}.png", "original_id": name.decode(),
             "label": "normal" if name[-5:-4] == b"0" else "abnormal"}
            for name in sorted(chosen, key=order)]


def fetch(url: str, limit: int) -> bytes:
    for attempt in range(3):
        try:
            with urlopen(url, timeout=30) as response:
                data = response.read(limit + 1)
                expected_size = response.headers.get("Content-Length")
                if not data or len(data) > limit or (expected_size and len(data) != int(expected_size)):
                    raise OSError(f"Incomplete or oversized NLM response for {url.rsplit('/', 1)[-1]}")
                return data
        except OSError:
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)
    raise AssertionError("Download retry loop ended unexpectedly")


def save_case(root: Path, case: dict) -> dict:
    import numpy as np
    from PIL import Image

    original = fetch(SOURCE + case["original_id"], 25 * 1024 * 1024)
    with Image.open(io.BytesIO(original)) as image:
        if image.format != "PNG" or not all(1 <= n < 10000 for n in image.size):
            raise ValueError(f"Unexpected image format or dimensions: {case['original_id']}")
        source_size = image.size
        source_mode = image.mode
        if source_mode == "L":
            rgb = image.copy()
        elif source_mode in {"I;16", "I;16B", "I;16L", "I"}:
            pixels = np.asarray(image)
            if pixels.min() < 0 or pixels.max() > 65535:
                raise ValueError(f"Unexpected intensity range: {case['original_id']}")
            rgb = Image.fromarray(np.rint(pixels / 257).astype(np.uint8))
        else:
            raise ValueError(f"Unexpected source mode {source_mode}: {case['original_id']}")
        if rgb.getextrema()[0] == rgb.getextrema()[1]:
            raise ValueError(f"Flat input image: {case['original_id']}")
        rgb.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
        normalized = io.BytesIO()
        rgb.save(normalized, format="PNG")
    data = normalized.getvalue()
    path = root / case["id"]
    staged = path.with_suffix(".tmp")
    staged.write_bytes(data)
    staged.replace(path)
    return {**case, "sha256": sha256(data), "width": rgb.width, "height": rgb.height,
            "source_sha256": sha256(original), "source_bytes": len(original),
            "source_size": source_size, "source_mode": source_mode}


def checked_manifest(root: Path) -> dict:
    manifest = json.loads((root / "manifest.json").read_bytes())
    cases = manifest["cases"]
    if (manifest["state"] != "complete" or manifest["selection_seed"] != SEED
            or Counter(row["label"] for row in cases) != {"normal": 25, "abnormal": 25}
            or len({row["id"] for row in cases}) != 50
            or len({row["sha256"] for row in cases}) != 50):
        raise ValueError("Stored cohort is not the fixed 25 normal / 25 abnormal set")
    for case in cases:
        if (not re.fullmatch(r"case-[0-9a-f]{12}\.png", case["id"])
                or sha256((root / "images" / case["id"]).read_bytes()) != case["sha256"]):
            raise ValueError("Stored cohort image failed verification")
    return manifest


def acquire(volume) -> dict:
    root = Path("/data") / COHORT_PATH
    if (root / "manifest.json").exists():
        return checked_manifest(root)
    index = fetch(SOURCE + "index.html", 128 * 1024)
    cases = selected_cases(index)
    images = root / "images"
    images.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=5) as pool:
        rows = list(pool.map(lambda case: save_case(images, case), cases))
    manifest = {"state": "complete", "source": PUBLISHER, "source_index": SOURCE + "index.html",
                "source_index_sha256": sha256(index), "selection_seed": SEED, "selection_counts": {"normal": 25, "abnormal": 25},
                "label_rule": "Montgomery released filename suffix _0 is normal, _1 has tuberculosis-consistent abnormalities",
                "image_preprocessing": PREPROCESSING, "cases": rows}
    stage = root / "manifest.new"
    stage.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    stage.replace(root / "manifest.json")
    checked_manifest(root)
    volume.commit()
    print("Verified and committed 50 Montgomery images.", flush=True)
    return manifest


def worker():
    from infra.modal_binary_cohort import VOLUME, acquire
    from xcortex.cloud.account import RESEARCH_ENVIRONMENT

    modal = import_module("modal")
    return acquire(modal.Volume.from_name(VOLUME, environment_name=RESEARCH_ENVIRONMENT, version=2))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--child", action="store_true")
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT / "src"))
    from xcortex.cloud.account import RESEARCH_ENVIRONMENT, child_environment, require_account_environment, verify_workspace

    if not args.child:
        env = child_environment(root=ROOT, research_environment=True)
        env["PYTHONIOENCODING"] = "utf-8"
        return subprocess.run([CLIENT, str(Path(__file__)), "--child"], cwd=ROOT, env=env, timeout=850).returncode
    require_account_environment()
    modal = import_module("modal")
    print(json.dumps(verify_workspace(modal)), flush=True)
    image = (modal.Image.debian_slim(python_version="3.10")
             .pip_install("Pillow==12.3.0", "pydantic==2.13.4", "numpy==1.26.4")
             .env({"PYTHONPATH": "/opt/pilot", "HF_HUB_OFFLINE": "1",
                   "TRANSFORMERS_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1"})
             .add_local_file(str(Path(__file__)), "/opt/pilot/infra/modal_binary_cohort.py")
             .add_local_dir(str(ROOT / "src/xcortex/cloud"), "/opt/pilot/xcortex/cloud",
                            ignore=["**/__pycache__/**", "**/*.pyc"]))
    volume = modal.Volume.from_name(VOLUME, environment_name=RESEARCH_ENVIRONMENT, version=2)
    app = modal.App("xcortex-binary-cohort", include_source=False)
    fn = app.function(image=image, volumes={"/data": volume}, cpu=3, memory=4096, timeout=540,
                      min_containers=0, max_containers=1, retries=0, scaledown_window=2,
                      serialized=True, include_source=False)(worker)
    with modal.enable_output(), app.run(environment_name=RESEARCH_ENVIRONMENT, detach=False):
        result = fn.remote()
    local = ROOT / "temp/binary50"
    local.mkdir(parents=True, exist_ok=True)
    (local / "manifest.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
