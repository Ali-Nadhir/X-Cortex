"""Collect missing detector scores on already inspected cohorts; no threshold evaluation."""
from __future__ import annotations

import argparse
from importlib import import_module
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
CLIENT = r"D:\software\cond\envs\qwen\python.exe"
OLD_DETECTORS = {"yolo", "densenet", "resnet", "biovil", "anomalyclip", "qfae"}


def backfill_worker(plan: dict) -> dict:
    import os
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import time
    from infra.detector_union_holdout import (
        COHORT_PATH, DEVELOPMENT_PATH, HOLDOUT2_PATH, MONTGOMERY_BINARY_PATH,
        checked_holdout2_manifest,
    )
    from infra.glint_dev_eval import PROMPTS, REVISION, sha256_file, verify_assets
    from infra.modal_chestxdet_spatial import json_digest, release_cuda, write_json
    from infra.modal_detector_union import collect_detector
    from infra.modal_glint_dev import collect_glint
    from infra.modal_hint_pilot import checked_manifest
    from xcortex.cloud.account import RESEARCH_ENVIRONMENT

    started = time.perf_counter()
    data = Path("/data")
    development = json.loads((data / DEVELOPMENT_PATH / "manifest.json").read_bytes())
    montgomery = json.loads((data / MONTGOMERY_BINARY_PATH / "manifest.json").read_bytes())
    if plan["cohort"] == "holdout1":
        from infra.detector_union_holdout import checked_holdout_manifest
        manifest = checked_holdout_manifest(data / COHORT_PATH, development, montgomery)
        cohort_path = COHORT_PATH
    elif plan["cohort"] == "holdout2":
        holdout1 = json.loads((data / COHORT_PATH / "manifest.json").read_bytes())
        manifest = checked_holdout2_manifest(data / HOLDOUT2_PATH, [development, holdout1, montgomery])
        cohort_path = HOLDOUT2_PATH
    elif plan["cohort"] == "development":
        manifest = checked_manifest(data / DEVELOPMENT_PATH)
        cohort_path = DEVELOPMENT_PATH
    else:
        raise ValueError("Backfill cohort must be development, holdout1, or holdout2")
    cases = manifest["cases"]
    root = data / cohort_path / "images"
    cohort_sha = json_digest([{"id": row["id"], "sha256": row["sha256"]} for row in cases])
    out = Path("/output/detector-backfill") / plan["cohort"]
    out.mkdir(parents=True, exist_ok=True)
    modal = import_module("modal")
    output_volume = modal.Volume.from_name("xcortex-research-output", environment_name=RESEARCH_ENVIRONMENT, version=2)

    all_records, timings = [], {}
    for name in plan["detectors"]:
        target = out / f"{name}.json"
        if target.exists():
            saved = json.loads(target.read_bytes())
            if saved["cohort_sha256"] != cohort_sha or saved["detector"] != name:
                raise ValueError(f"Backfill checkpoint mismatch for {name}")
            if name == "glint" and sha256_file(out / "glint_maps.npz") != saved["maps_sha256"]:
                raise ValueError("Backfill GLINT maps failed verification")
            records = saved["records"]
            timings[name] = 0.0
        else:
            detector_started = time.perf_counter()
            if name == "glint":
                verify_assets(Path("/weights/glint_cxr"))
                records, maps_sha = collect_glint(root, cases, out)
            else:
                records = collect_detector(name, root, cases)
            if {row["case_id"] for row in records} != {row["id"] for row in cases} or len(records) != len(cases):
                raise ValueError(f"Incomplete backfill output from {name}")
            timings[name] = time.perf_counter() - detector_started
            saved = {"detector": name, "cohort_sha256": cohort_sha, "records": records}
            if name == "glint":
                saved.update(revision=REVISION, prompts=[list(row) for row in PROMPTS], maps_sha256=maps_sha)
            write_json(target, saved)
            output_volume.commit()
        print(f"{plan['cohort']} {name}: {len(records)} images, {timings[name]:.1f} s", flush=True)
        all_records.extend({"detector": name, **row} for row in records)
        release_cuda()
    result = {"state": "complete", "cohort": plan["cohort"], "cohort_sha256": cohort_sha,
              "detectors": plan["detectors"], "raw_predictions": all_records,
              "detector_seconds": timings, "worker_seconds": time.perf_counter() - started,
              "threshold_search_performed": False, "medgemma_executed": False}
    write_json(out / "result.json", result)
    output_volume.commit()
    return result


def _image(modal, glint: bool):
    if glint:
        packages = ["transformers==4.56.1", "huggingface-hub==0.34.4", "entmax==1.3"]
    else:
        packages = ["transformers==4.46.3", "huggingface-hub==0.26.2", "torchxrayvision==1.3.5",
                    "hi-ml-multimodal==0.2.2", "timm==1.0.14", "scipy==1.15.3", "scikit-image==0.24.0",
                    "pandas==2.2.3", "pydicom==3.0.2", "SimpleITK==2.4.1"]
    image = (modal.Image.debian_slim(python_version="3.10")
             .pip_install("torch==2.6.0", "torchvision==0.21.0", index_url="https://download.pytorch.org/whl/cu124")
             .pip_install("numpy==1.26.4", "Pillow==12.3.0", "safetensors==0.8.0", "pydantic==2.13.4",
                          "opencv-python-headless==4.11.0.86", "ultralytics-thop", "matplotlib==3.10.9",
                          "psutil", "polars", "nvidia-ml-py", *packages)
             .run_commands("python -m pip install --no-deps ultralytics==8.4.91")
             .env({"PYTHONPATH": "/opt/backfill", "HF_HUB_DISABLE_TELEMETRY": "1",
                   "HF_MODULES_CACHE": "/tmp/glint-modules", "TOKENIZERS_PARALLELISM": "false",
                   "ULTRALYTICS_SAFE_LOAD": "true", "YOLO_AUTOINSTALL": "false",
                   "YOLO_CONFIG_DIR": "/tmp/xcortex-ultralytics"}))
    image = image.add_local_dir(str(ROOT / "src" / "xcortex"), "/opt/backfill/xcortex",
                                ignore=["**/__pycache__/**", "**/*.pyc"])
    for name in ("modal_detector_union.py", "modal_glint_dev.py", "glint_dev_eval.py",
                 "detector_union_frozen.py", "detector_union_holdout.py", "modal_hint_pilot.py",
                 "modal_chestxdet_spatial.py", "modal_detector_backfill.py"):
        image = image.add_local_file(str(ROOT / "infra" / name), f"/opt/backfill/infra/{name}")
    return image


def invoke(plan: dict) -> dict:
    from xcortex.cloud.account import RESEARCH_ENVIRONMENT

    modal = import_module("modal")
    image = _image(modal, plan["detectors"] == ["glint"])
    weights = modal.Volume.from_name("xcortex-research-weights", environment_name=RESEARCH_ENVIRONMENT, version=2)
    data = modal.Volume.from_name("xcortex-research-data", environment_name=RESEARCH_ENVIRONMENT, version=2)
    output = modal.Volume.from_name("xcortex-research-output", environment_name=RESEARCH_ENVIRONMENT, version=2)
    app = modal.App("xcortex-detector-backfill", include_source=False)
    fn = app.function(
        image=image, volumes={"/weights": weights.with_mount_options(read_only=True),
                              "/data": data.with_mount_options(read_only=True), "/output": output},
        gpu="A100", cpu=4, memory=32768, timeout=3600, min_containers=0, max_containers=1,
        scaledown_window=2, retries=0, single_use_containers=True, serialized=True,
        include_source=False)(backfill_worker)
    with modal.enable_output(), app.run(environment_name=RESEARCH_ENVIRONMENT, detach=False):
        return fn.remote(plan)


def run_child(cohort: str, detectors: list[str]) -> int:
    from infra.modal_chestxdet_spatial import write_json
    from xcortex.cloud.account import require_account_environment, verify_workspace

    require_account_environment()
    if not detectors or len(set(detectors)) != len(detectors):
        raise ValueError("Supply a nonempty unique detector list")
    if set(detectors) - OLD_DETECTORS - {"glint"} or ("glint" in detectors and detectors != ["glint"]):
        raise ValueError("Run GLINT separately from the older framework detectors")
    modal = import_module("modal")
    print(json.dumps(verify_workspace(modal)), flush=True)
    report = invoke({"cohort": cohort, "detectors": detectors})
    target = ROOT / "temp" / "detector-backfill" / cohort
    target.mkdir(parents=True, exist_ok=True)
    write_json(target / "result.json", report)
    print(json.dumps({"state": report["state"], "cohort": cohort, "detectors": detectors,
                      "worker_seconds": report["worker_seconds"]}))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--child", action="store_true")
    parser.add_argument("--cohort", choices=("development", "holdout1", "holdout2"), required=True)
    parser.add_argument("--detectors", nargs="+", required=True)
    args = parser.parse_args()
    sys.path[:0] = [str(ROOT), str(ROOT / "src")]
    if args.child:
        return run_child(args.cohort, args.detectors)
    from xcortex.cloud.account import child_environment

    env = child_environment(root=ROOT, research_environment=True)
    env["PYTHONIOENCODING"] = "utf-8"
    command = [CLIENT, str(Path(__file__)), "--child", "--cohort", args.cohort,
               "--detectors", *args.detectors]
    return subprocess.run(command, cwd=ROOT, env=env, timeout=4500).returncode


if __name__ == "__main__":
    raise SystemExit(main())
