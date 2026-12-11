"""Acquire disjoint holdout images and evaluate the frozen detector union once."""
from __future__ import annotations

import argparse
from importlib import import_module
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
CLIENT = r"D:\software\cond\envs\qwen\python.exe"


def acquire() -> dict:
    from infra.detector_union_holdout import (
        COHORT_PATH, DEVELOPMENT_PATH, MONTGOMERY_BINARY_PATH, SEED,
        _order, checked_holdout_manifest, choose_chestxdet,
    )
    from infra.modal_chestxdet_spatial import write_json
    from infra.modal_hint_pilot import (
        CHESTXDET, MONTGOMERY_INDEX, PUBLISHER, SHENZHEN_INDEX,
        nlm_cases, save_case,
    )
    from xcortex.cloud.account import RESEARCH_ENVIRONMENT

    modal = import_module("modal")
    data = Path("/data")
    development = json.loads((data / DEVELOPMENT_PATH / "manifest.json").read_bytes())
    montgomery = json.loads((data / MONTGOMERY_BINARY_PATH / "manifest.json").read_bytes())
    root = data / COHORT_PATH
    if (root / "manifest.json").exists():
        return checked_holdout_manifest(root, development, montgomery)

    images = root / "images"
    images.mkdir(parents=True, exist_ok=True)
    chestxdet = data / CHESTXDET
    rows = json.loads((chestxdet / "metadata/ChestX_Det_test.json").read_bytes())
    excluded = {row["original_id"] for row in development["cases"] if row["source"] == "chestxdet"}
    chosen = choose_chestxdet(rows, excluded)
    cases = []
    from PIL import Image
    import io
    for row in chosen:
        raw = (chestxdet / "test" / row["file_name"]).read_bytes()
        with Image.open(io.BytesIO(raw)) as image:
            width, height = image.width, image.height
        case_id = f"cd-{_order('cd-id', row['file_name'])[:12]}.png"
        cases.append(save_case(images, {
            "id": case_id, "source": "chestxdet", "original_id": row["file_name"],
            "label": "abnormal", "gold": sorted(set(row["syms"])),
        }, raw, width, height))
    print(f"Untouched ChestX-Det positives: {len(cases)}", flush=True)

    used_montgomery = {row["original_id"] for row in development["cases"] if row["source"] == "montgomery"}
    used_montgomery |= {row["original_id"] for row in montgomery["cases"]}
    cases += nlm_cases(MONTGOMERY_INDEX, "montgomery", "mg", r"MCUCXR_\d{4}_0\.png",
                       images, 25, used_montgomery)
    print("Unused Montgomery normals: 25", flush=True)
    used_shenzhen = {row["original_id"] for row in development["cases"] if row["source"] == "shenzhen"}
    cases += nlm_cases(SHENZHEN_INDEX, "shenzhen", "sz", r"CHNCXR_\d{4}_0\.png",
                       images, 25, used_shenzhen)
    print("Unused Shenzhen normals: 25", flush=True)

    manifest = {
        "state": "complete", "selection_seed": SEED,
        "sources": {"chestxdet": "Untouched ChestX-Det test positives, official annotations",
                    "montgomery": PUBLISHER, "shenzhen": PUBLISHER},
        "label_rule": "ChestX-Det annotations are abnormal labels; NLM filename suffix _0 is normal",
        "selection_rule": "Deterministic label-stratified ChestX-Det selection after excluding all development originals; "
                          "25 remaining Montgomery normals after excluding development and binary50, and 25 Shenzhen normals "
                          "after excluding development. No detector scores were used.",
        "preprocessing": "ChestX-Det copied byte-identical; NLM grayscale, 16-bit divided by 257, "
                         "aspect preserved, longest edge 1024 Lanczos",
        "counts": {"abnormal": 60, "normal": 50, "single_label": 30, "multi_label": 30},
        "cases": cases,
    }
    write_json(root / "manifest.new", manifest)
    (root / "manifest.new").replace(root / "manifest.json")
    checked_holdout_manifest(root, development, montgomery)
    volume = modal.Volume.from_name("xcortex-research-data", environment_name=RESEARCH_ENVIRONMENT, version=2)
    volume.commit()
    print("Committed 110 disjoint, verified holdout images.", flush=True)
    return manifest


def acquire_worker() -> dict:
    from infra.modal_detector_union_holdout import acquire
    return acquire()


def holdout_worker(plan: dict) -> dict:
    import time
    from infra.detector_union_frozen import evaluate_frozen, validate_spec
    from infra.detector_union_holdout import (
        COHORT_PATH, DEVELOPMENT_PATH, MONTGOMERY_BINARY_PATH, RUN_ID, checked_holdout_manifest,
    )
    from infra.modal_chestxdet_spatial import json_digest, release_cuda, write_json
    from infra.modal_detector_union import collect_detector
    from xcortex.cloud.account import RESEARCH_ENVIRONMENT

    started = time.perf_counter()
    spec = plan["spec"]
    validate_spec(spec)
    if json_digest(spec) != plan["spec_sha256"]:
        raise ValueError("Frozen specification hash changed before holdout inference")
    modal = import_module("modal")
    volume = modal.Volume.from_name("xcortex-research-output", environment_name=RESEARCH_ENVIRONMENT, version=2)
    data = Path("/data")
    development = json.loads((data / DEVELOPMENT_PATH / "manifest.json").read_bytes())
    montgomery = json.loads((data / MONTGOMERY_BINARY_PATH / "manifest.json").read_bytes())
    manifest = checked_holdout_manifest(data / COHORT_PATH, development, montgomery)
    cases = manifest["cases"]
    root = data / COHORT_PATH / "images"
    cohort_sha = json_digest([{"id": row["id"], "sha256": row["sha256"]} for row in cases])
    out = Path("/output/detector-union") / RUN_ID
    raw_dir = out / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    all_records, timings = [], {}
    for name in spec["detectors"]:
        target = raw_dir / f"{name}.json"
        if target.exists():
            saved = json.loads(target.read_bytes())
            if (saved["cohort_sha256"] != cohort_sha or saved["detector"] != name
                    or saved["spec_sha256"] != plan["spec_sha256"]):
                raise ValueError(f"Raw holdout checkpoint mismatch for {name}")
            records = saved["records"]
            timings[name] = 0.0
        else:
            detector_started = time.perf_counter()
            records = collect_detector(name, root, cases)
            if ({row["case_id"] for row in records} != {row["id"] for row in cases}
                    or len(records) != len(cases)):
                raise ValueError(f"Incomplete holdout output from {name}")
            timings[name] = time.perf_counter() - detector_started
            write_json(target, {"detector": name, "cohort_sha256": cohort_sha,
                                "spec_sha256": plan["spec_sha256"], "records": records})
            volume.commit()
        print(f"{name}: {len(records)} holdout images, {timings[name]:.1f} s", flush=True)
        all_records.extend({"detector": name, **row} for row in records)
        release_cuda()

    truth = {row["id"]: row["label"] for row in cases}
    metrics = evaluate_frozen(all_records, truth, spec)
    result = {
        "state": "complete", "run_id": RUN_ID, "heldout": True,
        "cohort_sha256": cohort_sha, "spec_sha256": plan["spec_sha256"], "spec": spec,
        "detectors": list(spec["detectors"]), "raw_predictions": all_records, "metrics": metrics,
        "cohort_counts": manifest["counts"],
        "disjointness": "Source/original IDs and normalized SHA256 disjoint from hint120-v1 and Montgomery binary50-v1",
        "detector_seconds": timings, "worker_seconds": time.perf_counter() - started,
        "threshold_search_performed": False, "medgemma_executed": False, "medsiglip_executed": False,
    }
    write_json(out / "detectors.json", result)
    volume.commit()
    return result


def invoke(plan: dict) -> dict:
    from xcortex.cloud.account import RESEARCH_ENVIRONMENT

    modal = import_module("modal")
    image = (modal.Image.debian_slim(python_version="3.10")
             .pip_install("torch==2.6.0", "torchvision==0.21.0", index_url="https://download.pytorch.org/whl/cu124")
             .pip_install("numpy==1.26.4", "Pillow==12.3.0", "scipy==1.15.3", "scikit-image==0.24.0",
                          "pandas==2.2.3", "transformers==4.46.3", "huggingface-hub==0.26.2",
                          "torchxrayvision==1.3.5", "hi-ml-multimodal==0.2.2", "timm==1.0.14",
                          "pydicom==3.0.2", "SimpleITK==2.4.1", "safetensors==0.8.0", "pydantic==2.13.4",
                          "opencv-python-headless==4.11.0.86", "ultralytics-thop",
                          "psutil", "polars", "nvidia-ml-py")
             .run_commands("python -m pip install --no-deps ultralytics==8.4.91")
             .env({"PYTHONPATH": "/opt/union", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                   "HF_HUB_DISABLE_TELEMETRY": "1", "ULTRALYTICS_SAFE_LOAD": "true",
                   "YOLO_AUTOINSTALL": "false", "YOLO_CONFIG_DIR": "/tmp/xcortex-ultralytics"}))
    image = image.add_local_dir(str(ROOT / "src" / "xcortex"), "/opt/union/xcortex",
                                ignore=["**/__pycache__/**", "**/*.pyc"])
    for name in ("modal_detector_union.py", "modal_detector_union_holdout.py", "detector_union_holdout.py",
                 "detector_union_frozen.py", "detector_union_eval.py", "modal_hint_pilot.py",
                 "modal_chestxdet_spatial.py"):
        image = image.add_local_file(str(ROOT / "infra" / name), f"/opt/union/infra/{name}")

    data = modal.Volume.from_name("xcortex-research-data", environment_name=RESEARCH_ENVIRONMENT, version=2)
    weights = modal.Volume.from_name("xcortex-research-weights", environment_name=RESEARCH_ENVIRONMENT, version=2)
    output = modal.Volume.from_name("xcortex-research-output", environment_name=RESEARCH_ENVIRONMENT, version=2)
    app = modal.App("xcortex-detector-union-holdout", include_source=False)
    acquire_fn = app.function(image=image, volumes={"/data": data}, cpu=2, memory=4096, timeout=1200,
                              min_containers=0, max_containers=1, scaledown_window=2, retries=0,
                              single_use_containers=True, serialized=True, include_source=False)(acquire_worker)
    validate_fn = app.function(
        image=image,
        volumes={"/data": data.with_mount_options(read_only=True),
                 "/weights": weights.with_mount_options(read_only=True), "/output": output},
        gpu="A100", cpu=4, memory=16384, timeout=1800, min_containers=0, max_containers=1,
        scaledown_window=2, retries=0, single_use_containers=True, serialized=True,
        include_source=False)(holdout_worker)
    with modal.enable_output(), app.run(environment_name=RESEARCH_ENVIRONMENT, detach=False):
        manifest = acquire_fn.remote()
        report = validate_fn.remote(plan)
    return {"manifest": manifest, "report": report}


def run_child() -> int:
    from infra.detector_union_frozen import load_spec
    from infra.modal_chestxdet_spatial import json_digest, write_json
    from xcortex.cloud.account import require_account_environment, verify_workspace

    require_account_environment()
    modal = import_module("modal")
    print(json.dumps(verify_workspace(modal)), flush=True)
    spec = load_spec()
    result = invoke({"spec": spec, "spec_sha256": json_digest(spec)})
    target = ROOT / "temp" / "detector-union-holdout"
    target.mkdir(parents=True, exist_ok=True)
    write_json(target / "manifest.json", result["manifest"])
    write_json(target / "detectors.json", result["report"])
    metrics = result["report"]["metrics"]
    print(json.dumps({"state": result["report"]["state"], "heldout": result["report"]["heldout"],
                      "worker_seconds": result["report"]["worker_seconds"],
                      "union": metrics["union"], "coverage_union": metrics["coverage_union"],
                      "locations": {key: value for key, value in metrics["locations"].items()
                                    if key != "boxes_per_image"}}))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--child", action="store_true")
    args = parser.parse_args()
    sys.path[:0] = [str(ROOT), str(ROOT / "src")]
    if args.child:
        return run_child()
    from xcortex.cloud.account import child_environment

    env = child_environment(root=ROOT, research_environment=True)
    env["PYTHONIOENCODING"] = "utf-8"
    return subprocess.run([CLIENT, str(Path(__file__)), "--child"], cwd=ROOT, env=env, timeout=2400).returncode


if __name__ == "__main__":
    raise SystemExit(main())
