"""Evaluate frozen pooled-development YOLO+GLINT on a third disjoint holdout."""
from __future__ import annotations

import argparse
from importlib import import_module
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
CLIENT = r"D:\software\cond\envs\qwen\python.exe"
SPEC_PATH = ROOT / "configs" / "detector-union-candidate-v3.json"


def acquire() -> dict:
    from infra.detector_union_holdout import (
        COHORT_PATH, DEVELOPMENT_PATH, HOLDOUT2_PATH, HOLDOUT3_PATH, HOLDOUT3_SEED,
        MONTGOMERY_BINARY_PATH, _order, checked_holdout3_manifest, choose_chestxdet,
    )
    from infra.modal_chestxdet_spatial import write_json
    from infra.modal_hint_pilot import CHESTXDET, PUBLISHER, SHENZHEN_INDEX, nlm_cases, save_case
    from xcortex.cloud.account import RESEARCH_ENVIRONMENT

    modal = import_module("modal")
    data = Path("/data")
    old_paths = (DEVELOPMENT_PATH, COHORT_PATH, HOLDOUT2_PATH, MONTGOMERY_BINARY_PATH)
    previous = [json.loads((data / path / "manifest.json").read_bytes()) for path in old_paths]
    root = data / HOLDOUT3_PATH
    if (root / "manifest.json").exists():
        return checked_holdout3_manifest(root, previous)

    images = root / "images"
    images.mkdir(parents=True, exist_ok=True)
    chestxdet = data / CHESTXDET
    rows = json.loads((chestxdet / "metadata/ChestX_Det_test.json").read_bytes())
    excluded = {row["original_id"] for old in previous for row in old["cases"]
                if row.get("source", "montgomery") == "chestxdet"}
    chosen = choose_chestxdet(rows, excluded, seed=HOLDOUT3_SEED, single_count=28, multi_count=32)
    cases = []
    from PIL import Image
    import io
    for row in chosen:
        raw = (chestxdet / "test" / row["file_name"]).read_bytes()
        with Image.open(io.BytesIO(raw)) as image:
            width, height = image.width, image.height
        case_id = f"cd-{_order('cd-id', row['file_name'], HOLDOUT3_SEED)[:12]}.png"
        cases.append(save_case(images, {
            "id": case_id, "source": "chestxdet", "original_id": row["file_name"],
            "label": "abnormal", "gold": sorted(set(row["syms"])),
        }, raw, width, height))
    print(f"New ChestX-Det positives: {len(cases)}", flush=True)

    used_shenzhen = {row["original_id"] for old in previous for row in old["cases"]
                     if row.get("source", "montgomery") == "shenzhen"}
    cases += nlm_cases(SHENZHEN_INDEX, "shenzhen", "sz", r"CHNCXR_\d{4}_0\.png",
                       images, 50, used_shenzhen)
    print("Unused Shenzhen normals: 50", flush=True)
    manifest = {
        "state": "complete", "selection_seed": HOLDOUT3_SEED,
        "sources": {"chestxdet": "New ChestX-Det test positives, official annotations", "shenzhen": PUBLISHER},
        "label_rule": "ChestX-Det annotations are abnormal labels; Shenzhen filename suffix _0 is normal",
        "selection_rule": "Deterministic selection of all remaining 28 single-label and 32 multi-label ChestX-Det positives "
                          "after excluding all three inspected cohorts; 50 Shenzhen normals after the same exclusions. "
                          "The 28/32 split was fixed before inference because only 28 single-label positives remained. No detector scores were used.",
        "preprocessing": "ChestX-Det copied byte-identical; Shenzhen grayscale, 16-bit divided by 257, "
                         "aspect preserved, longest edge 1024 Lanczos",
        "counts": {"abnormal": 60, "normal": 50, "single_label": 28, "multi_label": 32},
        "cases": cases,
    }
    write_json(root / "manifest.new", manifest)
    (root / "manifest.new").replace(root / "manifest.json")
    checked_holdout3_manifest(root, previous)
    volume = modal.Volume.from_name("xcortex-research-data", environment_name=RESEARCH_ENVIRONMENT, version=2)
    volume.commit()
    print("Committed 110 disjoint, verified holdout-3 images.", flush=True)
    return manifest


def acquire_worker() -> dict:
    from infra.modal_detector_union_v3_holdout import acquire
    return acquire()


def holdout_worker(plan: dict) -> dict:
    import os
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import time
    from infra.detector_union_frozen import evaluate_frozen, validate_spec
    from infra.detector_union_holdout import (
        COHORT_PATH, DEVELOPMENT_PATH, HOLDOUT2_PATH, HOLDOUT3_PATH, HOLDOUT3_RUN_ID,
        MONTGOMERY_BINARY_PATH, checked_holdout3_manifest,
    )
    from infra.glint_dev_eval import PROMPTS, REVISION, sha256_file, verify_assets
    from infra.modal_chestxdet_spatial import json_digest, release_cuda, write_json
    from infra.modal_detector_union import collect_detector
    from infra.modal_glint_dev import collect_glint
    from xcortex.cloud.account import RESEARCH_ENVIRONMENT

    started = time.perf_counter()
    spec = plan["spec"]
    validate_spec(spec)
    if json_digest(spec) != plan["spec_sha256"]:
        raise ValueError("Frozen v3 specification changed before holdout inference")
    if spec["detectors"]["glint"]["revision"] != REVISION or spec["detectors"]["glint"]["prompts"] != dict(PROMPTS):
        raise ValueError("GLINT asset or prompt bank differs from the frozen configuration")
    modal = import_module("modal")
    output_volume = modal.Volume.from_name("xcortex-research-output", environment_name=RESEARCH_ENVIRONMENT, version=2)
    data = Path("/data")
    old_paths = (DEVELOPMENT_PATH, COHORT_PATH, HOLDOUT2_PATH, MONTGOMERY_BINARY_PATH)
    previous = [json.loads((data / path / "manifest.json").read_bytes()) for path in old_paths]
    manifest = checked_holdout3_manifest(data / HOLDOUT3_PATH, previous)
    cases = manifest["cases"]
    root = data / HOLDOUT3_PATH / "images"
    cohort_sha = json_digest([{"id": row["id"], "sha256": row["sha256"]} for row in cases])
    out = Path("/output/detector-union") / HOLDOUT3_RUN_ID
    out.mkdir(parents=True, exist_ok=True)

    all_records, timings = [], {}
    for name in spec["detectors"]:
        target = out / f"{name}.json"
        if target.exists():
            saved = json.loads(target.read_bytes())
            if (saved["cohort_sha256"] != cohort_sha or saved["detector"] != name
                    or saved["spec_sha256"] != plan["spec_sha256"]):
                raise ValueError(f"Raw holdout-3 checkpoint mismatch for {name}")
            if name == "glint" and sha256_file(out / "glint_maps.npz") != saved["maps_sha256"]:
                raise ValueError("Saved holdout-3 GLINT maps failed verification")
            records = saved["records"]
            timings[name] = 0.0
        else:
            detector_started = time.perf_counter()
            if name == "glint":
                verify_assets(Path("/weights/glint_cxr"))
                records, maps_sha = collect_glint(root, cases, out)
            else:
                records = collect_detector(name, root, cases)
            if ({row["case_id"] for row in records} != {row["id"] for row in cases}
                    or len(records) != len(cases)):
                raise ValueError(f"Incomplete holdout-3 output from {name}")
            timings[name] = time.perf_counter() - detector_started
            saved = {"detector": name, "cohort_sha256": cohort_sha,
                     "spec_sha256": plan["spec_sha256"], "records": records}
            if name == "glint":
                saved.update(revision=REVISION, prompts=[list(row) for row in PROMPTS], maps_sha256=maps_sha)
            write_json(target, saved)
            output_volume.commit()
        print(f"{name}: {len(records)} holdout-3 images, {timings[name]:.1f} s", flush=True)
        all_records.extend({"detector": name, **row} for row in records)
        release_cuda()

    truth = {row["id"]: row["label"] for row in cases}
    metrics = evaluate_frozen(all_records, truth, spec)
    result = {
        "state": "complete", "run_id": HOLDOUT3_RUN_ID, "heldout": True, "holdout_index": 3,
        "cohort_sha256": cohort_sha, "spec_sha256": plan["spec_sha256"], "spec": spec,
        "detectors": list(spec["detectors"]), "raw_predictions": all_records, "metrics": metrics,
        "cohort_counts": manifest["counts"],
        "disjointness": "Source/original IDs and normalized SHA256 disjoint from all three inspected cohorts and Montgomery binary50",
        "detector_seconds": timings, "worker_seconds": time.perf_counter() - started,
        "threshold_search_performed": False, "medgemma_executed": False, "medsiglip_executed": False,
    }
    write_json(out / "detectors.json", result)
    output_volume.commit()
    return result


def invoke(plan: dict) -> dict:
    from xcortex.cloud.account import RESEARCH_ENVIRONMENT

    modal = import_module("modal")
    image = (modal.Image.debian_slim(python_version="3.10")
             .pip_install("torch==2.6.0", "torchvision==0.21.0", index_url="https://download.pytorch.org/whl/cu124")
             .pip_install("numpy==1.26.4", "Pillow==12.3.0", "transformers==4.56.1",
                          "huggingface-hub==0.34.4", "safetensors==0.8.0", "entmax==1.3",
                          "pydantic==2.13.4", "opencv-python-headless==4.11.0.86", "ultralytics-thop",
                          "matplotlib==3.10.9", "psutil", "polars", "nvidia-ml-py")
             .run_commands("python -m pip install --no-deps ultralytics==8.4.91")
             .env({"PYTHONPATH": "/opt/union", "HF_HUB_DISABLE_TELEMETRY": "1",
                   "HF_MODULES_CACHE": "/tmp/glint-modules", "TOKENIZERS_PARALLELISM": "false",
                   "ULTRALYTICS_SAFE_LOAD": "true", "YOLO_AUTOINSTALL": "false",
                   "YOLO_CONFIG_DIR": "/tmp/xcortex-ultralytics"}))
    image = image.add_local_dir(str(ROOT / "src" / "xcortex"), "/opt/union/xcortex",
                                ignore=["**/__pycache__/**", "**/*.pyc"])
    for name in ("modal_detector_union.py", "modal_glint_dev.py", "glint_dev_eval.py",
                 "detector_union_frozen.py", "detector_union_holdout.py", "modal_hint_pilot.py",
                 "modal_chestxdet_spatial.py", "modal_detector_union_v3_holdout.py"):
        image = image.add_local_file(str(ROOT / "infra" / name), f"/opt/union/infra/{name}")

    weights = modal.Volume.from_name("xcortex-research-weights", environment_name=RESEARCH_ENVIRONMENT, version=2)
    data = modal.Volume.from_name("xcortex-research-data", environment_name=RESEARCH_ENVIRONMENT, version=2)
    output = modal.Volume.from_name("xcortex-research-output", environment_name=RESEARCH_ENVIRONMENT, version=2)
    app = modal.App("xcortex-detector-union-v3-holdout", include_source=False)
    acquire_fn = app.function(image=image, volumes={"/data": data}, cpu=2, memory=4096, timeout=1200,
                              min_containers=0, max_containers=1, scaledown_window=2, retries=0,
                              single_use_containers=True, serialized=True, include_source=False)(acquire_worker)
    worker_fn = app.function(
        image=image,
        volumes={"/weights": weights.with_mount_options(read_only=True),
                 "/data": data.with_mount_options(read_only=True), "/output": output},
        gpu="A100", cpu=4, memory=32768, timeout=3600, min_containers=0, max_containers=1,
        scaledown_window=2, retries=0, single_use_containers=True, serialized=True,
        include_source=False)(holdout_worker)
    with modal.enable_output(), app.run(environment_name=RESEARCH_ENVIRONMENT, detach=False):
        manifest = acquire_fn.remote()
        report = worker_fn.remote(plan)
    return {"manifest": manifest, "report": report}


def run_child() -> int:
    from infra.detector_union_frozen import load_spec
    from infra.modal_chestxdet_spatial import json_digest, write_json
    from xcortex.cloud.account import require_account_environment, verify_workspace

    require_account_environment()
    modal = import_module("modal")
    print(json.dumps(verify_workspace(modal)), flush=True)
    spec = load_spec(SPEC_PATH)
    result = invoke({"spec": spec, "spec_sha256": json_digest(spec)})
    target = ROOT / "temp" / "detector-union-v3-holdout"
    target.mkdir(parents=True, exist_ok=True)
    write_json(target / "manifest.json", result["manifest"])
    write_json(target / "detectors.json", result["report"])
    metrics = result["report"]["metrics"]
    print(json.dumps({"state": result["report"]["state"], "heldout": result["report"]["heldout"],
                      "worker_seconds": result["report"]["worker_seconds"],
                      "union": metrics["union"],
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
    return subprocess.run([CLIENT, str(Path(__file__)), "--child"], cwd=ROOT, env=env, timeout=4500).returncode


if __name__ == "__main__":
    raise SystemExit(main())
