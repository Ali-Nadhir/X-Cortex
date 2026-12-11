"""MedGemma image-only vs frozen v3 unnamed locations on holdout-3."""
from __future__ import annotations

import argparse
from importlib import import_module
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
CLIENT = r"D:\software\cond\envs\qwen\python.exe"
RUN_ID = "location110-v3"
SPEC_PATH = ROOT / "configs" / "detector-union-candidate-v3.json"


def render_map_overlay(image, response):
    import cv2
    import numpy as np
    from PIL import Image

    result = image.convert("RGB")
    sim = np.asarray(response, dtype=np.float32)
    if sim.ndim != 2 or not np.isfinite(sim).all() or sim.min() < 0 or sim.max() > 1:
        raise ValueError("GLINT display map must be a finite 2D response in [0, 1]")
    sim = cv2.resize(sim, result.size, interpolation=cv2.INTER_LINEAR)
    heatmap = cv2.cvtColor(cv2.applyColorMap((sim * 255).astype(np.uint8), cv2.COLORMAP_JET),
                           cv2.COLOR_BGR2RGB)
    return Image.fromarray(cv2.addWeighted(np.asarray(result), 0.5, heatmap, 0.5, 0))


def evidence_stage(data: Path, out: Path, cases: list[dict], spec: dict, volume) -> dict:
    import numpy as np
    from PIL import Image
    from infra.detector_union_holdout import HOLDOUT3_RUN_ID
    from infra.glint_dev_eval import sha256_file
    from infra.location_pilot_eval import render_location_overlay
    from infra.location_v3_protocol import fallback_boxes, select_display, top_map_index
    from infra.modal_chestxdet_spatial import digest_bytes, json_digest, write_json

    detector_dir = Path("/output/detector-union") / HOLDOUT3_RUN_ID
    detector_result_path = detector_dir / "detectors.json"
    detector_result = json.loads(detector_result_path.read_bytes())
    cohort_sha = json_digest([{"id": row["id"], "sha256": row["sha256"]} for row in cases])
    detector_input_sha = sha256_file(detector_result_path)
    if (detector_result["state"] != "complete" or detector_result["cohort_sha256"] != cohort_sha
            or detector_result["spec"] != spec or detector_result["spec_sha256"] != json_digest(spec)):
        raise ValueError("Detector result does not match the frozen v3 cohort and specification")
    receipt_path = out / "evidence" / "receipt.json"
    if receipt_path.exists():
        receipt = json.loads(receipt_path.read_bytes())
        if (receipt["cohort_sha256"] != cohort_sha or receipt["detector_input_sha256"] != detector_input_sha
                or receipt["spec_sha256"] != json_digest(spec)):
            raise ValueError("Saved v3 locations use different detector inputs")
        return receipt

    yolo_saved = json.loads((detector_dir / "yolo.json").read_bytes())
    glint_saved = json.loads((detector_dir / "glint.json").read_bytes())
    yolo = {row["case_id"]: row for row in yolo_saved["records"]}
    glint = {row["case_id"]: row for row in glint_saved["records"]}
    if set(yolo) != set(glint) or len(yolo) != len(cases):
        raise ValueError("Detector records are incomplete")
    if [row["case_id"] for row in glint_saved["records"]] != [row["id"] for row in cases]:
        raise ValueError("GLINT map order differs from the cohort")
    if sha256_file(detector_dir / "glint_maps.npz") != glint_saved["maps_sha256"]:
        raise ValueError("GLINT map archive failed verification")
    maps = np.load(detector_dir / "glint_maps.npz", allow_pickle=False)["maps"]
    if maps.shape != (len(cases), 13, 64, 64):
        raise ValueError("Unexpected GLINT map archive geometry")

    folder = out / "evidence"
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    for index, case in enumerate(cases):
        case_id = case["id"]
        with Image.open(data / "images" / case_id) as source:
            image = source.convert("RGB")
        kind = select_display(glint[case_id]["score"], yolo[case_id]["score"], spec)
        boxes = []
        if kind == "glint_map":
            overlay = render_map_overlay(image, maps[index, top_map_index(glint[case_id])])
        elif kind == "yolo_boxes":
            boxes = fallback_boxes(yolo[case_id], spec)
            overlay = render_location_overlay(image, boxes)
        else:
            overlay = render_location_overlay(image, [])
        target = folder / case_id.removesuffix(".png")
        target.mkdir(exist_ok=True)
        overlay.save(target / "Q1.png")
        write_json(target / "detector-output.json", {"case_id": case_id, "display": kind, "boxes": boxes})
        rows.append({"case_id": case_id, "display": kind, "boxes": len(boxes),
                     "q1_sha256": digest_bytes((target / "Q1.png").read_bytes()),
                     "detector_output_sha256": digest_bytes((target / "detector-output.json").read_bytes())})
        if len(rows) % 20 == 0:
            print(f"Frozen v3 locations: {len(rows)}/{len(cases)}", flush=True)
    receipt = {
        "cohort_sha256": cohort_sha, "spec_sha256": json_digest(spec),
        "detector_input_sha256": detector_input_sha, "cases": rows,
        "display_counts": {kind: sum(row["display"] == kind for row in rows)
                           for kind in ("glint_map", "yolo_boxes", "none")},
        "display_boxes": sum(row["boxes"] for row in rows),
        "labels_in_prompt": False, "scores_in_prompt": False, "box_ids_in_prompt": False,
        "display_policy": spec["location_display_policy"],
    }
    write_json(receipt_path, receipt)
    volume.commit()
    return receipt


def run_reasoner(plan: dict, data: Path, out: Path, volume) -> dict:
    import torch
    from infra.detector_union_frozen import validate_spec
    from infra.detector_union_holdout import (
        COHORT_PATH, DEVELOPMENT_PATH, HOLDOUT2_PATH, MONTGOMERY_BINARY_PATH, checked_holdout3_manifest,
    )
    from infra.hint_pilot_eval import ANSWER_SCHEMA, exact_mcnemar, parse_answer, score_records
    from infra.location_v3_protocol import CONDITIONS, build_messages
    from infra.modal_chestxdet_spatial import (
        MODEL_ID, digest_bytes, json_digest, medgemma_settings, read_checked, write_json,
    )
    from infra.modal_location_v3 import RUN_ID, evidence_stage
    from xcortex.core.backends.medgemma_batch import MedGemmaBatchBackend
    import time

    started = time.perf_counter()
    spec = plan["spec"]
    validate_spec(spec)
    if json_digest(spec) != plan["spec_sha256"]:
        raise ValueError("Frozen v3 specification changed before MedGemma")
    previous = [json.loads((Path("/data") / path / "manifest.json").read_bytes())
                for path in (DEVELOPMENT_PATH, COHORT_PATH, HOLDOUT2_PATH, MONTGOMERY_BINARY_PATH)]
    manifest = checked_holdout3_manifest(data, previous)
    cases = manifest["cases"]
    receipt = evidence_stage(data, out, cases, spec, volume)
    root = data / "images"
    overlays = {}
    for row in receipt["cases"]:
        folder = out / "evidence" / row["case_id"].removesuffix(".png")
        read_checked(folder / "Q1.png", row["q1_sha256"])
        read_checked(folder / "detector-output.json", row["detector_output_sha256"])
        overlays[row["case_id"]] = folder / "Q1.png"

    settings = medgemma_settings()
    backend = MedGemmaBatchBackend(settings)
    batch_size = 8 if torch.cuda.get_device_properties(0).total_memory >= 30 * 1024**3 else 2
    hardware = torch.cuda.get_device_name(0)
    model_dir = Path(settings.resolve_model(MODEL_ID))
    conversations = {}
    for row in cases:
        case_id = row["id"]
        query = root / case_id
        conversations[case_id, "image_only"] = build_messages(query)
        conversations[case_id, "location_only"] = build_messages(query, overlays[case_id])
    protocol = {
        "name": RUN_ID, "cohort_sha256": receipt["cohort_sha256"],
        "spec_sha256": plan["spec_sha256"], "detector_input_sha256": receipt["detector_input_sha256"],
        "model": MODEL_ID, "model_index_sha256": digest_bytes((model_dir / "model.safetensors.index.json").read_bytes()),
        "decoding": "greedy_schema_constrained", "schema": ANSWER_SCHEMA,
        "dtype": settings.models.dtype, "max_new_tokens": settings.models.max_new_tokens,
        "generation_timeout_seconds": settings.models.generation_timeout_seconds,
        "hardware": hardware, "batch_size": batch_size,
        "messages_sha256": json_digest(list(conversations.values())), "retrieval": False,
        "detector_names_hidden": True, "detector_scores_hidden": True,
        "answer_aware_retries": False, "timeouts_remain_in_denominator": True,
    }
    progress = out / "progress.json"
    records = []
    if progress.exists():
        saved = json.loads(progress.read_bytes())
        if saved["protocol"] != protocol:
            raise ValueError("Checkpoint uses different inputs, settings or hardware")
        records = saved["records"]
    completed = {(row["case_id"], row["condition"]) for row in records}
    if len(completed) != len(records) or not completed <= conversations.keys():
        raise ValueError("Checkpoint has duplicate or unknown rows")

    for condition in CONDITIONS:
        ordered = [(row["id"], condition) for row in cases]
        for begin in range(0, len(ordered), batch_size):
            group = [key for key in ordered[begin:begin + batch_size] if key not in completed]
            if not group:
                continue
            results = backend.generate_batch([conversations[key] for key in group], response_schema=ANSWER_SCHEMA)
            batch = []
            for key, generation in zip(group, results, strict=True):
                expected_images = 1 if condition == "image_only" else 2
                if generation["image_count"] != expected_images:
                    raise ValueError("MedGemma did not process the expected images")
                answer, error = None, generation.get("error")
                if generation["status"] == "completed":
                    try:
                        answer = parse_answer(generation["text"])
                    except ValueError as exc:
                        error = str(exc)
                # Timeout, max-token and constraint failures remain invalid answers; never retry.
                batch.append({"case_id": key[0], "condition": condition, "answer": answer,
                              "validation_error": error, "generation": generation})
            records.extend(batch)
            write_json(progress, {"protocol": protocol, "records": records})
            if (begin // batch_size + 1) % 5 == 0 or begin + batch_size >= len(ordered):
                print(f"{condition}: {min(begin + batch_size, len(ordered))}/{len(ordered)}", flush=True)
                volume.commit()

    truth = {row["id"]: {"label": row["label"], "gold": row["gold"], "source": row["source"]}
             for row in cases}
    metrics = score_records(records, truth, condition_names=CONDITIONS)
    comparison = metrics["comparisons"]["location_only_vs_image_only"]
    metrics["mcnemar"] = {
        "positive_full": exact_mcnemar(len(comparison["positive_full_gained"]),
                                       len(comparison["positive_full_lost"])),
        "negative_correct": exact_mcnemar(len(comparison["negative_gained"]),
                                          len(comparison["negative_lost"])),
    }
    result = {"state": "complete", "run_id": RUN_ID, "cohort": manifest, "protocol": protocol,
              "records": records, "metrics": metrics, "detector_receipt": receipt,
              "spec_sha256": plan["spec_sha256"], "medgemma_executed": True,
              "worker_seconds": time.perf_counter() - started}
    write_json(out / "reasoner.json", result)
    volume.commit()
    return result


def worker(plan):
    import traceback
    from infra.detector_union_holdout import HOLDOUT3_PATH
    from infra.modal_chestxdet_spatial import write_json
    from infra.modal_location_v3 import RUN_ID, run_reasoner
    from xcortex.cloud.account import RESEARCH_ENVIRONMENT

    modal = import_module("modal")
    volume = modal.Volume.from_name("xcortex-research-output", environment_name=RESEARCH_ENVIRONMENT, version=2)
    out = Path("/output/location-v3") / RUN_ID
    out.mkdir(parents=True, exist_ok=True)
    try:
        return run_reasoner(plan, Path("/data") / HOLDOUT3_PATH, out, volume)
    except Exception as exc:
        failure = {"state": "failed", "run_id": RUN_ID, "error": str(exc),
                   "traceback": traceback.format_exc()}
        write_json(out / "reasoner-error.json", failure)
        volume.commit()
        return failure


def invoke(plan: dict) -> dict:
    from xcortex.cloud.account import RESEARCH_ENVIRONMENT

    modal = import_module("modal")
    image = (modal.Image.debian_slim(python_version="3.10")
             .pip_install("torch==2.6.0", "torchvision==0.21.0", index_url="https://download.pytorch.org/whl/cu124")
             .pip_install("transformers==5.15.1", "accelerate==1.14.0", "safetensors==0.8.0",
                          "huggingface-hub==1.28.0", "sentencepiece==0.2.2", "Pillow==12.3.0",
                          "pydantic==2.13.4", "langgraph==1.2.18", "PyYAML==6.0.3", "pydicom==3.0.2",
                          "httpx==0.28.1", "psutil==7.2.2", "numpy==1.26.4", "lm-format-enforcer==0.11.3",
                          "opencv-python-headless==4.11.0.86")
             .env({"PYTHONPATH": "/opt/location", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                   "HF_HUB_DISABLE_TELEMETRY": "1"}))
    image = image.add_local_dir(str(ROOT / "src" / "xcortex"), "/opt/location/xcortex",
                                ignore=["**/__pycache__/**", "**/*.pyc"])
    for name in ("modal_location_v3.py", "location_v3_protocol.py", "location_pilot_eval.py",
                 "hint_pilot_eval.py", "chestxdet_spatial_eval.py", "detector_union_holdout.py",
                 "detector_union_frozen.py", "glint_dev_eval.py", "modal_chestxdet_spatial.py"):
        image = image.add_local_file(str(ROOT / "infra" / name), f"/opt/location/infra/{name}")
    mounts = {}
    for name in ("weights", "data", "output"):
        volume = modal.Volume.from_name(f"xcortex-research-{name}", environment_name=RESEARCH_ENVIRONMENT, version=2)
        mounts[f"/{name}"] = volume if name == "output" else volume.with_mount_options(read_only=True)
    app = modal.App("xcortex-location-v3", include_source=False)
    fn = app.function(image=image, volumes=mounts, gpu="A100", cpu=4, memory=16384, timeout=1800,
                      min_containers=0, max_containers=1, scaledown_window=2, retries=0,
                      single_use_containers=True, serialized=True, include_source=False)(worker)
    with modal.enable_output(), app.run(environment_name=RESEARCH_ENVIRONMENT, detach=False):
        return fn.remote(plan)


def run_child() -> int:
    from infra.detector_union_frozen import load_spec
    from infra.modal_chestxdet_spatial import json_digest, write_json
    from xcortex.cloud.account import require_account_environment, verify_workspace

    require_account_environment()
    modal = import_module("modal")
    print(json.dumps(verify_workspace(modal)), flush=True)
    spec = load_spec(SPEC_PATH)
    report = invoke({"spec": spec, "spec_sha256": json_digest(spec)})
    target = ROOT / "temp" / "location-v3"
    target.mkdir(parents=True, exist_ok=True)
    name = "reasoner.json" if report["state"] == "complete" else "reasoner-error.json"
    write_json(target / name, report)
    print(json.dumps({key: report[key] for key in ("state", "error", "worker_seconds") if key in report}))
    return int(report["state"] != "complete")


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
