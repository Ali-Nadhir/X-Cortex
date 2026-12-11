"""Compare image-only MedGemma with unlabeled detector boxes on the fixed 120 X-rays."""
from __future__ import annotations

import argparse
from importlib import import_module
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
CLIENT = r"D:\software\cond\envs\qwen\python.exe"
COHORT_PATH = Path("benchmarks/hint120-v1")
RUN_ID = "location120-v1"


def location_evidence_stage(root: Path, out: Path, cases: list[dict], volume) -> dict:
    from infra.modal_chestxdet_spatial import digest_bytes, json_digest, release_cuda, write_json
    from infra.location_pilot_eval import render_location_overlay
    from PIL import Image
    from xcortex.tools.vindr_spatial import VinDrYOLO

    folder = out / "detectors"
    folder.mkdir(parents=True, exist_ok=True)
    receipt_path = folder / "receipt.json"
    cohort_sha = json_digest([{"id": row["id"], "sha256": row["sha256"]} for row in cases])
    if receipt_path.exists():
        receipt = json.loads(receipt_path.read_bytes())
        if receipt.get("cohort_sha256") != cohort_sha:
            raise ValueError("Saved locations used a different cohort")
        return receipt

    detect = VinDrYOLO("/weights/vindr_yolov8s/best.pt", device="cuda:0")
    rows = []
    try:
        for case in cases:
            case_id = case["id"]
            with Image.open(root / case_id) as source:
                image = source.convert("RGB")
            boxes = []
            for finding in detect.predict(image):
                box = [float(value) for value in finding.box_xyxy_norm]
                if 0 <= box[0] < box[2] <= 1 and 0 <= box[1] < box[3] <= 1:
                    boxes.append({"box_xyxy_norm": box, "score": float(finding.score),
                                  "label": finding.label})
            target = folder / case_id.removesuffix(".png")
            target.mkdir(exist_ok=True)
            render_location_overlay(image, [row["box_xyxy_norm"] for row in boxes]).save(target / "Q1.png")
            write_json(target / "detector-output.json", {"case_id": case_id, "boxes": boxes})
            rows.append({"case_id": case_id, "boxes": len(boxes),
                         "q1_sha256": digest_bytes((target / "Q1.png").read_bytes()),
                         "detector_output_sha256": digest_bytes((target / "detector-output.json").read_bytes())})
            if len(rows) % 20 == 0:
                print(f"Unlabeled detector boxes: {len(rows)}/{len(cases)}", flush=True)
    finally:
        del detect
        release_cuda()
    receipt = {"cohort_sha256": cohort_sha, "cases": rows,
               "boxes_total": sum(row["boxes"] for row in rows),
               "cases_with_boxes": sum(row["boxes"] > 0 for row in rows),
               "labels_in_prompt": False, "scores_in_prompt": False, "box_ids_in_prompt": False}
    write_json(receipt_path, receipt)
    volume.commit()
    return receipt


def run_location(plan: dict, data: Path, out: Path, volume) -> dict:
    import torch

    from infra.hint_pilot_eval import ANSWER_SCHEMA, exact_mcnemar, parse_answer, score_records
    from infra.location_pilot_eval import CONDITIONS, build_messages
    from infra.modal_chestxdet_spatial import (
        MODEL_ID, digest_bytes, json_digest, medgemma_settings, read_checked, write_json,
    )
    from infra.modal_hint_pilot import checked_manifest
    from infra.modal_location_pilot import location_evidence_stage
    from xcortex.core.backends.medgemma_batch import MedGemmaBatchBackend

    started = time.perf_counter()
    manifest = checked_manifest(data)
    root = data / "images"
    cases = manifest["cases"]
    detector_started = time.perf_counter()
    receipt = location_evidence_stage(root, out, cases, volume)
    detector_seconds = time.perf_counter() - detector_started

    overlays = {}
    for row in receipt["cases"]:
        folder = out / "detectors" / row["case_id"].removesuffix(".png")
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
        "name": RUN_ID,
        "cohort_sha256": json_digest([{"id": row["id"], "sha256": row["sha256"]} for row in cases]),
        "detector_sha256": json_digest(receipt), "model": MODEL_ID,
        "model_index_sha256": digest_bytes((model_dir / "model.safetensors.index.json").read_bytes()),
        "decoding": "greedy_schema_constrained", "schema": ANSWER_SCHEMA,
        "dtype": settings.models.dtype, "max_new_tokens": settings.models.max_new_tokens,
        "hardware": hardware, "batch_size": batch_size,
        "messages_sha256": json_digest(list(conversations.values())), "retrieval": False,
        "detector_names_hidden": True, "detector_scores_hidden": True,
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
                if generation["finish_reason"] == "timeout":
                    raise TimeoutError(f"MedGemma timed out during {condition}")
                if generation["image_count"] != (1 if condition == "image_only" else 2):
                    raise ValueError("MedGemma did not process the expected images")
                answer, error = None, generation.get("error")
                if generation["status"] == "completed":
                    try:
                        answer = parse_answer(generation["text"])
                    except ValueError as exc:
                        error = str(exc)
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
    result = {"state": "complete", "run_id": plan["id"], "cohort": manifest, "protocol": protocol,
              "records": records, "metrics": metrics, "detector_receipt": receipt,
              "detector_seconds": detector_seconds, "worker_seconds": time.perf_counter() - started}
    write_json(out / "reasoner.json", result)
    volume.commit()
    return result


def worker(plan):
    import traceback

    from infra.modal_chestxdet_spatial import write_json
    from infra.modal_location_pilot import COHORT_PATH, RUN_ID, run_location
    from xcortex.cloud.account import RESEARCH_ENVIRONMENT

    if plan["id"] != RUN_ID:
        raise ValueError("This launcher is registered for one run")
    modal = import_module("modal")
    volume = modal.Volume.from_name("xcortex-research-output", environment_name=RESEARCH_ENVIRONMENT, version=2)
    out = Path("/output/hint-pilot") / RUN_ID
    out.mkdir(parents=True, exist_ok=True)
    try:
        return run_location(plan, Path("/data") / COHORT_PATH, out, volume)
    except Exception as exc:
        failure = {"state": "failed", "run_id": RUN_ID, "error": str(exc),
                   "traceback": traceback.format_exc()}
        write_json(out / "reasoner-error.json", failure)
        volume.commit()
        return failure


def run_child() -> int:
    from infra.modal_chestxdet_spatial import invoke, write_json
    from xcortex.cloud.account import require_account_environment, verify_workspace

    require_account_environment()
    modal = import_module("modal")
    print(json.dumps(verify_workspace(modal)), flush=True)
    report = invoke(modal, {"action": "location", "id": RUN_ID, "gpu": "A100"}, worker_entry=worker)
    target = ROOT / "temp" / "location-pilot"
    target.mkdir(parents=True, exist_ok=True)
    name = "reasoner.json" if report["state"] == "complete" else "reasoner-error.json"
    write_json(target / name, report)
    print(json.dumps({key: report[key] for key in ("state", "error", "detector_seconds", "worker_seconds")
                      if key in report}))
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
