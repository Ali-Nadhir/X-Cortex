"""Compare binary MedGemma decisions on a fixed, balanced cohort on Modal."""
from __future__ import annotations

import argparse
from collections import Counter
from importlib import import_module
import json
from pathlib import Path
import re
import subprocess
import sys
import time
import traceback


ROOT = Path(__file__).resolve().parents[1]
COHORT = Path("benchmarks/montgomery-cxr/binary50-v1")
RUN_ID = "montgomery-binary50-v1"
DISPLAY_CEILING = .0124585032463074  # Frozen from the earlier ChestX-Det pilot.


def checked_cohort(data: Path) -> tuple[dict, str]:
    from infra.modal_chestxdet_spatial import digest_bytes, digest_image

    raw = (data / "manifest.json").read_bytes()
    manifest = json.loads(raw)
    rows = manifest["cases"]
    if (manifest["state"] != "complete" or len(rows) != 50
            or Counter(row["label"] for row in rows) != {"normal": 25, "abnormal": 25}
            or len({row["id"] for row in rows}) != 50 or len({row["sha256"] for row in rows}) != 50
            or len({row["original_id"] for row in rows}) != 50):
        raise ValueError("Expected 25 source-labeled normal and 25 source-labeled abnormal X-rays")
    for row in rows:
        if not re.fullmatch(r"case-[0-9a-f]+\.png", row["id"]):
            raise ValueError("Expected an opaque case ID")
        digest_image(data / "images" / row["id"], row["sha256"])
    return manifest, digest_bytes(raw)


def dense_predictions(root: Path, cases):
    import numpy as np
    from PIL import Image
    import torch
    import torchxrayvision as xrv

    from infra.chestxdet_spatial_eval import LABELS
    from infra.modal_chestxdet_spatial import DENSE, release_cuda

    model = xrv.models.DenseNet(weights=DENSE, cache_dir="/weights/torchxrayvision").eval()
    thresholds = model.op_threshs.detach().cpu().tolist()
    columns = [(i, name.replace("_", " "), float(threshold))
               for i, (name, threshold) in enumerate(zip(model.pathologies, thresholds, strict=True))
               if name.replace("_", " ") in LABELS and np.isfinite(threshold)]
    setattr(model, "op_threshs", None)
    model.apply_sigmoid = True
    model.cuda()
    crop, resize = xrv.datasets.XRayCenterCrop(), xrv.datasets.XRayResizer(224)
    arrays = []
    for case in cases:
        with Image.open(root / case["id"]) as image:
            array = np.asarray(image.convert("L"), dtype=np.float32)
        arrays.append(resize(crop(xrv.datasets.normalize(array, 255)[None])))
    predictions = {}
    with torch.inference_mode():
        for begin in range(0, len(cases), 16):
            batch = torch.from_numpy(np.stack(arrays[begin:begin + 16]).astype(np.float32)).cuda()
            scores = model(batch).cpu().numpy()
            if not np.isfinite(scores).all():
                raise ValueError("DenseNet returned nonfinite scores")
            for case, values in zip(cases[begin:begin + 16], scores, strict=True):
                predictions[case["id"]] = {"input_sha256": case["sha256"],
                                            "scores": {label: float(values[i]) for i, label, _ in columns}}
    del model
    release_cuda()
    return predictions, {label: threshold for _, label, threshold in columns}


def run_binary(plan, data: Path, out: Path, volume) -> dict:
    import torch

    from infra.chestxdet_binary_eval import ANSWER_SCHEMA, CONDITIONS, build_messages, paired_results, parse_answer
    from infra.chestxdet_binary_oracle import run_oracle_probe
    from infra.modal_chestxdet_spatial import (
        MODEL_ID, collect_spatial_evidence, digest_bytes, json_digest, medgemma_settings, read_checked, write_json,
    )
    from xcortex.core.backends.medgemma_batch import MedGemmaBatchBackend

    started = time.perf_counter()
    manifest, cohort_sha = checked_cohort(data)
    root = data / "images"
    cases = [{"id": row["id"], "sha256": row["sha256"]} for row in manifest["cases"]]
    evidence_dir = out / "detectors"
    evidence_dir.mkdir(exist_ok=True)
    receipt_path = evidence_dir / "receipt.json"
    if receipt_path.exists():
        receipt = json.loads(receipt_path.read_bytes())
        if receipt["cohort_sha256"] != cohort_sha:
            raise ValueError("Saved detector run used a different cohort")
    else:
        dense, points = dense_predictions(root, cases)
        print(f"DenseNet completed {len(dense)} images.", flush=True)
        rows, _, _, _, display, raster_count = collect_spatial_evidence(
            root, evidence_dir, cases, dense, points, DISPLAY_CEILING,
        )
        receipt = {"cohort_sha256": cohort_sha, "cases": rows, "qfae_display_ceiling": display,
                   "dense_operating_points": points, "rasters_saved": raster_count}
        write_json(receipt_path, receipt)
        volume.commit()
    ledgers = {}
    overlays = {}
    for row in receipt["cases"]:
        case_id = row["case_id"]
        folder = evidence_dir / Path(case_id).stem
        overlay = folder / "Q1.png"
        read_checked(overlay, row["q1_sha256"])
        ledgers[case_id] = json.loads(read_checked(folder / "evidence.json", row["evidence_sha256"]))
        overlays[case_id] = overlay

    settings = medgemma_settings()
    backend = MedGemmaBatchBackend(settings)
    batch_size = 4 if torch.cuda.get_device_properties(0).total_memory >= 30 * 1024**3 else 2
    hardware = torch.cuda.get_device_name(0)
    model_dir = Path(settings.resolve_model(MODEL_ID))
    conversations = {}
    for condition in CONDITIONS:
        for case in cases:
            case_id = case["id"]
            query = root / case_id
            overlay = {"image_only": None, "duplicate_original": query, "detector_evidence": overlays[case_id]}[condition]
            evidence = ledgers[case_id] if condition == "detector_evidence" else None
            conversations[case_id, condition] = build_messages(query, overlay, evidence)
    protocol = {"cohort_sha256": cohort_sha, "evidence_sha256": json_digest(receipt),
                "model": MODEL_ID, "model_index_sha256": digest_bytes((model_dir / "model.safetensors.index.json").read_bytes()),
                "decoding": "greedy_schema_constrained", "schema": ANSWER_SCHEMA, "dtype": settings.models.dtype,
                "max_new_tokens": settings.models.max_new_tokens, "hardware": hardware, "batch_size": batch_size,
                "messages_sha256": json_digest(list(conversations.values())), "retrieval": False}
    progress = out / "progress.json"
    records = []
    if progress.exists():
        saved = json.loads(progress.read_bytes())
        if saved["protocol"] != protocol:
            raise ValueError("Checkpoint uses different inputs, settings, or hardware")
        records = saved["records"]
    completed = {(row["case_id"], row["condition"]) for row in records}
    if len(completed) != len(records) or not completed <= conversations.keys():
        raise ValueError("Checkpoint has duplicate or unknown rows")
    for condition in CONDITIONS:
        ordered = [(case["id"], condition) for case in cases]
        for begin in range(0, len(ordered), batch_size):
            group = [key for key in ordered[begin:begin + batch_size] if key not in completed]
            if not group:
                continue
            results = backend.generate_batch([conversations[key] for key in group], response_schema=ANSWER_SCHEMA)
            batch = []
            for (case_id, _), generation in zip(group, results, strict=True):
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
                batch.append({"case_id": case_id, "condition": condition, "answer": answer,
                              "validation_error": error, "generation": generation})
            records.extend(batch)
            write_json(progress, {"protocol": protocol, "records": records})
            if (begin // batch_size + 1) % 4 == 0 or begin + batch_size >= len(ordered):
                print(f"{condition}: {min(begin + batch_size, len(ordered))}/{len(ordered)} completed.", flush=True)
                volume.commit()
    gold = {row["id"]: row["label"] for row in manifest["cases"]}
    metrics = paired_results(records, gold)
    result = {"state": "complete", "run_id": plan["id"], "cohort": manifest, "protocol": protocol,
              "records": records, "paired_metrics": metrics, "binary_seconds": time.perf_counter() - started}
    write_json(out / "reasoner.json", result)
    volume.commit()
    try:
        probe = run_oracle_probe(backend, out, batch_size)
    except Exception as exc:
        probe = {"state": "failed", "error": str(exc), "traceback": traceback.format_exc()}
    result.update(annotation_probe=probe, worker_seconds=time.perf_counter() - started)
    write_json(out / "reasoner.json", result)
    volume.commit()
    return result


def worker(plan):
    import torch
    from infra.modal_chestxdet_binary import COHORT, RUN_ID, run_binary
    from infra.modal_chestxdet_spatial import write_json
    from xcortex.cloud.account import RESEARCH_ENVIRONMENT

    if plan["id"] != RUN_ID or not torch.cuda.is_available():
        raise ValueError("The registered binary pilot requires CUDA")
    torch.set_num_threads(4)
    modal = import_module("modal")
    volume = modal.Volume.from_name("xcortex-research-output", environment_name=RESEARCH_ENVIRONMENT, version=2)
    out = Path("/output/chestxdet-binary") / RUN_ID
    out.mkdir(parents=True, exist_ok=True)
    final_path = out / "reasoner.json"
    if final_path.exists():
        previous = json.loads(final_path.read_bytes())
        if previous.get("annotation_probe", {}).get("valid_calls"):
            return previous
    try:
        return run_binary(plan, Path("/data") / COHORT, out, volume)
    except Exception as exc:
        failure = {"state": "failed", "run_id": RUN_ID, "error": str(exc), "traceback": traceback.format_exc()}
        write_json(out / "reasoner-error.json", failure)
        volume.commit()
        return failure


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--child", action="store_true")
    args = parser.parse_args()
    sys.path[:0] = [str(ROOT), str(ROOT / "src")]
    from infra.modal_chestxdet_spatial import CLIENT, invoke, write_json
    from xcortex.cloud.account import child_environment, require_account_environment, verify_workspace

    if not args.child:
        env = child_environment(root=ROOT, research_environment=True)
        env["PYTHONIOENCODING"] = "utf-8"
        return subprocess.run([CLIENT, str(Path(__file__)), "--child"], cwd=ROOT, env=env, timeout=1400).returncode
    require_account_environment()
    modal = import_module("modal")
    print(json.dumps(verify_workspace(modal)), flush=True)
    report = invoke(modal, {"action": "binary", "id": RUN_ID, "gpu": "A100"}, worker_entry=worker)
    target = ROOT / "temp" / "chestxdet-binary" / RUN_ID
    target.mkdir(parents=True, exist_ok=True)
    filename = "reasoner.json" if report["state"] == "complete" else "reasoner-error.json"
    write_json(target / filename, report)
    print(json.dumps({key: report[key] for key in ("state", "error", "binary_seconds", "worker_seconds") if key in report}))
    return int(report["state"] != "complete")


if __name__ == "__main__":
    raise SystemExit(main())
