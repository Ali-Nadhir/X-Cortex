"""Two-arm detector-hint pilot: 60 known-abnormal + 60 confirmed-normal X-rays.

Arm A gets the original X-ray. Arm B gets the same X-ray plus VinDr YOLO boxes
rendered on a copy and a short hint list. Both name one finding or say normal.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
from importlib import import_module
import json
from pathlib import Path
import re
import subprocess
import sys
import time
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
CLIENT = r"D:\software\cond\envs\qwen\python.exe"
COHORT_PATH = Path("benchmarks/hint120-v1")
RUN_ID = "hint120-v1"
SEED = "xcortex-hint120-v1"
CHESTXDET = Path("benchmarks/chestxdet/d82eb07e66aae1423ba2502522bafaf10cdceb0d")
MONTGOMERY_INDEX = ("https://data.lhncbc.nlm.nih.gov/public/Tuberculosis-Chest-X-ray-Datasets/"
                    "Montgomery-County-CXR-Set/MontgomerySet/CXR_png/")
SHENZHEN_INDEX = ("https://data.lhncbc.nlm.nih.gov/public/Tuberculosis-Chest-X-ray-Datasets/"
                  "Shenzhen-Hospital-CXR-Set/CXR_png/")
PUBLISHER = "https://lhncbc.nlm.nih.gov/LHC-publications/pubs/TuberculosisChestXrayDatasets.html"
USED_MONTGOMERY = "benchmarks/montgomery-cxr/binary50-v1/manifest.json"


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def fetch(url: str, limit: int) -> bytes:
    for attempt in range(3):
        try:
            with urlopen(url, timeout=30) as response:
                data = response.read(limit + 1)
                expected = response.headers.get("Content-Length")
                if not data or len(data) > limit or (expected and len(data) != int(expected)):
                    raise OSError(f"Incomplete or oversized response for {url.rsplit('/', 1)[-1]}")
                return data
        except OSError:
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)
    raise AssertionError("Download retry loop ended unexpectedly")


def order(key: str, name: str) -> str:
    return sha256(f"{SEED}:{key}:{name}".encode())


def normalized_png(original: bytes, label: str) -> tuple[bytes, int, int, str]:
    import numpy as np
    from PIL import Image

    with Image.open(io.BytesIO(original)) as image:
        if image.format != "PNG" or not all(1 <= n < 10000 for n in image.size):
            raise ValueError(f"Unexpected image format or dimensions: {label}")
        mode = image.mode
        if mode == "L":
            gray = image.copy()
        elif mode in {"I;16", "I;16B", "I;16L", "I"}:
            pixels = np.asarray(image)
            if pixels.min() < 0 or pixels.max() > 65535:
                raise ValueError(f"Unexpected intensity range: {label}")
            gray = Image.fromarray(np.rint(pixels / 257).astype(np.uint8))
        elif mode in {"RGB", "P"}:
            gray = image.convert("L")
        else:
            raise ValueError(f"Unexpected source mode {mode}: {label}")
        if gray.getextrema()[0] == gray.getextrema()[1]:
            raise ValueError(f"Flat input image: {label}")
        gray.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
        buffer = io.BytesIO()
        gray.save(buffer, format="PNG")
        return buffer.getvalue(), gray.width, gray.height, mode


def save_case(images: Path, case: dict, data: bytes, width: int, height: int) -> dict:
    path = images / case["id"]
    staged = path.with_suffix(".tmp")
    staged.write_bytes(data)
    staged.replace(path)
    return {**case, "sha256": sha256(data), "width": width, "height": height,
            "stored_bytes": len(data)}


def chestxdet_cases(data: Path, images: Path) -> list[dict]:
    from PIL import Image

    root = data / CHESTXDET
    rows = json.loads((root / "metadata/ChestX_Det_test.json").read_bytes())
    single = [row for row in rows if len(set(row["syms"])) == 1]
    multi = [row for row in rows if len(set(row["syms"])) >= 2]
    chosen = [sorted(single, key=lambda row: order("cd-single", row["file_name"]))[index] for index in range(30)]
    chosen += [sorted(multi, key=lambda row: order("cd-multi", row["file_name"]))[index] for index in range(30)]
    cases = []
    for row in chosen:
        source = root / "test" / row["file_name"]
        raw = source.read_bytes()
        with Image.open(io.BytesIO(raw)) as image:
            width, height = image.width, image.height
        case_id = f"cd-{order('cd-id', row['file_name'])[:12]}.png"
        cases.append(save_case(images, {
            "id": case_id, "source": "chestxdet", "original_id": row["file_name"],
            "label": "abnormal", "gold": sorted(set(row["syms"])),
        }, raw, width, height))
    return cases


def nlm_cases(index_url: str, key: str, prefix: str, pattern: str, images: Path,
              count: int, exclude: set[str]) -> list[dict]:
    index = fetch(index_url + "index.html", 256 * 1024)
    names = sorted({match.decode() for match in re.findall(pattern.encode(), index)} - exclude)
    names = sorted(names, key=lambda name: order(key, name))[:count]
    if len(names) != count:
        raise ValueError(f"Only {len(names)} eligible {key} images were listed")
    cases = []
    with ThreadPoolExecutor(max_workers=5) as pool:
        fetched = list(pool.map(lambda name: (name, fetch(index_url + name, 30 * 1024 * 1024)), names))
    for name, original in fetched:
        stored, width, height, mode = normalized_png(original, name)
        cases.append(save_case(images, {
            "id": f"{prefix}-{order(key + '-id', name)[:12]}.png", "source": key,
            "original_id": name, "label": "normal", "gold": [],
            "source_sha256": sha256(original), "source_bytes": len(original), "source_mode": mode,
        }, stored, width, height))
    return cases


def checked_manifest(root: Path) -> dict:
    manifest = json.loads((root / "manifest.json").read_bytes())
    cases = manifest["cases"]
    labels = Counter(row["label"] for row in cases)
    sources = Counter(row["source"] for row in cases)
    single = sum(1 for row in cases if row["label"] == "abnormal" and len(row["gold"]) == 1)
    multi = sum(1 for row in cases if row["label"] == "abnormal" and len(row["gold"]) >= 2)
    if (manifest["state"] != "complete" or labels != {"abnormal": 60, "normal": 60}
            or sources != {"chestxdet": 60, "montgomery": 30, "shenzhen": 30}
            or single != 30 or multi != 30
            or len({row["id"] for row in cases}) != 120 or len({row["sha256"] for row in cases}) != 120):
        raise ValueError("Stored cohort is not the fixed 60 abnormal / 60 normal set")
    for row in cases:
        if not re.fullmatch(r"[a-z]{2}-[0-9a-f]{12}\.png", row["id"]):
            raise ValueError("Expected an opaque case ID")
        if sha256((root / "images" / row["id"]).read_bytes()) != row["sha256"]:
            raise ValueError("Stored cohort image failed verification")
    return manifest


def acquire(volume) -> dict:
    root = Path("/data") / COHORT_PATH
    if (root / "manifest.json").exists():
        return checked_manifest(root)
    images = root / "images"
    images.mkdir(parents=True, exist_ok=True)
    used = {row["original_id"] for row in
            json.loads((Path("/data") / USED_MONTGOMERY).read_bytes())["cases"]}
    cases = chestxdet_cases(Path("/data"), images)
    print(f"ChestX-Det test positives: {len(cases)}", flush=True)
    cases += nlm_cases(MONTGOMERY_INDEX, "montgomery", "mg", r"MCUCXR_\d{4}_0\.png",
                       images, 30, used)
    print("Montgomery normals: 30", flush=True)
    cases += nlm_cases(SHENZHEN_INDEX, "shenzhen", "sz", r"CHNCXR_\d{4}_0\.png",
                       images, 30, set())
    print("Shenzhen normals: 30", flush=True)
    manifest = {
        "state": "complete", "seed": SEED,
        "sources": {"chestxdet": "ChestX-Det test split, official annotations",
                    "montgomery": PUBLISHER, "shenzhen": PUBLISHER},
        "label_rule": "ChestX-Det annotations are the abnormal labels; NLM filename suffix _0 is normal",
        "preprocessing": "ChestX-Det copied byte-identical; NLM grayscale, 16-bit divided by 257, "
                         "aspect preserved, longest edge 1024 Lanczos",
        "counts": {"abnormal": 60, "normal": 60, "single_label": 30, "multi_label": 30},
        "cases": cases,
    }
    stage = root / "manifest.new"
    stage.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    stage.replace(root / "manifest.json")
    checked_manifest(root)
    volume.commit()
    print("Committed 120 verified pilot images.", flush=True)
    return manifest


def cohort_worker():
    from infra.modal_hint_pilot import COHORT_PATH, acquire
    from xcortex.cloud.account import RESEARCH_ENVIRONMENT

    modal = import_module("modal")
    volume = modal.Volume.from_name("xcortex-research-data", environment_name=RESEARCH_ENVIRONMENT, version=2)
    return acquire(volume)


def evidence_stage(root: Path, out: Path, cases, volume) -> dict:
    from PIL import Image

    from infra.chestxdet_spatial_eval import _hint_lines
    from infra.modal_chestxdet_spatial import digest_bytes, json_digest, read_checked, release_cuda, write_json
    from xcortex.tools.evidence_fusion import detection, fuse_predictions, render_combined_overlay
    from xcortex.tools.vindr_spatial import VinDrYOLO

    folder = out / "detectors"
    folder.mkdir(parents=True, exist_ok=True)
    receipt_path = folder / "receipt.json"
    cohort_sha = json_digest([{"id": row["id"], "sha256": row["sha256"]} for row in cases])
    if receipt_path.exists():
        receipt = json.loads(receipt_path.read_bytes())
        if receipt.get("cohort_sha256") != cohort_sha:
            raise ValueError("Saved hints used a different cohort")
        return receipt

    detect = VinDrYOLO("/weights/vindr_yolov8s/best.pt", device="cuda:0")
    rows, boxes_total = [], 0
    try:
        for case in cases:
            case_id = case["id"]
            with Image.open(root / case_id) as source:
                image = source.convert("RGB")
            width, height = image.size
            findings = detect.predict(image)
            predictions = []
            for index, box in enumerate(findings):
                x0, y0, x1, y1 = box.box_xyxy_norm
                pixels = (x0 * width, y0 * height, x1 * width, y1 * height)
                if not (pixels[2] > pixels[0] and pixels[3] > pixels[1]):
                    continue
                predictions.append(detection(
                    f"B{index:02}", "VinDr YOLO", box.label, box.score, pixels,
                    image_size=(width, height), threshold=0.25, source_label=box.label,
                ))
            packet = fuse_predictions(predictions, (width, height)) if predictions else None
            overlay = render_combined_overlay(image, packet) if packet is not None else None
            if overlay is None:
                overlay = image.copy()
            target = folder / case_id.removesuffix(".png")
            target.mkdir(exist_ok=True)
            overlay.save(target / "Q1.png")
            ledger = (packet.compact_ledger() if packet is not None else
                      {"query_image_id": "Q0", "image_size": [width, height],
                       "coordinates": "normalized xyxy on Q0, top-left origin", "candidates": []})
            write_json(target / "evidence.json", ledger)
            boxes_total += len(predictions)
            rows.append({"case_id": case_id, "boxes": len(predictions),
                         "q1_sha256": digest_bytes((target / "Q1.png").read_bytes()),
                         "evidence_sha256": digest_bytes((target / "evidence.json").read_bytes()),
                         "hints": _hint_lines(ledger)})
            if len(rows) % 20 == 0:
                print(f"Detectors: {len(rows)}/{len(cases)}", flush=True)
    finally:
        del detect
        release_cuda()
    receipt = {"cohort_sha256": cohort_sha, "cases": rows, "boxes_total": boxes_total,
               "cases_with_boxes": sum(row["boxes"] > 0 for row in rows),
               "detector_seconds": None}
    write_json(receipt_path, receipt)
    volume.commit()
    return receipt


def run_pilot(plan, data: Path, out: Path, volume) -> dict:
    import torch

    from infra.hint_pilot_eval import (
        ANSWER_SCHEMA, CONDITIONS, build_messages, exact_mcnemar, parse_answer, score_records,
    )
    from infra.modal_chestxdet_spatial import (
        MODEL_ID, digest_bytes, json_digest, medgemma_settings, read_checked, write_json,
    )
    from xcortex.core.backends.medgemma_batch import MedGemmaBatchBackend

    started = time.perf_counter()
    manifest = checked_manifest(data)
    root = data / "images"
    cases = manifest["cases"]
    detector_started = time.perf_counter()
    receipt = evidence_stage(root, out, cases, volume)
    detector_seconds = time.perf_counter() - detector_started

    overlays, hints = {}, {}
    for row in receipt["cases"]:
        folder = out / "detectors" / row["case_id"].removesuffix(".png")
        read_checked(folder / "Q1.png", row["q1_sha256"])
        read_checked(folder / "evidence.json", row["evidence_sha256"])
        overlays[row["case_id"]] = folder / "Q1.png"
        hints[row["case_id"]] = row["hints"]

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
        conversations[case_id, "detector_hints"] = build_messages(query, overlays[case_id], hints[case_id])
    protocol = {
        "name": RUN_ID, "cohort_sha256": json_digest([{"id": r["id"], "sha256": r["sha256"]} for r in cases]),
        "detector_sha256": json_digest(receipt), "model": MODEL_ID,
        "model_index_sha256": digest_bytes((model_dir / "model.safetensors.index.json").read_bytes()),
        "decoding": "greedy_schema_constrained", "schema": ANSWER_SCHEMA, "dtype": settings.models.dtype,
        "max_new_tokens": settings.models.max_new_tokens, "hardware": hardware, "batch_size": batch_size,
        "messages_sha256": json_digest(list(conversations.values())), "retrieval": False,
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

    truth = {row["id"]: {"label": row["label"], "gold": row["gold"], "source": row["source"]} for row in cases}
    metrics = score_records(records, truth)
    comparison = metrics["comparisons"]["detector_hints_vs_image_only"]
    metrics["mcnemar"] = {
        "positive_full": exact_mcnemar(len(comparison["positive_full_gained"]), len(comparison["positive_full_lost"])),
        "negative_correct": exact_mcnemar(len(comparison["negative_gained"]), len(comparison["negative_lost"])),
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
    from infra.modal_hint_pilot import COHORT_PATH, RUN_ID, run_pilot
    from xcortex.cloud.account import RESEARCH_ENVIRONMENT

    if plan["id"] != RUN_ID:
        raise ValueError("This launcher is registered for one run")
    modal = import_module("modal")
    volume = modal.Volume.from_name("xcortex-research-output", environment_name=RESEARCH_ENVIRONMENT, version=2)
    out = Path("/output/hint-pilot") / RUN_ID
    out.mkdir(parents=True, exist_ok=True)
    try:
        return run_pilot(plan, Path("/data") / COHORT_PATH, out, volume)
    except Exception as exc:
        failure = {"state": "failed", "run_id": RUN_ID, "error": str(exc), "traceback": traceback.format_exc()}
        write_json(out / "reasoner-error.json", failure)
        volume.commit()
        return failure


def cohort_app() -> int:
    from xcortex.cloud.account import RESEARCH_ENVIRONMENT, require_account_environment, verify_workspace

    require_account_environment()
    modal = import_module("modal")
    print(json.dumps(verify_workspace(modal)), flush=True)
    image = (modal.Image.debian_slim(python_version="3.10")
             .pip_install("Pillow==12.3.0", "numpy==1.26.4")
             .env({"PYTHONPATH": "/opt/pilot", "HF_HUB_OFFLINE": "1",
                   "TRANSFORMERS_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1"})
             .add_local_file(str(Path(__file__)), "/opt/pilot/infra/modal_hint_pilot.py")
             .add_local_dir(str(ROOT / "src/xcortex/cloud"), "/opt/pilot/xcortex/cloud",
                            ignore=["**/__pycache__/**", "**/*.pyc"]))
    volume = modal.Volume.from_name("xcortex-research-data", environment_name=RESEARCH_ENVIRONMENT, version=2)
    app = modal.App("xcortex-hint-cohort", include_source=False)
    fn = app.function(image=image, volumes={"/data": volume}, cpu=3, memory=4096, timeout=900,
                      min_containers=0, max_containers=1, retries=0, scaledown_window=2,
                      serialized=True, include_source=False)(cohort_worker)
    with modal.enable_output(), app.run(environment_name=RESEARCH_ENVIRONMENT, detach=False):
        result = fn.remote()
    local = ROOT / "temp" / "hint-pilot"
    local.mkdir(parents=True, exist_ok=True)
    (local / "manifest.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["counts"]))
    return 0


def run_child(stage: str) -> int:
    from xcortex.cloud.account import require_account_environment

    if stage == "cohort":
        return cohort_app()
    from infra.modal_chestxdet_spatial import invoke, write_json

    require_account_environment()
    modal = import_module("modal")
    report = invoke(modal, {"action": "hint", "id": RUN_ID, "gpu": "A100"}, worker_entry=worker)
    target = ROOT / "temp" / "hint-pilot"
    target.mkdir(parents=True, exist_ok=True)
    name = "reasoner.json" if report["state"] == "complete" else "reasoner-error.json"
    write_json(target / name, report)
    print(json.dumps({key: report[key] for key in ("state", "error", "detector_seconds", "worker_seconds") if key in report}))
    return int(report["state"] != "complete")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("cohort", "run"), required=True)
    parser.add_argument("--child", action="store_true")
    args = parser.parse_args()
    sys.path[:0] = [str(ROOT), str(ROOT / "src")]
    if args.child:
        return run_child(args.stage)
    from xcortex.cloud.account import child_environment

    env = child_environment(root=ROOT, research_environment=True)
    env["PYTHONIOENCODING"] = "utf-8"
    return subprocess.run([CLIENT, str(Path(__file__)), "--stage", args.stage, "--child"],
                          cwd=ROOT, env=env, timeout=2400).returncode


if __name__ == "__main__":
    raise SystemExit(main())
