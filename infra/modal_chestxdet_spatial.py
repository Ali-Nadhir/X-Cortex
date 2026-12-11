"""Run the detector-first and matched MedGemma stages on the same 20 X-rays."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
from importlib import import_module
from inspect import getfile
import json
from pathlib import Path
import re
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
CLIENT = r"D:\software\cond\envs\qwen\python.exe"
DATASET = Path("benchmarks/chestxdet/d82eb07e66aae1423ba2502522bafaf10cdceb0d")
ANNOTATION_SHA = "1de7dc214e1436e37868b0f035c1c000da3510ea86dac6621fe412d542eabd3c"
SCREEN = Path("detector-screen/chestxdet-dev20-screen-v1/screen.json")
DENSE = "densenet121-res224-all"
WORK = ROOT / "temp/chestxdet-spatial"
ABLATION = "ablation-v1"
RESULTS = "ablation-v2"
MODEL_ID = "google/medgemma-1.5-4b-it"
MAX_NEW_TOKENS = 256
GENERATION_TIMEOUT = 120


def digest_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write_json(path: Path, value):
    stage = path.with_suffix(".new")
    stage.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    stage.replace(path)


def json_digest(value) -> str:
    return digest_bytes(json.dumps(value, sort_keys=True, separators=(",", ":")).encode())


def read_checked(path: Path, expected: str) -> bytes:
    data = path.read_bytes()
    if digest_bytes(data) != expected:
        raise ValueError(f"Saved artifact changed: {path.parent.name}/{path.name}")
    return data


def local_cohort() -> list[dict]:
    report = json.loads((ROOT / "temp/chestxdet-screen/screen.json").read_text(encoding="utf-8"))
    rows = {row["image_id"]: row["input_sha256"] for row in report["raw_predictions"] if row["model_id"] == DENSE}
    ids = [row["image_id"] for row in report["development"]]
    if len(ids) != 20 or len(set(ids)) != 20 or any(not re.fullmatch(r"\d+\.png", case) for case in ids):
        raise ValueError("Expected exactly the 20 saved development case IDs")
    return [{"id": case, "sha256": rows[case]} for case in ids]


def verified_gold():
    root = Path("/data") / DATASET
    raw = (root / "metadata/ChestX_Det_train.json").read_bytes()
    if digest_bytes(raw) != ANNOTATION_SHA:
        raise ValueError("ChestX-Det annotation release differs from the pinned release")
    return {row["file_name"]: row for row in json.loads(raw)}


def digest_image(path: Path, expected: str) -> None:
    if digest_bytes(path.read_bytes()) != expected:
        raise ValueError(f"Original X-ray does not match the saved detector run: {path.name}")


def release_cuda() -> None:
    import gc
    import torch
    gc.collect()
    torch.cuda.empty_cache()


def collect_spatial_evidence(root: Path, out: Path, cases, dense_scores, dense_points, display=None):
    import numpy as np
    from PIL import Image

    from infra.chestxdet_spatial_eval import canonical_box_name
    from xcortex.tools.evidence_fusion import anomaly_response, classification, detection, fuse_predictions, render_combined_overlay, segmentation
    from xcortex.tools.qfae import QFAERuntime
    from xcortex.tools.vindr_spatial import MedSAMRefiner, VinDrYOLO

    detect = VinDrYOLO("/weights/vindr_yolov8s/best.pt", device="cuda:0")
    detected = {}
    for case in cases:
        path = root / case["id"]
        digest_image(path, case["sha256"])
        with Image.open(path) as source:
            detected[case["id"]] = detect.predict(source.convert("RGB"))
    print(f"YOLO completed {len(detected)} images, {sum(map(len, detected.values()))} boxes.", flush=True)
    del detect
    release_cuda()

    refiner = MedSAMRefiner("/weights/medsam_vit_b", device="cuda:0")
    refined = {}
    for case in cases:
        with Image.open(root / case["id"]) as source:
            refined[case["id"]] = refiner.predict(source.convert("RGB"), detected[case["id"]])
    print(f"MedSAM completed {len(refined)} images, {sum(map(len, refined.values()))} masks.", flush=True)
    del refiner
    release_cuda()

    dino = Path("/weights/qfae/dinov2.safetensors")
    map_model = QFAERuntime(Path("/weights/qfae/chest.pth"), Path("/weights/qfae/mae.safetensors"),
                            device="cuda:0", dino_checkpoint=dino if dino.is_file() else None)
    mapped = {}
    for case in cases:
        with Image.open(root / case["id"]) as source:
            mapped[case["id"]] = map_model.infer(source.convert("RGB"))
    print(f"QFAE completed {len(mapped)} images.", flush=True)
    del map_model
    release_cuda()

    # A shared display ceiling limits saturated pixels. Raw maps and peak scoring
    # use the original values. This rendering scale is not a detector threshold.
    if display is None:
        display = max(float(np.quantile(np.concatenate([value.native_map.ravel() for value in mapped.values()]), .99)), 1e-8)
    evidence_rows = []
    raster_count = 0
    for case in cases:
        case_id = case["id"]
        stem = Path(case_id).stem
        folder = out / stem
        folder.mkdir(exist_ok=True)
        with Image.open(root / case_id) as source:
            rgb = source.convert("RGB")
        model_map = mapped[case_id]
        predictions = [anomaly_response(
            "qfae-map", "QFAE", np.clip(model_map.aligned_map, 0, display), image_size=rgb.size,
            artifact="rasters.npz:qfae_raw", score=model_map.image_score,
            score_type="QFAE reconstruction difference", display_range=(0, display), display_alpha=.20,
        )]
        arrays = {"qfae_raw": model_map.aligned_map, "qfae_native": model_map.native_map}
        dense = dense_scores[case_id]
        if dense["input_sha256"] != case["sha256"]:
            raise ValueError("DenseNet scores belong to another input")
        for name, value in dense["scores"].items():
            if value >= dense_points[name]:
                predictions.append(classification(f"dense:{name}", "DenseNet", name, value,
                                                  score_type="raw sigmoid", threshold=dense_points[name]))
        for proposal in detected[case_id]:
            coords = np.asarray(proposal.box_xyxy_norm) * [*rgb.size, *rgb.size]
            predictions.append(detection(proposal.detection_id, "VinDr YOLO", canonical_box_name(proposal.label),
                                         proposal.score, coords, image_size=rgb.size, source_label=proposal.label,
                                         score_type="YOLO class confidence", threshold=.25))
        for mask in refined[case_id]:
            if not mask.mask.any():
                continue
            key = f"medsam_{len(arrays)}"
            arrays[key] = mask.mask
            predictions.append(segmentation(f"mask:{mask.detection_id}", "MedSAM", canonical_box_name(mask.label), mask.mask,
                                            image_size=rgb.size, artifact=f"rasters.npz:{key}",
                                            parent_proposal_id=mask.detection_id, source_label=mask.label,
                                            score=mask.score, score_type="MedSAM predicted mask quality"))
        packet = fuse_predictions(predictions, rgb.size)
        rasters = {p.proposal.proposal_id: p.raster for p in predictions if p.raster is not None}
        overlay = render_combined_overlay(rgb, packet, rasters)
        if overlay is None or overlay.size != rgb.size or np.array_equal(np.asarray(overlay), np.asarray(rgb)):
            raise ValueError(f"Expected one nonempty Q1 of the original size: {case_id}")
        overlay.save(folder / "Q1.png")
        np.savez_compressed(folder / "rasters.npz", **arrays)
        raster_count += len(arrays)
        ledger = packet.compact_ledger()
        write_json(folder / "evidence.json", ledger)
        write_json(folder / "full-proposals.json", packet.model_dump(mode="json"))
        digest_image(root / case_id, case["sha256"])
        evidence_rows.append({"case_id": case_id, "q0_sha256": case["sha256"],
                              "q1_sha256": digest_bytes((folder / "Q1.png").read_bytes()),
                              "evidence_sha256": digest_bytes((folder / "evidence.json").read_bytes()),
                              "boxes": len(detected[case_id]), "masks": sum(bool(m.mask.any()) for m in refined[case_id])})
    return evidence_rows, detected, refined, mapped, display, raster_count


def _run_detectors(plan, root: Path, out: Path, volume) -> dict:
    import torch
    from PIL import Image

    from infra.chestxdet_spatial_eval import score_regions, spatial_totals

    start = time.perf_counter()
    cases = plan["cases"]
    prior = json.loads((Path("/output") / SCREEN).read_text(encoding="utf-8"))
    dense_points = prior["operating_points"][f"{DENSE}:official_x1"]
    dense_scores = {r["image_id"]: r for r in prior["raw_predictions"] if r["model_id"] == DENSE}
    evidence_rows, detected, refined, mapped, display, raster_count = collect_spatial_evidence(
        root, out, cases, dense_scores, dense_points,
    )
    # Ground truth enters for scoring only, after prediction and rendering.
    gold = verified_gold()
    evaluated = []
    for case in cases:
        case_id = case["id"]
        with Image.open(root / case_id) as source:
            evaluated.append(score_regions(case_id, gold[case_id], source.size, detected[case_id],
                                           tuple(mask for mask in refined[case_id] if mask.mask.any()),
                                           mapped[case_id].aligned_map))
    totals = spatial_totals(evaluated)
    if totals["case_count"] != 20 or totals["annotation_count"] != 62:
        raise ValueError("Detector evaluation did not match the reviewed cohort")
    result = {"state": "complete", "run_id": plan["id"], "cases": evidence_rows,
              "spatial_metrics": totals, "scored_regions": evaluated,
              "qfae_display_ceiling": display, "rasters_saved": raster_count,
              "detector_seconds": time.perf_counter() - start,
              "hardware": torch.cuda.get_device_name(0), "medgemma_executed": False}
    write_json(out / "detectors.json", result)
    volume.commit()
    return result


def _checked_detector_run(plan, root: Path, out: Path):
    raw_report = (out / "detectors.json").read_bytes()
    report = json.loads(raw_report)
    rows = report["cases"]
    planned = {case["id"]: case["sha256"] for case in plan["cases"]}
    observed = {row["case_id"]: row["q0_sha256"] for row in rows}
    if (report["state"] != "complete" or report["run_id"] != plan["id"]
            or len(rows) != len(planned) or observed != planned):
        raise ValueError("The detector report does not match the fixed development cohort")
    for row in rows:
        case_id = row["case_id"]
        folder = out / Path(case_id).stem
        digest_image(root / case_id, row["q0_sha256"])
        read_checked(folder / "Q1.png", row["q1_sha256"])
        read_checked(folder / "evidence.json", row["evidence_sha256"])
    return digest_bytes(raw_report), {row["case_id"]: row for row in rows}


def _checked_ablation(out, detector_sha, provenance):
    report = json.loads((out / ABLATION / "prepared.json").read_bytes())
    rows = report["cases"]
    cases = {row["case_id"]: row for row in rows}
    if (report["state"] != "complete" or report["protocol"] != ABLATION
            or report["detectors_sha256"] != detector_sha
            or len(cases) != len(rows) or cases.keys() != provenance.keys()):
        raise ValueError("Prepared inputs do not match the saved detector run")
    for case_id, row in cases.items():
        folder = out / ABLATION / Path(case_id).stem
        read_checked(folder / "Q1-boxes.png", row["boxes_image_sha256"])
        read_checked(folder / "boxes-evidence.json", row["boxes_evidence_sha256"])
    return report, cases


def _prepare_reasoner(plan, root: Path, out: Path, volume) -> dict:
    from PIL import Image

    from xcortex.tools.evidence_fusion import UnifiedEvidencePacket, render_combined_overlay

    detector_sha, provenance = _checked_detector_run(plan, root, out)
    target = out / ABLATION
    if (target / "prepared.json").is_file():
        report, _ = _checked_ablation(out, detector_sha, provenance)
        return report
    rows = []
    for case in plan["cases"]:
        case_id = case["id"]
        stem = Path(case_id).stem
        source = out / stem
        packet = UnifiedEvidencePacket.model_validate_json((source / "full-proposals.json").read_bytes())
        ledger = json.loads((source / "evidence.json").read_bytes())
        if json_digest(packet.compact_ledger()) != json_digest(ledger):
            raise ValueError(f"Saved proposals do not reproduce the detector ledger: {case_id}")
        keep = {("detection", "VinDr YOLO"), ("classification", "DenseNet")}
        candidates = []
        expected_proposals = {}
        for candidate in ledger["candidates"]:
            for proposal in candidate["proposals"]:
                if (proposal["kind"], proposal["detector_id"]) in keep:
                    expected_proposals[proposal["proposal_id"]] = proposal
        for candidate in packet.candidates:
            proposals = tuple(p for p in candidate.proposals if (p.kind, p.detector_id) in keep)
            if proposals:
                candidates.append(candidate.model_copy(update={"proposals": proposals}))
        subset = packet.model_copy(update={"candidates": tuple(candidates)})
        boxes_ledger = subset.compact_ledger()
        retained = {p["proposal_id"]: p for c in boxes_ledger["candidates"] for p in c["proposals"]}
        if json_digest(retained) != json_digest(expected_proposals):
            raise ValueError(f"Box IDs or named suggestions changed for {case_id}")
        with Image.open(root / case_id) as image:
            rgb = image.convert("RGB")
        if rgb.size != subset.image_size:
            raise ValueError(f"Saved proposals have the wrong image size: {case_id}")
        overlay = render_combined_overlay(rgb, subset)
        folder = target / stem
        folder.mkdir(parents=True, exist_ok=True)
        # Both assisted arms have two images, even when YOLO drew no boxes.
        (rgb if overlay is None else overlay).save(folder / "Q1-boxes.png")
        write_json(folder / "boxes-evidence.json", boxes_ledger)
        rows.append({"case_id": case_id,
                     "boxes_image_sha256": digest_bytes((folder / "Q1-boxes.png").read_bytes()),
                     "boxes_evidence_sha256": digest_bytes((folder / "boxes-evidence.json").read_bytes()),
                     "boxes": sum(p["kind"] == "detection" for p in retained.values()),
                     "dense_hints": sum(p["kind"] == "classification" for p in retained.values())})
    result = {"state": "complete", "run_id": plan["id"], "protocol": ABLATION,
              "detectors_sha256": detector_sha, "cases": rows}
    write_json(target / "prepared.json", result)
    volume.commit()
    return result


def medgemma_settings():
    from xcortex.config import Settings

    settings = Settings()
    settings.models.medgemma_id = MODEL_ID
    settings.models.device = "cuda"
    settings.models.dtype = "bfloat16"
    settings.models.local_files_only = True
    settings.models.max_new_tokens = MAX_NEW_TOKENS
    settings.models.generation_timeout_seconds = GENERATION_TIMEOUT
    settings.paths.weights = "/weights"
    settings.paths.data = "/data"
    settings.rag.enabled = False
    return settings


def _run_reasoner(plan, root: Path, out: Path, volume) -> dict:
    import torch

    from infra.chestxdet_spatial_eval import ANSWER_SCHEMA, CONDITIONS, build_messages, paired_results, parse_answer
    from xcortex.core.backends.medgemma_batch import MedGemmaBatchBackend

    start = time.perf_counter()
    target = out / RESULTS
    detector_sha, provenance = _checked_detector_run(plan, root, out)
    prepared, boxes = _checked_ablation(out, detector_sha, provenance)
    conversations = {}
    inputs = {}
    for case in plan["cases"]:
        case_id = case["id"]
        query = root / case_id
        full = out / query.stem
        reduced = out / ABLATION / query.stem
        for condition in CONDITIONS:
            key = (case_id, condition)
            paths = None
            hashes = [case["sha256"]]
            evidence_sha = None
            if condition == "boxes_and_named":
                paths = reduced / "Q1-boxes.png", reduced / "boxes-evidence.json"
                hashes.append(boxes[case_id]["boxes_image_sha256"])
                evidence_sha = boxes[case_id]["boxes_evidence_sha256"]
            elif condition == "detector_evidence":
                paths = full / "Q1.png", full / "evidence.json"
                hashes.append(provenance[case_id]["q1_sha256"])
                evidence_sha = provenance[case_id]["evidence_sha256"]
            messages = build_messages(query, paths[0], json.loads(paths[1].read_bytes())) if paths else build_messages(query)
            conversations[key] = messages
            inputs[key] = {"case_id": case_id, "condition": condition, "image_sha256": hashes,
                           "evidence_sha256": evidence_sha, "message_sha256": json_digest(messages)}
    settings = medgemma_settings()
    model_dir = Path(settings.resolve_model(MODEL_ID))
    hardware = torch.cuda.get_device_name(0)
    batch_size = 2 if torch.cuda.get_device_properties(0).total_memory < 30 * 1024**3 else 4
    protocol = {"name": RESULTS, "model": MODEL_ID,
                "model_index_sha256": digest_bytes((model_dir / "model.safetensors.index.json").read_bytes()),
                "backend_sha256": digest_bytes(Path(getfile(MedGemmaBatchBackend)).read_bytes()),
                "conditions": CONDITIONS, "decoding": "greedy_schema_constrained", "schema": ANSWER_SCHEMA,
                "max_new_tokens": MAX_NEW_TOKENS, "generation_timeout_seconds": GENERATION_TIMEOUT,
                "dtype": "bfloat16", "hardware": hardware, "batch_size": batch_size, "retrieval": False,
                "prepared_sha256": json_digest(prepared), "annotation_sha256": ANNOTATION_SHA,
                "inputs": list(inputs.values())}
    protocol_sha = json_digest(protocol)
    final_path = target / "reasoner.json"
    progress_path = target / "reasoner-progress.json"
    target.mkdir(exist_ok=True)
    saved = final_path if final_path.is_file() else progress_path
    records = []
    if saved.is_file():
        prior = json.loads(saved.read_bytes())
        if prior["protocol_sha256"] != protocol_sha:
            raise ValueError("Existing ablation answers use different inputs, settings or GPU")
        records = prior["records"]
        if saved == final_path:
            return prior
    completed = {(row["case_id"], row["condition"]) for row in records}
    if len(completed) != len(records) or not completed <= inputs.keys():
        raise ValueError("Ablation checkpoint contains duplicate or unknown cases")
    backend = MedGemmaBatchBackend(settings)
    print(f"MedGemma worker started on {hardware}; {len(completed)}/{len(inputs)} answers saved.", flush=True)
    for condition in CONDITIONS:
        ordered = [(case["id"], condition) for case in plan["cases"]]
        for begin in range(0, len(ordered), batch_size):
            group = ordered[begin:begin+batch_size]
            done = completed.intersection(group)
            if done == set(group):
                continue
            if done:
                raise ValueError("Ablation checkpoint contains a partial batch")
            messages = [conversations[key] for key in group]
            results = backend.generate_batch(messages, response_schema=ANSWER_SCHEMA)
            if any(row["finish_reason"] == "timeout" for row in results):
                raise TimeoutError(f"MedGemma timed out in {condition}; the unfinished batch was not scored")
            for key, generation in zip(group, results, strict=True):
                if generation["image_count"] != len(inputs[key]["image_sha256"]):
                    raise ValueError("MedGemma did not process the expected images")
                answer = error = None
                if generation["status"] == "completed":
                    try:
                        answer = parse_answer(generation["text"])
                    except ValueError as exc:
                        error = str(exc)
                else:
                    error = generation.get("error") or generation.get("finish_reason")
                records.append({**inputs[key], "answer": answer,
                                "validation_error": error, "generation": generation})
            print(f"{condition} | {begin+len(group)}/20 cases.", flush=True)
            write_json(progress_path, {"protocol_sha256": protocol_sha, "records": records})
            volume.commit()
    gold = verified_gold()
    truth = {case["id"]: sorted(set(gold[case["id"]]["syms"])) for case in plan["cases"]}
    result = {"state": "complete", "run_id": plan["id"], "records": records,
              "paired_metrics": paired_results(records, truth), "labels_for_scoring": truth,
              "worker_seconds": time.perf_counter() - start, "hardware": torch.cuda.get_device_name(0),
              "retrieval": False, "batch_size": batch_size, "protocol": protocol, "protocol_sha256": protocol_sha}
    write_json(final_path, result)
    volume.commit()
    return result


def worker(plan):
    import traceback

    from infra.modal_chestxdet_spatial import ABLATION, DATASET, MODEL_ID, RESULTS, _prepare_reasoner, _run_detectors, _run_reasoner, write_json
    from xcortex.cloud.account import RESEARCH_ENVIRONMENT

    modal = import_module("modal")
    volume = modal.Volume.from_name("xcortex-research-output", environment_name=RESEARCH_ENVIRONMENT, version=2)
    root = Path("/data") / DATASET / "train"
    out = Path("/output/chestxdet-spatial") / plan["id"]
    error_dir = {"detectors": out, "prepare": out / ABLATION, "reasoner": out / RESULTS}[plan["action"]]
    if plan["action"] == "detectors":
        out.mkdir(parents=True, exist_ok=False)
    elif not (out / "detectors.json").is_file():
        raise ValueError("Use a completed detector run ID")
    try:
        if plan["action"] == "prepare":
            from xcortex.model_files import inspect_model

            weights = Path("/weights/hf") / MODEL_ID.replace("/", "__")
            status = inspect_model(weights)
            if not status["installed"]:
                raise ValueError(f"MedGemma preflight: {status['reason']}")
            result = _prepare_reasoner(plan, root, out, volume)
            return {**result, "medgemma_tensor_files": status["files"],
                    "medgemma_tensor_bytes": status["total_bytes"]}
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA required for the spatial experiment")
        torch.set_num_threads(4)
        action = _run_detectors if plan["action"] == "detectors" else _run_reasoner
        return action(plan, root, out, volume)
    except Exception as exc:
        result = {"state": "failed", "action": plan["action"], "run_id": plan["id"],
                  "error": str(exc), "traceback": traceback.format_exc()}
        error_dir.mkdir(parents=True, exist_ok=True)
        write_json(error_dir / f"{plan['action']}-error.json", result)
        volume.commit()
        return result


def invoke(modal, plan, worker_entry=worker):
    from xcortex.cloud.account import RESEARCH_ENVIRONMENT

    image = modal.Image.debian_slim(python_version="3.10")
    cpu_only = plan["action"] == "prepare"
    if cpu_only:
        image = image.pip_install("Pillow==12.3.0", "pydantic==2.13.4", "numpy==1.26.4")
    else:
        # Match cached layers from the 20-image MedGemma pilot.
        image = (image.pip_install("torch==2.6.0", "torchvision==0.21.0", index_url="https://download.pytorch.org/whl/cu124")
                 .pip_install("transformers==5.15.1", "accelerate==1.14.0", "safetensors==0.8.0",
                              "huggingface-hub==1.28.0", "sentencepiece==0.2.2", "Pillow==12.3.0",
                              "pydantic==2.13.4", "langgraph==1.2.18", "PyYAML==6.0.3",
                              "pydicom==3.0.2", "httpx==0.28.1", "psutil==7.2.2", "numpy==1.26.4"))
    image = image.env({"PYTHONPATH": "/opt/pilot", "HF_HUB_OFFLINE": "1",
                       "TRANSFORMERS_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1"})
    if plan["action"] in {"detectors", "binary", "hint", "location"}:
        image = (image.pip_install("timm==1.0.14", "opencv-python-headless==4.11.0.86", "scipy==1.15.3",
                                   "requests", "matplotlib", "polars", "ultralytics-thop", "nvidia-ml-py")
                 .run_commands("python -m pip install --no-deps ultralytics==8.4.91")
                 .env({"ULTRALYTICS_SAFE_LOAD": "true", "YOLO_AUTOINSTALL": "false",
                       "YOLO_CONFIG_DIR": "/tmp/xcortex-ultralytics"}))
    if plan["action"] in {"reasoner", "binary", "hint", "location"}:
        image = image.pip_install("lm-format-enforcer==0.11.3")
    if plan["action"] == "hint":
        for name in ("hint_pilot_eval.py", "modal_hint_pilot.py"):
            image = image.add_local_file(str(ROOT / "infra" / name), f"/opt/pilot/infra/{name}")
    if plan["action"] == "location":
        for name in ("hint_pilot_eval.py", "modal_hint_pilot.py", "location_pilot_eval.py", "modal_location_pilot.py"):
            image = image.add_local_file(str(ROOT / "infra" / name), f"/opt/pilot/infra/{name}")
    if plan["action"] == "binary":
        image = image.pip_install("torchxrayvision==1.3.5", "scikit-image==0.24.0", "pandas==2.2.3")
        for name in ("modal_chestxdet_binary.py", "chestxdet_binary_eval.py", "chestxdet_binary_oracle.py"):
            image = image.add_local_file(str(ROOT / "infra" / name), f"/opt/pilot/infra/{name}")
    image = (image.add_local_dir(str(ROOT / "src" / "xcortex"), "/opt/pilot/xcortex",
                                 ignore=["**/__pycache__/**", "**/*.pyc"])
             .add_local_file(str(Path(__file__)), "/opt/pilot/infra/modal_chestxdet_spatial.py")
             .add_local_file(str(ROOT / "infra/chestxdet_spatial_eval.py"), "/opt/pilot/infra/chestxdet_spatial_eval.py"))
    mounts = {}
    for name in ("weights", "data", "output"):
        volume = modal.Volume.from_name(f"xcortex-research-{name}", environment_name=RESEARCH_ENVIRONMENT, version=2)
        mounts[f"/{name}"] = volume if name == "output" else volume.with_mount_options(read_only=True)
    app = modal.App(f"xcortex-spatial-{plan['action']}", include_source=False)
    gpu = ["L40S", "L4", "A100"] if plan["gpu"] == "auto" else plan["gpu"]
    fn = app.function(image=image, volumes=mounts, gpu=None if cpu_only else gpu,
                      cpu=2 if cpu_only else 4, memory=4096 if cpu_only else 16384,
                      timeout=180 if cpu_only else 900, min_containers=0, max_containers=1, scaledown_window=2, retries=0,
                      single_use_containers=True, serialized=True, include_source=False)(worker_entry)
    with modal.enable_output(), app.run(environment_name=RESEARCH_ENVIRONMENT, detach=False):
        if plan["action"] not in {"reasoner", "binary", "hint", "location"}:
            return fn.remote(plan)
        call = fn.spawn(plan)
        print(f"Modal app {app.app_id}, call {call.object_id}. Waiting for a GPU.", flush=True)
        deadline = time.monotonic() + 180
        while time.monotonic() < deadline:
            try:
                return call.get(timeout=30)
            except TimeoutError:
                stats = fn.get_current_stats()
                print(f"Modal queue: {stats.backlog} waiting, {stats.num_total_runners} runners, "
                      f"{stats.num_running_inputs} running.", flush=True)
                if stats.num_running_inputs:
                    return call.get(timeout=930)
        call.cancel()
        return {"state": "queued_timeout", "run_id": plan["id"], "app_id": app.app_id,
                "error": "No running GPU input observed in 180 seconds; the call was cancelled"}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("detectors", "prepare", "reasoner"))
    parser.add_argument("--run-id")
    parser.add_argument("--gpu", choices=("L40S", "L4", "A100", "auto"), default="L40S")
    parser.add_argument("--child", action="store_true")
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT / "src"))
    from xcortex.cloud.account import child_environment, require_account_environment, verify_workspace

    if args.run_id and not re.fullmatch(r"dev20-[0-9TZ]+", args.run_id):
        parser.error("Invalid spatial run ID")
    if args.action != "detectors" and not args.run_id:
        parser.error("The prepare and reasoner stages require the completed detector run ID")
    run_id = args.run_id or datetime.now(timezone.utc).strftime("dev20-%Y%m%dT%H%M%S%fZ")
    if not args.child:
        env = child_environment(root=ROOT, research_environment=True)
        env["PYTHONIOENCODING"] = "utf-8"
        return subprocess.run([CLIENT, str(Path(__file__)), args.action, "--run-id", run_id, "--gpu", args.gpu, "--child"],
                              cwd=ROOT, env=env, timeout=1400).returncode
    require_account_environment()
    modal = import_module("modal")
    print(json.dumps({**verify_workspace(modal), "id": run_id}), flush=True)
    report = invoke(modal, {"action": args.action, "id": run_id, "cases": local_cohort(), "gpu": args.gpu})
    target = WORK / run_id
    if args.action == "prepare":
        target /= ABLATION
    elif args.action == "reasoner":
        target /= RESULTS
    target.mkdir(parents=True, exist_ok=True)
    name = "prepared" if args.action == "prepare" else args.action
    suffix = "" if report["state"] == "complete" else "-error"
    write_json(target / f"{name}{suffix}.json", report)
    print(json.dumps({k: v for k, v in report.items() if k in {"state", "run_id", "error", "spatial_metrics", "paired_metrics", "medgemma_tensor_bytes"}}))
    return int(report["state"] != "complete")


if __name__ == "__main__":
    raise SystemExit(main())
