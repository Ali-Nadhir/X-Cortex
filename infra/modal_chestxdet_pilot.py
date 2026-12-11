"""Run the matched 20-case ChestX-Det development pilot in one Modal container."""
from __future__ import annotations

import argparse
import hashlib
from importlib import import_module
import json
from pathlib import Path
import math
import re
import subprocess
import sys
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "temp" / "chestxdet-pilot"
SCREEN = "detector-screen/chestxdet-dev20-screen-v1/screen.json"
DATASET = "benchmarks/chestxdet/d82eb07e66aae1423ba2502522bafaf10cdceb0d"
REASONER = "google/medgemma-1.5-4b-it"
REASONER_REVISION = "91850547d9f0b2fdd21aa7c5f4f3d1a8a52c243b"
DENSE = "densenet121-res224-all"
BIOVIL = "biovil_t"
DENSE_MULTIPLIER = 0.0625
BIOVIL_MARGIN = 0.0
CLIENT_PYTHON = r"D:\software\cond\envs\qwen\python.exe"


def digest_json(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def prepare_cases(screen: dict, labels, image_root: Path | None = None) -> tuple[list[dict], dict, dict]:
    """Build evidence from saved scores and keep the annotation key separate."""
    if screen.get("state") != "complete" or screen["plan"]["dataset"].lstrip("/") != DATASET:
        raise ValueError("Expected the completed, pinned detector development screen")
    samples = screen["development"]
    ids = [row["image_id"] for row in samples]
    if len(ids) != 20 or len(set(ids)) != 20 or any(not re.fullmatch(r"[0-9]+\.png", case) for case in ids):
        raise ValueError("Expected the same 20 unique ChestX-Det training cases")
    known = set(labels)
    gold = {row["image_id"]: row["gold_labels"] for row in samples}
    if any(len(values) != len(set(values)) or not set(values) <= known for values in gold.values()):
        raise ValueError("Invalid development annotations")
    raw = {}
    for row in screen["raw_predictions"]:
        key = (row["image_id"], row["model_id"])
        if key in raw or key[0] not in gold:
            raise ValueError("Unexpected or duplicate detector outputs")
        raw[key] = row
    thresholds = {
        DENSE: {label: score * DENSE_MULTIPLIER for label, score in screen["operating_points"][DENSE + ":official_x1"].items()},
        BIOVIL: dict.fromkeys(labels, BIOVIL_MARGIN),
    }
    cases, covered, total, burden, all_label_images = [], 0, 0, 0, 0
    for case in ids:
        sha256 = raw[case, DENSE]["input_sha256"]
        candidates = []
        for model_id, cutoffs in thresholds.items():
            row = raw[case, model_id]
            if (row["input_sha256"] != sha256 or set(row["scores"]) != set(cutoffs)
                    or not set(cutoffs) <= known):
                raise ValueError("Detector evidence does not match the query or model ontology")
            for label, score in row["scores"].items():
                cutoff = cutoffs[label]
                if not math.isfinite(score) or not math.isfinite(cutoff):
                    raise ValueError("Nonfinite detector score or cutoff")
                if score >= cutoff:
                    candidates.append({"label": label, "detector_id": model_id, "score": score,
                                       "score_type": row["score_type"], "threshold": cutoff})
        if image_root is not None:
            path = image_root / case
            if hashlib.sha256(path.read_bytes()).hexdigest() != sha256:
                raise ValueError(f"Input changed since the detector screen: {case}")
        proposed = {candidate["label"] for candidate in candidates}
        covered += len(proposed & set(gold[case]))
        total += len(gold[case])
        burden += len(proposed)
        all_label_images += proposed == known
        cases.append({"case_id": case, "image_sha256": sha256, "candidates": candidates})
    if (covered, total, burden, all_label_images) != (39, 39, 241, 11):
        raise ValueError("Candidate reconstruction did not reproduce development calibration")
    return cases, gold, {"covered": covered, "annotated": total, "total_candidates": burden,
                         "mean_candidates": burden / len(cases), "all_label_images": all_label_images,
                         "densenet_multiplier": DENSE_MULTIPLIER, "biovil_margin": BIOVIL_MARGIN}


def run_worker(plan: dict) -> dict:
    import time
    import traceback
    from importlib.metadata import version

    import torch

    from infra.modal_chestxdet_pilot import DATASET, REASONER, SCREEN, digest_json, prepare_cases
    from xcortex.cloud.account import RESEARCH_ENVIRONMENT
    from xcortex.config import Settings
    from xcortex.core.backends.medgemma_batch import MedGemmaBatchBackend
    from xcortex.evaluation.chestxdet_pilot import ANSWER_SCHEMA, CONDITIONS, LABELS, build_messages, parse_answer, summarize

    started = time.perf_counter()
    modal = import_module("modal")
    out_volume = modal.Volume.from_name("xcortex-research-output", environment_name=RESEARCH_ENVIRONMENT, version=2)
    output = Path("/output") / "chestxdet-pilot" / plan["run_id"]
    output.mkdir(parents=True, exist_ok=False)
    records: list[dict] = []
    batches: list[dict] = []
    receipt = {"plan": plan, "records": records, "batches": batches}

    def save(state: str, **extra):
        if "gpu" in receipt:
            receipt["gpu"]["peak_allocated_bytes"] = torch.cuda.max_memory_allocated(0)
        result = {**receipt, "state": state, "worker_seconds": time.perf_counter() - started, **extra}
        stage = output / "report.new"
        stage.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        stage.replace(output / "report.json")
        out_volume.commit()
        return result

    try:
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("CUDA BF16 support is required for the pilot")
        torch.cuda.reset_peak_memory_stats(0)
        torch.set_num_threads(4)
        image_root = Path("/data") / DATASET / "train"
        screen = json.loads((Path("/output") / SCREEN).read_text(encoding="utf-8"))
        if digest_json(screen) != plan["detector_screen_digest"]:
            raise ValueError("Remote detector cache differs from the reviewed local copy")
        cases, gold, coverage = prepare_cases(screen, LABELS, image_root)
        receipt["detector_coverage"] = coverage
        receipt["answer_schema_sha256"] = digest_json(ANSWER_SCHEMA)
        receipt["image_hashes"] = {case["case_id"]: case["image_sha256"] for case in cases}
        receipt["gpu"] = {
            "name": torch.cuda.get_device_name(0),
            "torch": str(torch.__version__),
            "cuda": torch.version.cuda,
            "transformers": version("transformers"),
            "memory_bytes": torch.cuda.get_device_properties(0).total_memory,
        }
        settings = Settings()
        settings.models.medgemma_id = REASONER
        settings.models.device = "cuda"
        settings.models.dtype = "bfloat16"
        settings.models.local_files_only = True
        settings.models.max_new_tokens = plan["max_new_tokens"]
        settings.models.generation_timeout_seconds = 120
        settings.paths.weights = "/weights"
        settings.paths.data = "/data"
        settings.rag.enabled = False
        backend = MedGemmaBatchBackend(settings)

        def evaluate(group: list[tuple[dict, str]]):
            if time.perf_counter() - started > 730:
                raise TimeoutError("Pilot limit reached at a batch boundary")
            messages = [
                build_messages(image_root / case["case_id"], condition,
                               case["candidates"] if condition == "detectors" else None)
                for case, condition in group
            ]
            batch_started = time.perf_counter()
            answers = backend.generate_batch(messages, response_schema=ANSWER_SCHEMA)
            if len(answers) != len(group):
                raise RuntimeError("Batch did not return one independent response per case")
            batch_seconds = time.perf_counter() - batch_started
            batch_id = len(batches) + 1
            batches.append({"id": batch_id, "size": len(group), "seconds": batch_seconds,
                            "telemetry": backend.last_run})
            valid = 0
            for (case, condition), response in zip(group, answers, strict=True):
                answer, error = None, None
                if response["status"] == "completed":
                    try:
                        answer = parse_answer(response["text"])
                    except ValueError as exc:
                        error = str(exc)
                else:
                    error = response.get("error") or response.get("finish_reason")
                record = {"case_id": case["case_id"], "condition": condition, "batch_id": batch_id,
                          "answer": answer, "validation_error": error, "generation": response}
                if condition == "detectors":
                    record["candidates"] = sorted({proposal["label"] for proposal in case["candidates"]})
                records.append(record)
                valid += answer is not None
            print(f"Batch {batch_id} | size {len(group)} | valid {valid} | {batch_seconds:.1f}s", flush=True)

        # Exercise every arm in one single-row and one multi-row input across
        # the first two cases before proceeding with the evaluation.
        smoke = [(case, condition) for case in cases[:2] for condition in CONDITIONS]
        evaluate(smoke[:1])
        evaluate(smoke[1:3])
        evaluate(smoke[3:])
        valid_conditions = {record["condition"] for record in records if record["answer"] is not None}
        valid_count = sum(record["answer"] is not None for record in records)
        receipt["smoke"] = {"attempted": len(smoke), "valid": valid_count,
                            "valid_conditions": sorted(valid_conditions)}
        if valid_count < len(smoke) - 1 or valid_conditions != set(CONDITIONS):
            return save("smoke_failed")
        save("smoke_passed")

        # Similar prompt lengths within each condition reduce padding. The
        # last batch of a condition may have fewer rows than the configured size.
        size = plan["batch_size"]
        for condition in CONDITIONS:
            for start in range(2, len(cases), size):
                evaluate([(case, condition) for case in cases[start:start + size]])
                if len(batches) % 4 == 0:
                    save("in_progress")
        if len(records) != 60:
            raise RuntimeError("Pilot must record all 60 case/condition outcomes")
        return save("complete", metrics=summarize(records, gold), gold_by_case=gold,
                    model_loading=backend.load_metadata)
    except Exception as exc:
        # Preserve partial results and a traceback inside the isolated research
        # output volume. The launcher prints the error type and stage only.
        return save("failed", error_type=type(exc).__name__, error=str(exc),
                    traceback=traceback.format_exc())


def invoke(sdk, plan):
    from xcortex.cloud.account import RESEARCH_ENVIRONMENT

    # Reuse the detector screen's Python/CUDA base layer. Only the dependencies
    # needed by the existing MedGemma loader and its import graph are added.
    image = (sdk.Image.debian_slim(python_version="3.10")
             .pip_install("torch==2.6.0", "torchvision==0.21.0", index_url="https://download.pytorch.org/whl/cu124")
             .pip_install("transformers==5.15.1", "accelerate==1.14.0", "safetensors==0.8.0",
                          "huggingface-hub==1.28.0", "sentencepiece==0.2.2", "Pillow==12.3.0",
                          "pydantic==2.13.4", "langgraph==1.2.18", "PyYAML==6.0.3",
                          "pydicom==3.0.2", "httpx==0.28.1", "psutil==7.2.2", "numpy==1.26.4")
             .env({"PYTHONPATH": "/opt/pilot", "HF_HUB_OFFLINE": "1",
                   "TRANSFORMERS_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1"})
             .pip_install("lm-format-enforcer==0.11.3")
             .add_local_dir(str(ROOT / "src" / "xcortex"), "/opt/pilot/xcortex",
                            ignore=["**/__pycache__/**", "**/*.pyc"])
             .add_local_file(str(Path(__file__).resolve()), "/opt/pilot/infra/modal_chestxdet_pilot.py"))
    volumes = {}
    for role in ("weights", "data", "output"):
        volume = sdk.Volume.from_name(f"xcortex-research-{role}", environment_name=RESEARCH_ENVIRONMENT, version=2)
        volumes[f"/{role}"] = volume if role == "output" else volume.with_mount_options(read_only=True)
    app = sdk.App("xcortex-chestxdet-medgemma-pilot", include_source=False)
    fn = app.function(image=image, volumes=volumes, gpu="L40S", cpu=4, memory=16384,
                      timeout=900, min_containers=0, max_containers=1, scaledown_window=2,
                      retries=0, single_use_containers=True, serialized=True, include_source=False)(run_worker)
    with sdk.enable_output(), app.run(environment_name=RESEARCH_ENVIRONMENT, detach=False):
        return fn.remote(plan)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["plan", "run"])
    parser.add_argument("--batch-size", choices=[2, 4, 8], type=int, default=4)
    parser.add_argument("--max-new-tokens", choices=[512, 768, 1024], type=int, default=512)
    parser.add_argument("--child", action="store_true")
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT / "src"))
    from xcortex.cloud.account import child_environment, require_account_environment, verify_workspace

    screen = json.loads((ROOT / "temp" / "chestxdet-screen" / "screen.json").read_text(encoding="utf-8"))
    _, _, coverage = prepare_cases(screen, screen["plan"]["labels"])
    source = [Path(__file__), ROOT / "src/xcortex/evaluation/chestxdet_pilot.py",
              ROOT / "src/xcortex/core/backends/medgemma_batch.py"]
    plan = {
        "run_id": datetime.now(timezone.utc).strftime("dev20-%Y%m%dT%H%M%S%fZ"),
        "dataset": DATASET, "model": REASONER, "model_revision": REASONER_REVISION,
        "split": "development_train", "heldout_result": False, "retrieval_enabled": False,
        "detector_screen_digest": digest_json(screen), "detector_coverage": coverage,
        "source_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in source},
        "decoding": "greedy_schema_constrained",
        "smoke_rule": "at least five valid answers out of six, including every condition",
        "dtype": "bfloat16", "cases": 20, "conditions": 3,
        "batch_size": args.batch_size, "max_new_tokens": args.max_new_tokens,
    }
    if args.action == "plan":
        print(json.dumps(plan, indent=2))
        return 0
    if not args.child:
        environment = child_environment(root=ROOT, research_environment=True)
        environment["PYTHONIOENCODING"] = "utf-8"
        return subprocess.run([CLIENT_PYTHON, str(Path(__file__).resolve()), "run", "--child",
                               "--batch-size", str(args.batch_size), "--max-new-tokens", str(args.max_new_tokens)],
                              cwd=ROOT, env=environment,
                              timeout=1800).returncode
    require_account_environment()
    modal = import_module("modal")
    credential_identity = verify_workspace(modal)
    print(json.dumps({"stage": "identity_verified", "run_id": plan["run_id"], **credential_identity}), flush=True)
    output = WORK / plan["run_id"]
    output.mkdir(parents=True)
    (output / "plan.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    report = invoke(modal, plan)
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"state": report["state"], "run_id": plan["run_id"], "local_output": str(output),
                      "records": len(report["records"]), "error_type": report.get("error_type")}), flush=True)
    return 0 if report["state"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
