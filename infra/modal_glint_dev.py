"""Download reviewed GLINT assets on Modal and screen them on development images."""
from __future__ import annotations

import argparse
from importlib import import_module
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
CLIENT = r"D:\software\cond\envs\qwen\python.exe"
RUN_ID = "glint-dev120-v1"


def acquire() -> dict:
    from huggingface_hub import snapshot_download
    from infra.glint_dev_eval import REPO, REVISION, REQUIRED_FILES, verify_assets
    from infra.modal_chestxdet_spatial import write_json
    from infra.glint_dev_eval import sha256_file
    from xcortex.cloud.account import RESEARCH_ENVIRONMENT

    modal = import_module("modal")
    root = Path("/weights/glint_cxr")
    if (root / "manifest.json").exists():
        return verify_assets(root)
    root.mkdir(parents=True, exist_ok=True)
    snapshot_download(repo_id=REPO, revision=REVISION, local_dir=str(root),
                      allow_patterns=list(REQUIRED_FILES), max_workers=4)
    files = []
    for name in REQUIRED_FILES:
        path = root / name
        if not path.is_file():
            raise FileNotFoundError(f"GLINT download omitted {name}")
        files.append({"path": name, "bytes": path.stat().st_size, "sha256": sha256_file(path)})
    manifest = {"repo": REPO, "revision": REVISION, "files": files,
                "code_review": "Pinned inference modules reviewed before execution; no subprocess or network calls in model forward paths.",
                "weight_license": "DINOv3 License", "code_license": "CC BY-NC 4.0"}
    write_json(root / "manifest.json", manifest)
    verified = verify_assets(root)
    volume = modal.Volume.from_name("xcortex-research-weights", environment_name=RESEARCH_ENVIRONMENT, version=2)
    volume.commit()
    print(f"Committed reviewed GLINT assets: {len(files)} files.", flush=True)
    return verified


def acquire_worker() -> dict:
    from infra.modal_glint_dev import acquire
    return acquire()


def collect_glint(root: Path, cases: list[dict], out: Path) -> tuple[list[dict], str]:
    import numpy as np
    import torch
    import transformers
    from transformers import AutoImageProcessor, AutoModel, AutoTokenizer
    from infra.glint_dev_eval import PROMPTS, sha256_file

    if transformers.__version__ != "4.56.1":
        raise RuntimeError(f"GLINT requires transformers==4.56.1, found {transformers.__version__}")
    if not torch.cuda.is_available():
        raise RuntimeError("GLINT screening requires CUDA")
    import importlib.util
    spec = importlib.util.spec_from_file_location("glint_publisher_utils", Path("/weights/glint_cxr/utils.py"))
    utils = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(utils)

    device = torch.device("cuda:0")
    tokenizer = AutoTokenizer.from_pretrained("/weights/glint_cxr", local_files_only=True)
    processor = AutoImageProcessor.from_pretrained("/weights/glint_cxr", local_files_only=True)
    model = AutoModel.from_pretrained("/weights/glint_cxr", trust_remote_code=True,
                                      local_files_only=True, dtype=torch.float32).to(device).eval()
    encoded = tokenizer([text for _, text in PROMPTS], padding=True, truncation=True,
                        return_tensors="pt").to(device)
    records, all_maps = [], []
    maps_path = out / "glint_maps.npz"
    try:
        for index, case in enumerate(cases, start=1):
            image = utils.load_image(str(root / case["id"]))
            pixels = processor(image, return_tensors="pt")["pixel_values"].to(device=device, dtype=torch.float32)
            with torch.inference_mode():
                outputs = model.compute_logits(pixels, [encoded])
                probabilities = outputs["logits"].sigmoid().detach().cpu().numpy().reshape(-1)
                similarity = outputs["similarity_scores"].detach().cpu().numpy()
            if probabilities.shape != (len(PROMPTS),) or not np.isfinite(probabilities).all():
                raise RuntimeError(f"GLINT returned invalid probabilities for {case['id']}")
            if similarity.shape != (1, len(PROMPTS), 4096) or not np.isfinite(similarity).all():
                raise RuntimeError(f"GLINT returned invalid dense maps for {case['id']}")
            similarity = similarity.reshape(len(PROMPTS), 64, 64)
            if probabilities.min() < 0 or probabilities.max() > 1 or similarity.min() < 0 or similarity.max() > 1:
                raise RuntimeError("GLINT outputs left their documented [0, 1] range")
            top = int(probabilities.argmax())
            top_map = similarity[top]
            records.append({
                "case_id": case["id"], "score": float(probabilities[top]),
                "details": {
                    "prompt_probabilities": {label: float(value) for (label, _), value in zip(PROMPTS, probabilities)},
                    "top_prompt": PROMPTS[top][0], "map_shape": [64, 64],
                    "map_max": float(top_map.max()), "map_mean": float(top_map.mean()),
                    "map_q99": float(np.quantile(top_map, 0.99)),
                },
            })
            all_maps.append(similarity.astype(np.float16))
            if index % 10 == 0 or index == len(cases):
                print(f"GLINT processed {index}/{len(cases)} images", flush=True)
        np.savez_compressed(maps_path, maps=np.stack(all_maps).astype(np.float16))
    finally:
        del model
        import gc
        gc.collect()
        torch.cuda.empty_cache()
    return records, sha256_file(maps_path)


def glint_worker(plan: dict) -> dict:
    import os
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import time
    from infra.detector_union_frozen import validate_spec
    from infra.glint_dev_eval import PROMPTS, REPO, REVISION, evaluate_glint_addition, sha256_file, verify_assets
    from infra.modal_chestxdet_spatial import json_digest, write_json
    from infra.modal_hint_pilot import checked_manifest
    from infra.modal_glint_dev import RUN_ID, collect_glint
    from xcortex.cloud.account import RESEARCH_ENVIRONMENT

    started = time.perf_counter()
    spec = plan["spec"]
    validate_spec(spec)
    if json_digest(spec) != plan["spec_sha256"]:
        raise ValueError("Frozen base specification changed before GLINT development screening")
    modal = import_module("modal")
    output_volume = modal.Volume.from_name("xcortex-research-output", environment_name=RESEARCH_ENVIRONMENT, version=2)
    manifest = checked_manifest(Path("/data/benchmarks/hint120-v1"))
    cases = manifest["cases"]
    cohort_sha = json_digest([{"id": row["id"], "sha256": row["sha256"]} for row in cases])
    out = Path("/output/glint") / RUN_ID
    out.mkdir(parents=True, exist_ok=True)
    raw_path = out / "glint.json"
    if raw_path.exists():
        saved = json.loads(raw_path.read_bytes())
        if (saved["cohort_sha256"] != cohort_sha or saved["revision"] != REVISION
                or saved["prompts"] != [list(row) for row in PROMPTS]):
            raise ValueError("Saved GLINT development predictions do not match the frozen input")
        if sha256_file(out / "glint_maps.npz") != saved["maps_sha256"]:
            raise ValueError("Saved GLINT dense maps failed verification")
        records = saved["records"]
        maps_sha = saved["maps_sha256"]
    else:
        verify_assets(Path("/weights/glint_cxr"))
        records, maps_sha = collect_glint(Path("/data/benchmarks/hint120-v1/images"), cases, out)
        write_json(raw_path, {"detector": "glint", "cohort_sha256": cohort_sha, "revision": REVISION,
                              "prompts": [list(row) for row in PROMPTS], "records": records, "maps_sha256": maps_sha})
        output_volume.commit()

    base_records = []
    for name in spec["detectors"]:
        saved = json.loads((Path("/output/detector-union/union120-v1/raw") / f"{name}.json").read_bytes())
        if saved["cohort_sha256"] != cohort_sha or saved["detector"] != name:
            raise ValueError(f"Base detector archive changed for {name}")
        base_records.extend({"detector": name, **row} for row in saved["records"])
    truth = {row["id"]: row["label"] for row in cases}
    metrics = evaluate_glint_addition(base_records, records, truth, spec)
    result = {
        "state": "complete", "run_id": RUN_ID, "development": True, "heldout": False,
        "cohort_sha256": cohort_sha, "base_spec_sha256": plan["spec_sha256"],
        "asset": {"repo": REPO, "revision": REVISION}, "prompts": [list(row) for row in PROMPTS],
        "maps_sha256": maps_sha, "raw_predictions": records, "metrics": metrics,
        "worker_seconds": time.perf_counter() - started,
        "medgemma_executed": False, "medsiglip_executed": False,
    }
    write_json(out / "result.json", result)
    output_volume.commit()
    return result


def invoke(plan: dict) -> dict:
    from xcortex.cloud.account import RESEARCH_ENVIRONMENT

    modal = import_module("modal")
    image = (modal.Image.debian_slim(python_version="3.10")
             .pip_install("torch==2.6.0", "torchvision==0.21.0", index_url="https://download.pytorch.org/whl/cu124")
             .pip_install("numpy==1.26.4", "Pillow==12.3.0", "transformers==4.56.1",
                          "huggingface-hub==0.34.4", "safetensors==0.8.0", "entmax==1.3")
             .env({"PYTHONPATH": "/opt/glint", "HF_HUB_DISABLE_TELEMETRY": "1",
                   "HF_MODULES_CACHE": "/tmp/glint-modules", "TOKENIZERS_PARALLELISM": "false"}))
    image = image.add_local_dir(str(ROOT / "src" / "xcortex"), "/opt/glint/xcortex",
                                ignore=["**/__pycache__/**", "**/*.pyc"])
    for name in ("modal_glint_dev.py", "glint_dev_eval.py", "detector_union_frozen.py",
                 "modal_hint_pilot.py", "modal_chestxdet_spatial.py"):
        image = image.add_local_file(str(ROOT / "infra" / name), f"/opt/glint/infra/{name}")

    weights = modal.Volume.from_name("xcortex-research-weights", environment_name=RESEARCH_ENVIRONMENT, version=2)
    data = modal.Volume.from_name("xcortex-research-data", environment_name=RESEARCH_ENVIRONMENT, version=2)
    output = modal.Volume.from_name("xcortex-research-output", environment_name=RESEARCH_ENVIRONMENT, version=2)
    app = modal.App("xcortex-glint-development", include_source=False)
    acquire_fn = app.function(image=image, volumes={"/weights": weights}, cpu=2, memory=4096, timeout=1800,
                              min_containers=0, max_containers=1, scaledown_window=2, retries=0,
                              single_use_containers=True, serialized=True, include_source=False)(acquire_worker)
    # Acquisition needs Hub access; the worker sets offline mode before model imports.
    inference_image = image
    worker_fn = app.function(
        image=inference_image,
        volumes={"/weights": weights.with_mount_options(read_only=True),
                 "/data": data.with_mount_options(read_only=True), "/output": output},
        gpu="A100", cpu=4, memory=32768, timeout=3600, min_containers=0, max_containers=1,
        scaledown_window=2, retries=0, single_use_containers=True, serialized=True,
        include_source=False)(glint_worker)
    with modal.enable_output(), app.run(environment_name=RESEARCH_ENVIRONMENT, detach=False):
        assets = acquire_fn.remote()
        report = worker_fn.remote(plan)
    return {"assets": assets, "report": report}


def run_child() -> int:
    from infra.detector_union_frozen import load_spec
    from infra.modal_chestxdet_spatial import json_digest, write_json
    from xcortex.cloud.account import require_account_environment, verify_workspace

    require_account_environment()
    modal = import_module("modal")
    print(json.dumps(verify_workspace(modal)), flush=True)
    spec = load_spec()
    result = invoke({"spec": spec, "spec_sha256": json_digest(spec)})
    target = ROOT / "temp" / "glint-dev"
    target.mkdir(parents=True, exist_ok=True)
    write_json(target / "assets.json", result["assets"])
    write_json(target / "glint.json", result["report"])
    metrics = result["report"]["metrics"]
    print(json.dumps({"state": result["report"]["state"], "glint_auc": metrics["glint_auc"],
                      "best": metrics["best"], "best_full_coverage": metrics["best_full_coverage"]}))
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
