"""Bounded TRAIN-only ChestX-Det detector screening; MedSigLIP is retrieval-only."""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
from pathlib import Path
import random
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "temp" / "chestxdet-screen"
CLIENT_PYTHON = r"D:\software\cond\envs\qwen\python.exe"
DATASET = "/benchmarks/chestxdet/d82eb07e66aae1423ba2502522bafaf10cdceb0d"
LABELS = ("Atelectasis", "Calcification", "Cardiomegaly", "Consolidation", "Diffuse Nodule", "Effusion",
          "Emphysema", "Fibrosis", "Fracture", "Mass", "Nodule", "Pleural Thickening", "Pneumothorax")
BIOVIL_REV = "301f526e823b805d3fe712d0cf06a66f042789c5"
DENSENET = "nih-pc-chex-mimic_ch-google-openi-kaggle-densenet121-d121-tw-lr001-rot45-tr15-sc15-seed0-best.pt"
RESNET = "pc-nih-rsna-siim-vin-resnet50-test512-e400-state.pt"
EXPERIMENT = "chestxdet-dev20-screen-v1"


def select_development(rows: list[dict], count: int = 20, seed: int = 20261117) -> list[dict]:
    """Greedy category coverage on TRAIN only, with a seeded outcome-independent tie order."""
    if not 1 <= count <= 20:
        raise ValueError("Development screen is limited to 20 images")
    pool = []
    seen = set()
    for row in rows:
        name = row["file_name"]
        labels = sorted(set(row["syms"]))
        if not re.fullmatch(r"[0-9]+\.png", name) or name in seen or not set(labels).issubset(LABELS):
            raise ValueError("Invalid or duplicate training annotation")
        seen.add(name)
        pool.append({"image_id": name, "gold_labels": labels})
    random.Random(seed).shuffle(pool)
    uncovered, chosen = set(LABELS), []
    while uncovered and len(chosen) < count:
        best = max(pool, key=lambda row: len(set(row["gold_labels"]) & uncovered), default=None)
        if best is None or not set(best["gold_labels"]) & uncovered:
            raise ValueError("Training pool cannot cover the declared 13-label development ontology")
        chosen.append(best)
        uncovered.difference_update(best["gold_labels"])
        pool.remove(best)
    if uncovered:
        raise ValueError("Requested development count cannot cover all categories")
    chosen.extend(pool[:count - len(chosen)])
    if len(chosen) != count:
        raise ValueError("Insufficient development images")
    return chosen


def coverage_report(samples: list[dict], predictions: dict[str, dict[str, list[str]]]) -> dict:
    """Known-positive identity recall; unmatched labels are not asserted clinical false positives."""
    ids = {row["image_id"] for row in samples}
    if not samples or len(ids) != len(samples) or not predictions:
        raise ValueError("Nonempty unique development images and detector predictions are required")
    if any(not set(row["gold_labels"]).issubset(LABELS) for row in samples):
        raise ValueError("Gold label outside frozen finding ontology")
    if any(set(rows) != ids for rows in predictions.values()):
        raise ValueError("Each detector must supply every development image")
    denominator = sum(len(row["gold_labels"]) for row in samples)
    results = {}
    groups = {name: [name] for name in predictions}
    groups["union"] = list(predictions)
    for name, members in groups.items():
        covered = proposals = unmatched = all_label_images = 0
        misses = []
        per_label = {label: {"positive": 0, "covered": 0} for label in LABELS}
        for sample in samples:
            gold = set(sample["gold_labels"])
            proposed = set().union(*(set(predictions[member][sample["image_id"]]) for member in members))
            if not proposed.issubset(LABELS):
                raise ValueError("Prediction outside frozen finding ontology")
            covered += len(gold & proposed)
            proposals += len(proposed)
            unmatched += len(proposed - gold)
            all_label_images += proposed == set(LABELS)
            for label in gold:
                per_label[label]["positive"] += 1
                per_label[label]["covered"] += label in proposed
            if gold - proposed:
                misses.append({"image_id": sample["image_id"], "missed_labels": sorted(gold - proposed)})
        results[name] = {"known_positive_covered": covered, "known_positive_total": denominator,
                         "recall": covered / denominator if denominator else None,
                         "target_met_on_development": bool(denominator and covered == denominator and all_label_images < len(samples)),
                         "degenerate_all_labels_on_every_image": all_label_images == len(samples),
                         "mean_candidates_per_image": proposals / len(samples),
                         "unmatched_annotation_candidates": unmatched,
                         "all_label_images": all_label_images, "misses": misses, "per_label": per_label}
    return {"split": "development_train", "images": len(samples), "groups": results,
            "false_positive_semantics": "unmatched annotations only; annotation exhaustiveness not established",
            "heldout_result": False}


def acquisition_plan() -> dict:
    files = [
        {"name": f"torchxrayvision/{RESNET}", "bytes": 94471272,
         "url": f"https://github.com/mlmed/torchxrayvision/releases/download/v1/{RESNET}"},
    ]
    hf_files = [
        ("biovil_t_image_model_proj_size_128.pt", 109745561, "b2399d73dc2a68b9f3a1950e864ae0ecd24093fb07aa459d7e65807ebdc0fb77"),
        ("pytorch_model.bin", 440966107, "6d86a8d760eaa09c9a55d57cc6f6bb01b0cbccb8b827fc775a79f37a8fbda76c"),
        ("config.json", 770, None), ("special_tokens_map.json", 112, None),
        ("tokenizer_config.json", 741, None), ("vocab.txt", 235402, None),
    ]
    for name, size, digest in hf_files:
        files.append({"name": "biovil_t/" + name, "bytes": size, "sha256": digest,
                      "url": f"https://huggingface.co/microsoft/BiomedVLP-BioViL-T/resolve/{BIOVIL_REV}/{name}"})
    return {"experiment": EXPERIMENT, "dataset": DATASET, "biovil_revision": BIOVIL_REV, "assets": files,
            "labels": list(LABELS), "development_count": 20, "seed": 20261117,
            "xrv_threshold_multipliers": [1.0, 0.5, 0.25], "biovil_margin_thresholds": [0.0, -0.025, -0.05],
            "positive_prompt": "There is {finding}.", "negative_prompt": "There is no {finding}.",
            "medsiglip_role": "retrieval_only", "reasoner_inference": False,
            "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}


def prepare_worker(plan):
    """Runs on CPU only; public checkpoint download plus development manifest."""
    import hashlib
    import json
    import os
    import time
    import urllib.request
    from pathlib import Path
    import modal
    from infra.modal_chestxdet_screen import select_development, DENSENET
    started = time.monotonic()
    root, out = Path("/weights"), Path("/output") / "detector-screen" / plan["experiment"]
    out.mkdir(parents=True, exist_ok=True)
    def digest(path):
        value = hashlib.sha256()
        with path.open("rb") as stream:
            while chunk := stream.read(4 * 1024 * 1024):
                value.update(chunk)
        return value.hexdigest()
    records = []
    for item in plan["assets"]:
        if time.monotonic() - started > 800:
            raise TimeoutError("Checkpoint preparation time limit")
        target = root / item["name"]
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            stage = target.with_suffix(target.suffix + ".partial")
            size = 0
            with urllib.request.urlopen(item["url"], timeout=45) as response, stage.open("wb") as output:
                while chunk := response.read(4 * 1024 * 1024):
                    size += len(chunk)
                    if size > item["bytes"] or time.monotonic() - started > 800:
                        raise ValueError("Checkpoint download exceeded size/time limit")
                    output.write(chunk)
            if size != item["bytes"]:
                raise ValueError("Checkpoint size mismatch")
            if item.get("sha256") and digest(stage) != item["sha256"]:
                raise ValueError("Checkpoint publisher SHA256 mismatch")
            os.replace(stage, target)
        actual = digest(target)
        if target.stat().st_size != item["bytes"] or (item.get("sha256") and actual != item["sha256"]):
            raise ValueError("Existing checkpoint integrity mismatch")
        records.append({"path": str(target.relative_to(root)), "bytes": target.stat().st_size, "sha256": actual,
                        "source_url": item["url"], "publisher_sha256": item.get("sha256")})
    dense = root / "torchxrayvision" / DENSENET
    if not dense.is_file():
        raise FileNotFoundError("Previously uploaded DenseNet is missing")
    records.append({"path": str(dense.relative_to(root)), "bytes": dense.stat().st_size, "sha256": digest(dense)})
    rows = json.loads((Path("/data") / plan["dataset"].lstrip("/") / "metadata/ChestX_Det_train.json").read_text())
    cohort = select_development(rows, plan["development_count"], plan["seed"])
    report = {"state": "prepared", "plan": plan, "development": cohort, "checkpoints": records,
              "medsiglip_role": "retrieval_only", "gpu_functions_started": 0}
    (out / "preparation.json").write_text(json.dumps(report, indent=2) + "\n")
    modal.Volume.from_name("xcortex-research-weights", environment_name="xcortex-research", version=2).commit()
    modal.Volume.from_name("xcortex-research-output", environment_name="xcortex-research", version=2).commit()
    return report


def screen_worker(plan):
    """One bounded GPU call; model inputs never receive development gold labels."""
    import gc
    import hashlib
    import itertools
    import json
    import time
    from pathlib import Path
    import modal
    import numpy as np
    import torch
    import torchxrayvision as xrv
    from PIL import Image
    from infra.modal_chestxdet_screen import LABELS, DENSENET, RESNET, coverage_report
    started = time.monotonic()
    if not torch.cuda.is_available():
        raise RuntimeError("Detector screen requires CUDA; no CPU fallback")
    torch.set_num_threads(4)
    torch.manual_seed(plan["seed"])
    out = Path("/output") / "detector-screen" / plan["experiment"]
    prep = json.loads((out / "preparation.json").read_text())
    if prep["plan"] != plan:
        raise ValueError("Prepared checkpoint/cohort plan changed")
    final_path = out / "screen.json"
    if final_path.exists():
        raise FileExistsError("A screen result already exists; preserve it")
    images_root = Path("/data") / plan["dataset"].lstrip("/") / "train"
    samples = prep["development"]
    raw, outputs, operating_points = [], {}, {}
    def check_time():
        if time.monotonic() - started > 830:
            raise TimeoutError("Detector screening time limit")
    for model_id, resolution, filename in [("densenet121-res224-all", 224, DENSENET),
                                            ("resnet50-res512-all", 512, RESNET)]:
        check_time()
        model = (xrv.models.DenseNet(weights=model_id, cache_dir="/weights/torchxrayvision") if resolution == 224
                 else xrv.models.ResNet(weights=model_id, cache_dir="/weights/torchxrayvision"))
        thresholds = list(model.op_threshs)
        model.op_threshs = None
        model.apply_sigmoid = True
        model.eval().cuda()
        columns = [(i, str(label).replace("_", " ")) for i, label in enumerate(model.pathologies)
                   if str(label).replace("_", " ") in LABELS and np.isfinite(thresholds[i])]
        for multiplier in plan["xrv_threshold_multipliers"]:
            key = f"{model_id}:official_x{multiplier:g}"
            outputs[key], operating_points[key] = {}, {label: float(thresholds[i]) * multiplier for i, label in columns}
        for sample in samples:
            check_time()
            path = images_root / sample["image_id"]
            array = np.asarray(Image.open(path).convert("L"), dtype=np.float32)
            value = xrv.datasets.normalize(array, 255)[None]
            value = xrv.datasets.XRayResizer(resolution)(xrv.datasets.XRayCenterCrop()(value))
            with torch.inference_mode():
                scores = model(torch.from_numpy(value.astype(np.float32))[None].cuda())[0].cpu().numpy()
            if not np.isfinite(scores).all():
                raise ValueError("Detector returned nonfinite scores")
            mapped = {label: float(scores[i]) for i, label in columns}
            raw.append({"image_id": sample["image_id"], "model_id": model_id,
                        "input_sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "scores": mapped,
                        "score_type": "raw_sigmoid_score", "supported_labels": list(mapped)})
            for multiplier in plan["xrv_threshold_multipliers"]:
                key = f"{model_id}:official_x{multiplier:g}"
                outputs[key][sample["image_id"]] = [label for label, score in mapped.items()
                                                       if score >= operating_points[key][label]]
        del model
        gc.collect()
        torch.cuda.empty_cache()

    # Native package classes avoid unreviewed remote code and automatic downloads.
    from health_multimodal.image.model.model import ImageModel
    from health_multimodal.image.model.types import ImageEncoderType
    from health_multimodal.image.data.transforms import create_chest_xray_transform_for_inference
    from health_multimodal.image.inference_engine import ImageInferenceEngine
    from health_multimodal.text.model import CXRBertModel, CXRBertTokenizer
    from health_multimodal.text.inference_engine import TextInferenceEngine
    biovil = Path("/weights/biovil_t")
    image_model = ImageModel(img_encoder_type=ImageEncoderType.RESNET50_MULTI_IMAGE, joint_feature_size=128,
                             pretrained_model_path=biovil / "biovil_t_image_model_proj_size_128.pt")
    image_engine = ImageInferenceEngine(image_model, create_chest_xray_transform_for_inference(resize=512, center_crop_size=448))
    text_model = CXRBertModel.from_pretrained(str(biovil), local_files_only=True).eval()
    text_engine = TextInferenceEngine(CXRBertTokenizer.from_pretrained(str(biovil), local_files_only=True), text_model)
    image_engine.to(torch.device("cuda")); text_engine.to(torch.device("cuda"))
    prompts = [plan[k].format(finding=label.lower()) for k in ("positive_prompt", "negative_prompt") for label in LABELS]
    text = text_engine.get_embeddings_from_prompt(prompts, verbose=False)
    for threshold in plan["biovil_margin_thresholds"]:
        key = f"biovil_t:margin_{threshold:g}"
        outputs[key], operating_points[key] = {}, {"margin_threshold": threshold}
    for sample in samples:
        check_time()
        path = images_root / sample["image_id"]
        embedding = image_engine.get_projected_global_embedding(path)
        similarities = (embedding @ text.T).detach().cpu().numpy()
        margins = similarities[:len(LABELS)] - similarities[len(LABELS):]
        if not np.isfinite(margins).all():
            raise ValueError("BioViL returned nonfinite margins")
        scores = {label: float(score) for label, score in zip(LABELS, margins)}
        raw.append({"image_id": sample["image_id"], "model_id": "biovil_t",
                    "input_sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "scores": scores,
                    "score_type": "positive_minus_negative_cosine", "supported_labels": list(LABELS)})
        for threshold in plan["biovil_margin_thresholds"]:
            outputs[f"biovil_t:margin_{threshold:g}"][sample["image_id"]] = [label for label, score in scores.items() if score >= threshold]
    # Every predeclared operating point is reported; no held-out selection occurs.
    comparisons = {}
    families = [[key for key in outputs if key.startswith(prefix)] for prefix in
                ("densenet121", "resnet50", "biovil_t")]
    for family_count in range(1, len(families) + 1):
        for subset in itertools.combinations(families, family_count):
            for group in itertools.product(*subset):
                result = coverage_report(samples, {key: outputs[key] for key in group})["groups"]["union"]
                comparisons[" | ".join(group)] = {"model_count": family_count, **result}
    eligible = {key: value for key, value in comparisons.items() if not value["degenerate_all_labels_on_every_image"]}
    # Development-only selection: first coverage, then candidate burden, then pool size.
    best = min(eligible, key=lambda key: (-eligible[key]["known_positive_covered"],
                                         eligible[key]["mean_candidates_per_image"], eligible[key]["model_count"], key))
    individual = coverage_report(samples, outputs)["groups"]
    individual.pop("union")
    report = {"state": "complete", "plan": plan, "development": samples, "checkpoints": prep["checkpoints"],
              "raw_predictions": raw, "operating_points": operating_points,
              "individual": individual, "ensemble_comparisons": comparisons,
              "development_selection": {"operating_points": best, **comparisons[best],
                                        "criterion": "coverage_then_candidate_burden_then_pool_size", "heldout_result": False},
              "hardware": {"gpu": torch.cuda.get_device_name(0), "torch": str(torch.__version__),
                           "cuda": torch.version.cuda, "peak_allocated_bytes": torch.cuda.max_memory_allocated()},
              "elapsed_seconds": time.monotonic() - started, "medsiglip_role": "retrieval_only",
              "reasoner_generations": 0, "heldout_result": False,
              "limitations": ["Development screening only", "Unknown annotation exhaustiveness; unmatched is not clinical FP",
                              "NIH-derived data may overlap classifier training", "All-label proposal degeneracy is exposed"]}
    final_path.write_text(json.dumps(report, indent=2) + "\n")
    modal.Volume.from_name("xcortex-research-output", environment_name="xcortex-research", version=2).commit()
    return report


def invoke(sdk, action, plan):
    """Define only the requested CPU/GPU function, avoiding unnecessary image builds."""
    script = ROOT / "infra" / "modal_chestxdet_screen.py"
    image = sdk.Image.debian_slim(python_version="3.10")
    if action == "screen":
        image = (image.pip_install("torch==2.6.0", "torchvision==0.21.0", index_url="https://download.pytorch.org/whl/cu124")
                 .pip_install("numpy==1.26.4", "Pillow==11.3.0", "scipy==1.13.1", "scikit-image==0.24.0",
                              "pandas==2.2.3", "transformers==4.46.3", "huggingface-hub==0.26.2",
                              "torchxrayvision==1.3.5", "hi-ml-multimodal==0.2.2", "timm==0.9.16",
                              "pydicom==2.4.4", "SimpleITK==2.4.1", "matplotlib==3.9.4")
                 .env({"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1"}))
    image = image.add_local_file(str(script), "/opt/screen/infra/modal_chestxdet_screen.py", copy=True).env({"PYTHONPATH": "/opt/screen"})
    names = {"weights": "xcortex-research-weights", "data": "xcortex-research-data", "output": "xcortex-research-output"}
    volumes = {"/" + key: sdk.Volume.from_name(value, environment_name="xcortex-research", create_if_missing=False, version=2)
               for key, value in names.items()}
    for key in ("/data", "/weights"):
        if action == "screen" or key == "/data":
            volumes[key] = volumes[key].with_mount_options(read_only=True)
    app = sdk.App("xcortex-chestxdet-detector-screen", include_source=False)
    fn = app.function(image=image, volumes=volumes, gpu="L40S" if action == "screen" else None,
                      cpu=4 if action == "screen" else 1, memory=16384 if action == "screen" else 1024,
                      timeout=900, min_containers=0, max_containers=1, scaledown_window=2,
                      retries=0, single_use_containers=True, serialized=True, include_source=False)(
                          screen_worker if action == "screen" else prepare_worker)
    with app.run(environment_name="xcortex-research", detach=False):
        return fn.remote(plan)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["plan", "prepare", "screen"])
    parser.add_argument("--child", action="store_true")
    args = parser.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)
    plan = acquisition_plan()
    if args.action == "plan":
        (WORK / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
        print(json.dumps({"state": "plan_ready", "images": 20, "labels": 13, "medsiglip_role": "retrieval_only"}))
        return 0
    sys.path.insert(0, str(ROOT / "src"))
    from xcortex.cloud.account import child_environment, require_account_environment, verify_workspace
    if not args.child:
        return subprocess.run([CLIENT_PYTHON, str(Path(__file__).resolve()), args.action, "--child"], cwd=ROOT,
                              env=child_environment(root=ROOT, research_environment=True), timeout=1800).returncode
    try:
        require_account_environment()
        sdk = importlib.import_module("modal")
        print(json.dumps({"stage": "identity_verified", **verify_workspace(sdk)}), flush=True)
        result = invoke(sdk, args.action, plan)
        (WORK / f"{args.action}.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps({"stage": "complete", "action": args.action,
                          "medsiglip_role": "retrieval_only", "reasoner_generations": 0}), flush=True)
        return 0
    except Exception as exc:
        (WORK / "error.json").write_text(json.dumps({"action": args.action, "error_type": type(exc).__name__}) + "\n")
        print(json.dumps({"stage": "stopped", "error_type": type(exc).__name__}), flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
