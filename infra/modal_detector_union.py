"""Run all six stored candidate generators and evaluate their normalized unions."""
from __future__ import annotations

import argparse
import gc
from importlib import import_module
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
CLIENT = r"D:\software\cond\envs\qwen\python.exe"
COHORT_PATH = Path("benchmarks/hint120-v1")
RUN_ID = "union120-v1"


def _records(case: dict, score: float, details: dict) -> dict:
    return {"case_id": case["id"], "score": float(score), "details": details}


def run_yolo(root: Path, cases: list[dict]) -> list[dict]:
    from PIL import Image
    from xcortex.tools.vindr_spatial import VinDrYOLO

    model = VinDrYOLO("/weights/vindr_yolov8s/best.pt", device="cuda:0")
    records = []
    try:
        for case in cases:
            with Image.open(root / case["id"]) as source:
                boxes = model.predict(source.convert("RGB"), score_min=0.01)
            records.append(_records(case, max((box.score for box in boxes), default=0.0), {
                "boxes": [{"label": box.label, "score": box.score,
                           "box_xyxy_norm": list(box.box_xyxy_norm)} for box in boxes],
                "collection_confidence": 0.01,
            }))
    finally:
        del model
        gc.collect()
    return records


def run_xrv(root: Path, cases: list[dict], model_id: str, resolution: int) -> list[dict]:
    import numpy as np
    from PIL import Image
    import torch
    import torchxrayvision as xrv

    model = (xrv.models.DenseNet(weights=model_id, cache_dir="/weights/torchxrayvision") if resolution == 224
             else xrv.models.ResNet(weights=model_id, cache_dir="/weights/torchxrayvision"))
    thresholds = list(model.op_threshs)
    model.op_threshs = None
    model.apply_sigmoid = True
    model.eval().cuda()
    supported = [index for index, value in enumerate(thresholds) if np.isfinite(value) and value > 0]
    if not supported:
        raise ValueError(f"{model_id} has no finite publisher operating points")
    records = []
    try:
        for case in cases:
            path = root / case["id"]
            array = np.asarray(Image.open(path).convert("L"), dtype=np.float32)
            value = xrv.datasets.normalize(array, 255)[None]
            value = xrv.datasets.XRayResizer(resolution)(xrv.datasets.XRayCenterCrop()(value))
            with torch.inference_mode():
                scores = model(torch.from_numpy(value.astype(np.float32))[None].cuda())[0].cpu().numpy()
            if not np.isfinite(scores).all():
                raise ValueError(f"{model_id} returned nonfinite scores")
            ratios = {str(model.pathologies[index]).replace("_", " "):
                      float(scores[index] / thresholds[index]) for index in supported}
            records.append(_records(case, max(ratios.values()), {
                "score_threshold_ratios": ratios,
                "raw_scores": {str(label).replace("_", " "): float(score)
                               for label, score in zip(model.pathologies, scores, strict=True)},
                "publisher_thresholds": {str(model.pathologies[index]).replace("_", " "): float(thresholds[index])
                                         for index in supported},
            }))
    finally:
        del model
        gc.collect()
        torch.cuda.empty_cache()
    return records


def run_biovil(root: Path, cases: list[dict]) -> list[dict]:
    from health_multimodal.image.model.model import ImageModel
    from health_multimodal.image.model.types import ImageEncoderType
    from health_multimodal.image.data.transforms import create_chest_xray_transform_for_inference
    from health_multimodal.image.inference_engine import ImageInferenceEngine
    from health_multimodal.text.model import CXRBertModel, CXRBertTokenizer
    from health_multimodal.text.inference_engine import TextInferenceEngine
    import torch
    from xcortex.tools.biovil import FINDINGS, PROMPTS, positive_negative_margins

    weights = Path("/weights/biovil_t")
    image_model = ImageModel(img_encoder_type=ImageEncoderType.RESNET50_MULTI_IMAGE, joint_feature_size=128,
                             pretrained_model_path=weights / "biovil_t_image_model_proj_size_128.pt")
    image_engine = ImageInferenceEngine(
        image_model, create_chest_xray_transform_for_inference(resize=512, center_crop_size=448))
    text_model = CXRBertModel.from_pretrained(str(weights), local_files_only=True).eval()
    text_engine = TextInferenceEngine(CXRBertTokenizer.from_pretrained(str(weights), local_files_only=True), text_model)
    image_engine.to(torch.device("cuda"))
    text_engine.to(torch.device("cuda"))
    text = text_engine.get_embeddings_from_prompt(list(PROMPTS), verbose=False)
    records = []
    try:
        for case in cases:
            embedding = image_engine.get_projected_global_embedding(root / case["id"])
            margins = positive_negative_margins((embedding @ text.T).detach().cpu().numpy())
            scores = {label: float(score) for label, score in zip(FINDINGS, margins, strict=True)}
            records.append(_records(case, max(scores.values()), {"finding_margins": scores}))
    finally:
        del image_engine, text_engine, image_model, text_model, text
        gc.collect()
        torch.cuda.empty_cache()
    return records


def run_anomalyclip(root: Path, cases: list[dict]) -> list[dict]:
    import numpy as np
    from PIL import Image
    from xcortex.models.anomalyclip.runtime import AnomalyCLIPRuntime

    model = AnomalyCLIPRuntime(Path("/weights/anomalyclip/ViT-L-14-336px.pt"),
                               Path("/weights/anomalyclip/epoch_15.pth"), device="cuda:0",
                               image_size=518, features=(24,), sigma=4.0)
    records = []
    try:
        for case in cases:
            with Image.open(root / case["id"]) as source:
                score, response = model.infer(source.convert("RGB"))
            records.append(_records(case, score, {
                "map_max": float(response.max()), "map_mean": float(response.mean()),
                "map_q99": float(np.quantile(response, 0.99)), "map_shape": list(response.shape),
            }))
    finally:
        del model
        gc.collect()
    return records


def run_qfae(root: Path, cases: list[dict]) -> list[dict]:
    import numpy as np
    from PIL import Image
    from xcortex.tools.qfae import QFAERuntime

    dino = Path("/weights/qfae/dinov2.safetensors")
    model = QFAERuntime(Path("/weights/qfae/chest.pth"), Path("/weights/qfae/mae.safetensors"),
                        device="cuda:0", dino_checkpoint=dino if dino.is_file() else None)
    records = []
    try:
        for case in cases:
            with Image.open(root / case["id"]) as source:
                prediction = model.infer(source.convert("RGB"))
            response = prediction.native_map
            records.append(_records(case, prediction.image_score, {
                "map_max": float(response.max()), "map_mean": float(response.mean()),
                "map_q99": float(np.quantile(response, 0.99)), "map_shape": list(response.shape),
            }))
    finally:
        del model
        gc.collect()
    return records


def collect_detector(name: str, root: Path, cases: list[dict]) -> list[dict]:
    if name == "yolo":
        return run_yolo(root, cases)
    if name == "densenet":
        return run_xrv(root, cases, "densenet121-res224-all", 224)
    if name == "resnet":
        return run_xrv(root, cases, "resnet50-res512-all", 512)
    if name == "biovil":
        return run_biovil(root, cases)
    if name == "anomalyclip":
        return run_anomalyclip(root, cases)
    if name == "qfae":
        return run_qfae(root, cases)
    raise ValueError(f"Unknown detector {name}")


def union_worker(plan: dict) -> dict:
    from infra.detector_union_eval import DETECTORS, evaluate_union
    from infra.modal_chestxdet_spatial import json_digest, release_cuda, write_json
    from infra.modal_hint_pilot import checked_manifest
    from infra.modal_detector_union import COHORT_PATH, RUN_ID, collect_detector
    from xcortex.cloud.account import RESEARCH_ENVIRONMENT

    started = time.perf_counter()
    modal = import_module("modal")
    volume = modal.Volume.from_name("xcortex-research-output", environment_name=RESEARCH_ENVIRONMENT, version=2)
    out = Path("/output/detector-union") / RUN_ID
    raw_dir = out / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    manifest = checked_manifest(Path("/data") / COHORT_PATH)
    cases = manifest["cases"]
    root = Path("/data") / COHORT_PATH / "images"
    cohort_sha = json_digest([{"id": row["id"], "sha256": row["sha256"]} for row in cases])
    all_records, timings = [], {}
    for name in DETECTORS:
        target = raw_dir / f"{name}.json"
        if target.exists():
            saved = json.loads(target.read_bytes())
            if saved["cohort_sha256"] != cohort_sha or saved["detector"] != name:
                raise ValueError(f"Raw checkpoint mismatch for {name}")
            records = saved["records"]
            timings[name] = 0.0
        else:
            detector_started = time.perf_counter()
            records = collect_detector(name, root, cases)
            if {row["case_id"] for row in records} != {row["id"] for row in cases} or len(records) != len(cases):
                raise ValueError(f"Incomplete output from {name}")
            timings[name] = time.perf_counter() - detector_started
            write_json(target, {"detector": name, "cohort_sha256": cohort_sha, "records": records})
            volume.commit()
        print(f"{name}: {len(records)} images, {timings[name]:.1f} s", flush=True)
        all_records.extend({"detector": name, **row} for row in records)
        release_cuda()
    truth = {row["id"]: row["label"] for row in cases}
    metrics = evaluate_union(all_records, truth)
    result = {"state": "complete", "run_id": RUN_ID, "cohort_sha256": cohort_sha,
              "detectors": list(DETECTORS), "raw_predictions": all_records, "metrics": metrics,
              "detector_seconds": timings, "worker_seconds": time.perf_counter() - started,
              "medgemma_executed": False, "medsiglip_executed": False}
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
    for name in ("modal_detector_union.py", "detector_union_eval.py", "modal_hint_pilot.py", "modal_chestxdet_spatial.py"):
        image = image.add_local_file(str(ROOT / "infra" / name), f"/opt/union/infra/{name}")
    mounts = {}
    for name in ("weights", "data", "output"):
        volume = modal.Volume.from_name(f"xcortex-research-{name}", environment_name=RESEARCH_ENVIRONMENT, version=2)
        mounts[f"/{name}"] = volume if name == "output" else volume.with_mount_options(read_only=True)
    app = modal.App("xcortex-detector-union", include_source=False)
    fn = app.function(image=image, volumes=mounts, gpu="A100", cpu=4, memory=16384, timeout=1800,
                      min_containers=0, max_containers=1, scaledown_window=2, retries=0,
                      single_use_containers=True, serialized=True, include_source=False)(union_worker)
    with modal.enable_output(), app.run(environment_name=RESEARCH_ENVIRONMENT, detach=False):
        return fn.remote(plan)


def run_child() -> int:
    from infra.modal_chestxdet_spatial import write_json
    from xcortex.cloud.account import require_account_environment, verify_workspace

    require_account_environment()
    modal = import_module("modal")
    print(json.dumps(verify_workspace(modal)), flush=True)
    report = invoke({"id": RUN_ID})
    target = ROOT / "temp" / "detector-union"
    target.mkdir(parents=True, exist_ok=True)
    write_json(target / "detectors.json", report)
    best = report["metrics"]["best_full_coverage"] or report["metrics"]["best_recall"]
    print(json.dumps({"state": report["state"], "worker_seconds": report["worker_seconds"],
                      "always_on": report["metrics"]["always_on_detectors"], "best": best}))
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
