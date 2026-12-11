"""Explicitly selected research-account batch functions (no public endpoint).

Import/build definitions do not create volumes, log in, or transfer model data.
See docs/research/MODAL_RUNBOOK.md before running any remote function.
"""
from __future__ import annotations

import json
from pathlib import Path

import modal
from xcortex.cloud.account import verify_workspace

from xcortex.cloud.runtime import (
    APP_NAME, DATA_VOLUME, OUTPUT_VOLUME, WEIGHTS_VOLUME, MountPaths,
    cloud_settings, inspect_uploaded_models, load_request, require_research_context,
    request_inputs, safe_name, volume_path,
)

ROOT = Path(__file__).resolve().parents[1]
CONFIG = "/opt/xcortex/configs/modal-chestagentbench.yaml"
MOUNTS = MountPaths()

if modal.is_local():
    require_research_context()
    verify_workspace(modal)

# Explicit allowlist only: no workspace-wide mount, user home, keys or data.
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install_from_requirements(str(ROOT / "infra" / "requirements-research.txt"))
    .add_local_dir(
        str(ROOT / "src" / "xcortex"), "/opt/xcortex/src/xcortex", copy=True,
        ignore=["**/__pycache__/**", "**/*.pyc", "**/.env*"],
    )
    .add_local_file(str(ROOT / "pyproject.toml"), "/opt/xcortex/pyproject.toml", copy=True)
    .add_local_file(str(ROOT / "README.md"), "/opt/xcortex/README.md", copy=True)
    .add_local_file(str(ROOT / "LICENSE"), "/opt/xcortex/LICENSE", copy=True)
    .add_local_file(str(ROOT / "configs" / "modal-chestagentbench.yaml"), CONFIG, copy=True)
    .run_commands("python -m pip install --no-deps /opt/xcortex")
    .env({
        "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1", "ANONYMIZED_TELEMETRY": "False",
        "HF_HOME": "/xcortex/weights/cache", "PYTHONUNBUFFERED": "1",
    })
    .workdir("/opt/xcortex")
)

app = modal.App(APP_NAME, image=image)
weights = modal.Volume.from_name(WEIGHTS_VOLUME, create_if_missing=False)
data = modal.Volume.from_name(DATA_VOLUME, create_if_missing=False)
output = modal.Volume.from_name(OUTPUT_VOLUME, create_if_missing=False)
volumes = {MOUNTS.weights.as_posix(): weights, MOUNTS.data.as_posix(): data,
           MOUNTS.output.as_posix(): output}


@app.function(volumes=volumes, timeout=600, max_containers=1)
def preflight(request: str) -> dict:
    """CPU-only validation of uploaded paths and weights; no model loading."""
    settings = cloud_settings(CONFIG)
    job = load_request(request)
    if job.detector_backends:
        settings.models.detector_backends = job.detector_backends
    paths = request_inputs(job)
    checks = inspect_uploaded_models(
        settings, retrieval=job.condition in {"retrieval_only", "full_context"},
        anomaly=job.condition in {"anomaly_only", "full_context"},
    )
    return {"request": job.model_dump(), "models": checks,
            "input_paths": {key: str(value) for key, value in paths.items()},
            "inference_executed": False}


@app.function(gpu="L40S", cpu=8, memory=32768, volumes=volumes,
              timeout=3600, max_containers=1, scaledown_window=30)
def build_reference_index(manifest: str, image_root: str) -> dict:
    """Index uploaded references at stable Linux paths; do not copy Windows DBs."""
    from xcortex.rag.indexer import run_indexing

    settings = cloud_settings(CONFIG)
    inspect_uploaded_models(settings, reasoner=False, anomaly=False)
    csv = volume_path(MOUNTS.data, manifest)
    root = volume_path(MOUNTS.data, image_root, directory=True)
    database = Path(settings.paths.db)
    if database.exists() and any(database.iterdir()):
        raise FileExistsError("Reference index already exists; retain it or choose a new protocol/index explicitly")
    _require_gpu()
    settings.ensure_dirs()
    try:
        count = run_indexing(settings, str(csv), root=str(root), batch=4)
        return {"indexed_images": count, "collection": settings.rag.collection,
                "index_directory": str(database)}
    finally:
        output.commit()


def _require_gpu() -> dict:
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("Research GPU job cannot fall back to CPU")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("Selected GPU must support BF16 for the initial profile")
    return {"gpu": torch.cuda.get_device_name(0), "torch": str(torch.__version__),
            "cuda": torch.version.cuda}


@app.function(gpu="L40S", cpu=8, memory=32768, volumes=volumes,
              timeout=3600, max_containers=1, scaledown_window=30)
def run_experiment(request: str) -> dict:
    """Bounded ChestAgentBench job; preserve committed output on normal errors.

    Hard container termination can preempt this finally block. The underlying
    runner's durable per-attempt records and Modal volume background commits
    remain necessary; this does not promise a completed attempt after a kill.
    """
    from xcortex.evaluation.runner import run_benchmark

    settings = cloud_settings(CONFIG)
    job = load_request(request)
    if job.detector_backends:
        settings.models.detector_backends = job.detector_backends
    paths = request_inputs(job)
    inspect_uploaded_models(
        settings, retrieval=job.condition in {"retrieval_only", "full_context"},
        anomaly=job.condition in {"anomaly_only", "full_context"},
    )
    if job.condition in {"retrieval_only", "full_context"}:
        marker = Path(settings.paths.db) / "chroma.sqlite3"
        if not marker.is_file():
            raise FileNotFoundError("Build and freeze the Linux reference index before retrieval experiments")
    hardware = _require_gpu()
    settings.ensure_dirs()
    try:
        summary = run_benchmark(
            settings, **paths, limit=job.limit, case_id=job.case_id,
            question_id=job.question_id, experiment_id=job.experiment_id,
            condition=job.condition, resume=job.resume, export_pdf=False,
            on_checkpoint=output.commit,
        )
        return {"summary": summary, "hardware": hardware}
    finally:
        output.commit()


@app.function(gpu="L40S", cpu=8, memory=32768, volumes=volumes,
              timeout=3600, max_containers=1, scaledown_window=30)
def collect_detectors(manifest: str, output_name: str, resume: bool = False,
                      detector: str = "anomalyclip") -> dict:
    """Collect candidate outputs without exposing finding labels to detectors."""
    from xcortex.evaluation.detectors import collect_detector_outputs

    settings = cloud_settings(CONFIG)
    if detector not in {"anomalyclip", "chestxray"}:
        raise ValueError("Choose an implemented candidate: anomalyclip or chestxray")
    settings.models.detector_backends = [detector]
    inspect_uploaded_models(settings, reasoner=False, retrieval=False, anomaly=True)
    dataset = volume_path(MOUNTS.data, manifest)
    destination = MOUNTS.output / "detectors" / safe_name(output_name)
    _require_gpu()
    settings.ensure_dirs()
    try:
        return collect_detector_outputs(settings, str(dataset), str(destination), resume=resume,
                                        images_root=MOUNTS.data, on_checkpoint=output.commit)
    finally:
        output.commit()


@app.local_entrypoint()
def main(action: str = "preflight", request: str = "", manifest: str = "",
         image_root: str = "", output_name: str = "", resume: bool = False,
         detector: str = "anomalyclip"):
    """Explicit action selection; default preflight does not allocate a GPU."""
    require_research_context()
    if action == "preflight" and request:
        result = preflight.remote(request)
    elif action == "index" and manifest and image_root:
        result = build_reference_index.remote(manifest, image_root)
    elif action == "benchmark" and request:
        result = run_experiment.remote(request)
    elif action == "detectors" and manifest and output_name:
        result = collect_detectors.remote(manifest, output_name, resume, detector)
    else:
        raise ValueError("Supply action preflight/benchmark + request, index + manifest/image-root, or detectors + manifest/output-name")
    print(json.dumps(result, indent=2, default=str))
