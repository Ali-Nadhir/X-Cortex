"""Portable Modal request/storage contracts; no Modal client or network calls.

The cloud entrypoint mounts uploaded artifacts at stable Linux paths. Request
paths are relative to the data volume and can never select arbitrary host files.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path, PurePosixPath
import re
from typing import Literal, Mapping

from pydantic import BaseModel, ConfigDict, Field, field_validator

from ..config import Settings
from ..model_files import inspect_checkpoint, inspect_model
from .account import RESEARCH_PROFILE, RESEARCH_ENVIRONMENT, require_account_environment

WEIGHTS_VOLUME = "xcortex-research-weights"
DATA_VOLUME = "xcortex-research-data"
OUTPUT_VOLUME = "xcortex-research-output"
APP_NAME = "xcortex-research"
MODEL_REVISIONS = {
    "medgemma": ("google/medgemma-1.5-4b-it", "91850547d9f0b2fdd21aa7c5f4f3d1a8a52c243b"),
    "siglip": ("google/medsiglip-448", "9cea28a1a1195f665105faa6e8544c112fd960a4"),
}
BIOVIL_FILES = (
    "biovil_t_image_model_proj_size_128.pt", "pytorch_model.bin", "config.json",
    "tokenizer_config.json", "vocab.txt", "special_tokens_map.json",
)


@dataclass(frozen=True)
class MountPaths:
    weights: Path = Path("/xcortex/weights")
    data: Path = Path("/xcortex/data")
    output: Path = Path("/xcortex/output")


def require_research_context(environ: Mapping[str, str] | None = None, *, expected_config: Path | None = None) -> None:
    """Require deliberate profile/environment selection before client use.

    Profile names are not proof of account ownership. The operator must verify
    the research workspace after login; this guard prevents silent defaults and
    token environment variables overriding the explicitly selected profile.
    """
    values = os.environ if environ is None else environ
    require_account_environment(values, expected_config=expected_config)
    if values.get("MODAL_ENVIRONMENT") != RESEARCH_ENVIRONMENT:
        raise RuntimeError(f"Set MODAL_ENVIRONMENT={RESEARCH_ENVIRONMENT} explicitly")


def portable_relative(value: str) -> str:
    if not value or value != value.strip() or "\\" in value or ":" in value or "\x00" in value:
        raise ValueError("Use a nonempty portable relative volume path with forward slashes")
    path = PurePosixPath(value)
    if path.is_absolute() or any(part in {".", ".."} for part in value.split("/")):
        raise ValueError("Volume paths cannot be absolute or contain dot traversal")
    if value.startswith("~") or "//" in value:
        raise ValueError("Volume paths cannot use home expansion or empty components")
    return value


def volume_path(root: Path, relative: str, *, directory: bool = False) -> Path:
    """Resolve an uploaded path, including symlinks, within one named mount."""
    portable_relative(relative)
    base = root.resolve()
    path = (base / relative).resolve()
    if not path.is_relative_to(base):
        raise ValueError("Uploaded path escapes its volume")
    if directory and not path.is_dir():
        raise FileNotFoundError(f"Uploaded directory is missing: {relative}")
    if not directory and not path.is_file():
        raise FileNotFoundError(f"Uploaded file is missing: {relative}")
    return path


def safe_name(value: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", value):
        raise ValueError("Use a 1-64 character identifier containing letters, digits, '.', '_' or '-'")
    return value


class ExperimentRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    benchmark: Literal["chestagentbench"] = "chestagentbench"
    experiment_id: str
    questions: str
    answers: str
    audit: str
    figures_root: str
    condition: Literal["baseline", "retrieval_only", "anomaly_only", "full_context"]
    limit: int = Field(default=1, ge=1, le=1000)
    resume: bool = False
    case_id: str | None = None
    question_id: str | None = None
    detector_backends: list[Literal["anomalyclip", "chestxray", "biovil"]] = Field(default_factory=list, max_length=3)

    _paths = field_validator("questions", "answers", "audit", "figures_root")(portable_relative)
    _identifier = field_validator("experiment_id")(safe_name)

    @field_validator("detector_backends")
    @classmethod
    def unique_detectors(cls, value):
        if len(value) != len(set(value)):
            raise ValueError("Detector identifiers must be unique")
        return value


def load_request(relative: str, mounts: MountPaths = MountPaths()) -> ExperimentRequest:
    path = volume_path(mounts.data, relative)
    if path.stat().st_size > 64 * 1024:
        raise ValueError("Experiment request must not exceed 64 KiB")
    return ExperimentRequest.model_validate_json(path.read_text(encoding="utf-8"))


def cloud_settings(config_path: str | Path, mounts: MountPaths = MountPaths()) -> Settings:
    settings = Settings.load(config_path)
    if settings.app.mode != "models" or settings.models.reasoner != "medgemma":
        raise ValueError("Cloud research requires the native MedGemma model backend")
    if settings.models.device != "cuda" or settings.models.dtype != "bfloat16":
        raise ValueError("Initial GPU profile requires explicit CUDA and BF16")
    if settings.models.cpu_quantization != "none" or not settings.models.local_files_only:
        raise ValueError("Cloud runs require uploaded local-only weights and no CPU quantization")
    settings.paths.weights = str(mounts.weights)
    settings.paths.data = str(mounts.data)
    settings.paths.db = str(mounts.output / "reference-index")
    settings.paths.artifacts = str(mounts.output / "artifacts")
    settings.paths.state = str(mounts.output / "state" / "sessions.json")
    settings.models.anomalyclip_checkpoint = str(mounts.weights / "anomalyclip" / "epoch_15.pth")
    settings.models.anomalyclip_backbone = str(mounts.weights / "anomalyclip" / "ViT-L-14-336px.pt")
    settings.models.detector_cache = str(mounts.weights / "torchxrayvision")
    settings.models.biovil_checkpoint_dir = str(mounts.weights / "biovil_t")
    for key, (repo_id, _) in MODEL_REVISIONS.items():
        configured = settings.models.medgemma_id if key == "medgemma" else settings.models.siglip_id
        if configured != repo_id:
            raise ValueError(f"Unexpected {key} identity in the initial cloud profile")
    return settings


def _inspect_biovil_files(directory: str | Path) -> dict:
    """Check offline bundle presence without imports, downloads or tensor loading.

    This is a file-completeness check; the acquisition receipt and inference
    record establish checkpoint hashes and actual loading separately.
    """
    root = Path(directory).resolve()
    files: dict[str, int] = {}
    invalid = []
    for name in BIOVIL_FILES:
        path = (root / name).resolve()
        try:
            if not path.is_relative_to(root) or not path.is_file():
                invalid.append(name)
                continue
            size = path.stat().st_size
            if size <= 0:
                invalid.append(name)
                continue
            files[name] = size
        except OSError:
            invalid.append(name)
    return {
        "installed": not invalid, "files": len(files), "file_bytes": files,
        "total_bytes": sum(files.values()), "missing_or_empty": invalid,
        "reason": "offline bundle files present; inference not verified" if not invalid
        else "required offline BioViL-T files missing, empty or outside checkpoint directory",
    }


def inspect_uploaded_models(settings: Settings, *, reasoner: bool = True, retrieval: bool = True,
                            anomaly: bool = True) -> dict:
    """Inspect uploaded weights and pinned identity before any tensor loading."""
    checks: dict = {}
    manifest_path = Path(settings.paths.weights) / "download_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
    for key, enabled in (("medgemma", reasoner), ("siglip", retrieval)):
        if not enabled:
            continue
        repo_id, revision = MODEL_REVISIONS[key]
        status = inspect_model(settings.model_path(repo_id))
        record = manifest.get(key, {})
        status["pinned_revision_matches"] = record.get("repo_id") == repo_id and record.get("revision") == revision
        checks[key] = status
        if not status["installed"] or not status["pinned_revision_matches"]:
            raise FileNotFoundError(f"Upload complete {key} weights and their pinned download manifest")
    selected = getattr(settings.models, "detector_backends", []) or [settings.models.triage_backend]
    if anomaly and "anomalyclip" in selected:
        from ..models.anomalyclip.artifacts import inspect_anomalyclip
        checks["anomalyclip"] = inspect_anomalyclip(
            settings.paths.weights, checkpoint=settings.models.anomalyclip_checkpoint,
            backbone=settings.models.anomalyclip_backbone,
        )
        if not checks["anomalyclip"]["installed"]:
            raise FileNotFoundError("Upload the complete AnomalyCLIP prompt and backbone")
    if anomaly and "chestxray" in selected:
        from ..downloads import DETECTOR_FILENAME
        checks["chestxray"] = inspect_checkpoint(Path(settings.models.detector_cache) / DETECTOR_FILENAME)
        if not checks["chestxray"]["installed"]:
            raise FileNotFoundError("Upload the configured chest finding classifier checkpoint")
    if anomaly and "biovil" in selected:
        checks["biovil"] = _inspect_biovil_files(settings.models.biovil_checkpoint_dir)
        if not checks["biovil"]["installed"]:
            missing = ", ".join(checks["biovil"]["missing_or_empty"])
            raise FileNotFoundError(f"Upload the complete offline BioViL-T bundle: {missing}")
    if anomaly and any(name not in {"anomalyclip", "chestxray", "biovil"} for name in selected):
        raise ValueError("Cloud detector profile supports anomalyclip, chestxray and biovil only")
    return checks


def request_inputs(request: ExperimentRequest, mounts: MountPaths = MountPaths()) -> dict:
    return {
        "questions_path": volume_path(mounts.data, request.questions),
        "answers_path": volume_path(mounts.data, request.answers),
        "audit_path": volume_path(mounts.data, request.audit),
        "figures_root": volume_path(mounts.data, request.figures_root, directory=True),
        "results_path": mounts.output / "results" / f"{safe_name(request.experiment_id)}.jsonl",
    }
