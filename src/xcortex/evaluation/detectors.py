"""Collect cached detector outputs independently of MedGemma and gold labels."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from ..config import Settings
from ..core.messages import Study
from ..core.pipeline import AnalysisPipeline
from ..tools.registry import ToolRegistry, build_registry
from .checkpoints import results_lock, resume_fingerprint
from .gpu import GPUCaseMonitor
from .provenance import append_record, experiment_provenance, sha256_file, write_json


class DetectorInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    case_id: str = Field(min_length=1)
    image_id: str = Field(min_length=1)
    image_path: str = Field(min_length=1)
    split: Literal["development", "test"]
    region: Literal["chest"] = "chest"


def collect_detector_outputs(settings: Settings, manifest_path: str | Path,
                             output_directory: str | Path, *, resume: bool = False,
                             images_root: str | Path | None = None, on_checkpoint=None) -> dict:
    """Never call a reasoner or derive finding ground truth from MCQ choices.

    Saved raw scores/maps need an independent, specified matching/labeling step
    before use in detector_coverage. Failed attempted pairs are not retried.
    """
    manifest = Path(manifest_path)
    root = Path(images_root).resolve() if images_root else manifest.resolve().parent
    rows = [DetectorInput.model_validate(json.loads(line)) for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows or len({row.image_id for row in rows}) != len(rows):
        raise ValueError("Detector manifest must contain unique, nonempty image IDs")
    sources = {}
    for row in rows:
        path = (root / row.image_path).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError(f"Image is missing or outside the declared image root: {row.image_id}")
        sources[row.image_id] = path
    selected = deepcopy(settings)
    selected.rag.enabled = False
    selected.models.segmentation_enabled = False
    registry = build_registry(selected)
    if not len(registry):
        raise ValueError("At least one candidate detector is required")
    backends = selected.models.detector_backends or [selected.models.triage_backend]
    out = Path(output_directory)
    results_file = out / "detectors.jsonl"
    with results_lock(results_file):
        provenance_file = out / "detectors.provenance.json"
        if not resume and (results_file.exists() or provenance_file.exists()):
            raise FileExistsError("Detector output exists; choose a new directory or resume unchanged collection")
        provenance = experiment_provenance(selected, {"detector_inputs": manifest},
                                            experiment_id="detector_collection", condition="detector_collection", artifact_directory=out)
        provenance["query_images"] = {key: sha256_file(path) for key, path in sources.items()}
        provenance["resume_fingerprint"] = resume_fingerprint(provenance)
        records = []
        if resume:
            if not results_file.exists() or not provenance_file.exists():
                raise FileNotFoundError("Resume requires original detector results and provenance")
            previous = json.loads(provenance_file.read_text(encoding="utf-8"))
            if previous.get("resume_fingerprint") != provenance["resume_fingerprint"]:
                raise ValueError("Detector resume rejected: inputs, source, environment or model configuration changed")
            # Fail closed on truncated logs; case records remain available for audit.
            records = [json.loads(line) for line in results_file.read_text(encoding="utf-8").splitlines() if line.strip()]
        else:
            write_json(provenance_file, provenance, exclusive=True)
        seen = {(record["image_id"], record["detector_id"]) for record in records}
        expected = {(row.image_id, backend) for row in rows for backend in backends}
        if len(seen) != len(records) or not seen <= expected:
            raise ValueError("Detector resume found duplicate or incompatible records")
        with results_file.open("a" if resume else "x", encoding="utf-8") as log:
            for row in rows:
                for backend, tool in zip(backends, registry):
                    pair = (row.image_id, backend)
                    if pair in seen:
                        continue
                    pair_id = hashlib.sha256(json.dumps(pair).encode()).hexdigest()[:24]
                    run_dir = out / pair_id
                    record_file = run_dir / "result.json"
                    base: dict[str, Any] = {"case_id": row.case_id, "image_id": row.image_id, "split": row.split,
                            "detector_id": backend, "source_image_sha256": provenance["query_images"][row.image_id],
                            "artifact_directory": str(run_dir.resolve())}
                    if run_dir.exists():
                        if not resume:
                            raise FileExistsError(f"Detector artifact directory exists: {run_dir}")
                        record = json.loads(record_file.read_text(encoding="utf-8")) if record_file.exists() else {}
                        if record.get("status") not in {"completed", "failed"}:
                            record = {**base, "status": "failed", "error_type": "InterruptedAttempt",
                                      "error": "Previously started detector pair was interrupted; not retried"}
                            write_json(record_file, record)
                    else:
                        run_dir.mkdir(parents=True)
                        write_json(record_file, {**base, "status": "running"})
                        single = ToolRegistry()
                        single.register(tool)
                        pipeline = AnalysisPipeline(single, selected)
                        study = Study(id=pair_id, image_path=str(sources[row.image_id]), history="",
                                      metadata={"case_id": row.case_id, "region": "chest"})
                        start = time.perf_counter()
                        gpu = GPUCaseMonitor(selected.models.device, enabled=selected.app.mode != "mock")
                        interrupted = None
                        try:
                            gpu.start()
                            bundle = pipeline.run(study, run_dir, lambda *args: None)
                            record = {**base, "status": "completed", "evidence": [asdict(item) for item in bundle.items]}
                        except BaseException as exc:
                            record = {**base, "status": "failed", "error_type": type(exc).__name__, "error": str(exc)}
                            if not isinstance(exc, Exception):
                                interrupted = exc
                        record["latency_seconds"] = time.perf_counter() - start
                        try:
                            record["gpu"] = gpu.finish()
                        except Exception as exc:
                            record["gpu"] = {"measured": False, "telemetry_error": str(exc)}
                        write_json(record_file, record)
                        if interrupted is not None:
                            append_record(log, record)
                            if on_checkpoint is not None:
                                on_checkpoint()
                            raise interrupted
                    if record.get("image_id") != row.image_id or record.get("detector_id") != backend:
                        raise ValueError("Detector case recovery found mismatched identities")
                    append_record(log, record)
                    records.append(record)
                    if on_checkpoint is not None:
                        on_checkpoint()
        summary = {"pairs": len(records), "completed": sum(r["status"] == "completed" for r in records),
                   "failed": sum(r["status"] == "failed" for r in records), "results": str(results_file.resolve()),
                   "clinical_recall_measured": False, "note": "Raw detector collection; reviewed finding matches required for coverage scoring"}
        write_json(out / "detectors.summary.json", summary)
        return summary
