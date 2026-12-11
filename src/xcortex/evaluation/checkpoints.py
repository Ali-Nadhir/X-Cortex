"""Single-writer experiment continuation without retrying attempted questions."""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import uuid
import sys

from .provenance import append_record, write_json


@contextmanager
def results_lock(path: Path):
    """OS lock, released on process exit. Cloud deployment also uses one writer."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(path.suffix + ".lock").open("a+b") as handle:
        if handle.tell() == 0:
            handle.write(b"\0")
            handle.flush()
        handle.seek(0)
        locked = False
        try:
            if sys.platform == "win32":
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            locked = True
            yield
        finally:
            if locked:
                handle.seek(0)
                if sys.platform == "win32":
                    import msvcrt
                    msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def resume_fingerprint(provenance: dict) -> str:
    keys = ("effective_settings_sha256", "input_files", "source_sha256", "model_manifests",
            "reference_index", "selection", "query_images", "condition", "environment")
    encoded = json.dumps({key: provenance.get(key) for key in keys}, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode()).hexdigest()


def task_run_id(experiment_id: str, index: int, question_id: str) -> str:
    task_hash = hashlib.sha256(question_id.encode()).hexdigest()[:12]
    return f"eval_{experiment_id}_{index:04d}_{task_hash}"


def restore_records(results_file: Path, experiment_dir: Path, tasks: list,
                    experiment_id: str, condition: str) -> list[dict]:
    """Recover durable case records or count interrupted starts as failures.

    An incomplete final JSONL write is archived, never interpreted as an answer.
    A started case is not automatically retried even if killed before generation.
    """
    raw = results_file.read_bytes()
    lines = raw.splitlines(keepends=True)
    records: dict[str, dict] = {}
    valid_bytes = 0
    task_ids = {task.question_id: task.case_id for task in tasks}

    def validate(record):
        qid = record.get("question_id")
        if (qid not in task_ids or record.get("case_id") != task_ids[qid]
                or record.get("experiment_id") != experiment_id or record.get("condition") != condition
                or record.get("status") not in {"completed", "failed", "interrupted", "skipped"}):
            raise ValueError("Resume found an incompatible case record")
        if qid in records:
            raise ValueError("Resume found duplicate task records")
        records[qid] = record

    for index, line in enumerate(lines):
        try:
            record = json.loads(line)
        except (ValueError, UnicodeDecodeError):
            if index != len(lines) - 1 or line.endswith(b"\n"):
                raise ValueError("Resume found corrupted experiment JSONL")
            results_file.with_name(f"{results_file.name}.partial-{uuid.uuid4().hex}").write_bytes(line)
            with results_file.open("r+b") as handle:
                handle.truncate(valid_bytes)
            break
        validate(record)
        valid_bytes += len(line)
    # A complete last JSON object without a newline still needs a separator.
    if records and results_file.stat().st_size and not results_file.read_bytes().endswith(b"\n"):
        with results_file.open("ab") as handle:
            handle.write(b"\n")
    with results_file.open("a", encoding="utf-8") as log:
        for index, task in enumerate(tasks, 1):
            if task.question_id in records:
                continue
            run_dir = experiment_dir / task_run_id(experiment_id, index, task.question_id)
            if not run_dir.exists():
                continue
            case_file = run_dir / "result.json"
            record = json.loads(case_file.read_text(encoding="utf-8")) if case_file.exists() else {}
            if record.get("status") in {None, "running"}:
                record = {"experiment_id": experiment_id, "condition": condition,
                          "question_id": task.question_id, "case_id": task.case_id,
                          "status": "interrupted", "predicted_choice": None,
                          "valid_choice": False, "correct": False,
                          "error_type": "InterruptedAttempt", "error": "Started case interrupted; not retried",
                          "artifact_directory": str(run_dir.resolve())}
                write_json(case_file, record)
            validate(record)
            append_record(log, record)
    return list(records.values())
