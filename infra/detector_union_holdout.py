"""Selection and integrity checks for the untouched detector-union cohort."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import re

SEED = "xcortex-detector-holdout110-v1"
COHORT_PATH = Path("benchmarks/detector-holdout110-v1")
DEVELOPMENT_PATH = Path("benchmarks/hint120-v1")
MONTGOMERY_BINARY_PATH = Path("benchmarks/montgomery-cxr/binary50-v1")
RUN_ID = "union-holdout110-v1"
HOLDOUT2_SEED = "xcortex-detector-holdout110-v2"
HOLDOUT2_PATH = Path("benchmarks/detector-holdout110-v2")
HOLDOUT2_RUN_ID = "glint-yolo-holdout110-v2"
HOLDOUT3_SEED = "xcortex-detector-holdout110-v3"
HOLDOUT3_PATH = Path("benchmarks/detector-holdout110-v3")
HOLDOUT3_RUN_ID = "glint-yolo-holdout110-v3"


def _order(key: str, name: str, seed: str = SEED) -> str:
    return hashlib.sha256(f"{seed}:{key}:{name}".encode()).hexdigest()


def choose_chestxdet(rows: list[dict], excluded_original_ids: set[str], seed: str = SEED,
                     single_count: int = 30, multi_count: int = 30) -> list[dict]:
    """Choose the requested single/multi-label positives before inference."""
    eligible = [row for row in rows if row["file_name"] not in excluded_original_ids and row.get("syms")]
    single = [row for row in eligible if len(set(row["syms"])) == 1]
    multi = [row for row in eligible if len(set(row["syms"])) >= 2]
    if len(single) < single_count or len(multi) < multi_count:
        raise ValueError("Insufficient untouched ChestX-Det positives for the frozen holdout design")
    chosen = sorted(single, key=lambda row: _order("cd-single", row["file_name"], seed))[:single_count]
    chosen += sorted(multi, key=lambda row: _order("cd-multi", row["file_name"], seed))[:multi_count]
    if len({row["file_name"] for row in chosen}) != single_count + multi_count:
        raise ValueError("Duplicate ChestX-Det holdout selection")
    return chosen


def checked_holdout_manifest(root: Path, development: dict, montgomery_binary: dict) -> dict:
    manifest = json.loads((root / "manifest.json").read_bytes())
    cases = manifest["cases"]
    labels = Counter(row["label"] for row in cases)
    sources = Counter(row["source"] for row in cases)
    single = sum(row["label"] == "abnormal" and len(row["gold"]) == 1 for row in cases)
    multi = sum(row["label"] == "abnormal" and len(row["gold"]) >= 2 for row in cases)
    if (manifest.get("state") != "complete" or manifest.get("selection_seed") != SEED
            or labels != {"abnormal": 60, "normal": 50}
            or sources != {"chestxdet": 60, "montgomery": 25, "shenzhen": 25}
            or single != 30 or multi != 30 or len(cases) != 110):
        raise ValueError("Stored cohort is not the frozen 60 abnormal / 50 normal holdout")
    if len({row["id"] for row in cases}) != 110 or len({row["sha256"] for row in cases}) != 110:
        raise ValueError("Holdout case IDs and normalized images must be unique")

    development_keys = {(row["source"], row["original_id"]) for row in development["cases"]}
    montgomery_keys = {("montgomery", row["original_id"]) for row in montgomery_binary["cases"]}
    holdout_keys = {(row["source"], row["original_id"]) for row in cases}
    if len(holdout_keys) != 110 or holdout_keys & (development_keys | montgomery_keys):
        raise ValueError("Holdout source images overlap an earlier cohort")
    previous_hashes = {row["sha256"] for row in development["cases"]}
    previous_hashes |= {row["sha256"] for row in montgomery_binary["cases"]}
    if previous_hashes & {row["sha256"] for row in cases}:
        raise ValueError("Holdout normalized images overlap an earlier cohort")
    for row in cases:
        if not re.fullmatch(r"[a-z]{2}-[0-9a-f]{12}\.png", row["id"]):
            raise ValueError("Expected an opaque case ID")
        image = root / "images" / row["id"]
        if hashlib.sha256(image.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError("Stored holdout image failed verification")
    return manifest


def checked_holdout2_manifest(root: Path, previous_manifests: list[dict], seed: str = HOLDOUT2_SEED,
                              single_count: int = 30, multi_count: int = 30) -> dict:
    """Verify a 60-positive/50-Shenzhen-normal untouched cohort."""
    manifest = json.loads((root / "manifest.json").read_bytes())
    cases = manifest["cases"]
    labels = Counter(row["label"] for row in cases)
    sources = Counter(row["source"] for row in cases)
    single = sum(row["label"] == "abnormal" and len(row["gold"]) == 1 for row in cases)
    multi = sum(row["label"] == "abnormal" and len(row["gold"]) >= 2 for row in cases)
    if (manifest.get("state") != "complete" or manifest.get("selection_seed") != seed
            or labels != {"abnormal": 60, "normal": 50}
            or sources != {"chestxdet": 60, "shenzhen": 50}
            or single != single_count or multi != multi_count or len(cases) != 110):
        raise ValueError("Stored cohort is not the frozen holdout-2 design")
    if len({row["id"] for row in cases}) != 110 or len({row["sha256"] for row in cases}) != 110:
        raise ValueError("Holdout-2 case IDs and normalized images must be unique")

    previous = [row for old in previous_manifests for row in old["cases"]]
    # Montgomery binary50 predates explicit per-case sources; all newer cohorts carry them.
    previous_keys = {(row.get("source", "montgomery"), row["original_id"]) for row in previous}
    previous_hashes = {row["sha256"] for row in previous}
    holdout_keys = {(row["source"], row["original_id"]) for row in cases}
    if len(holdout_keys) != 110 or holdout_keys & previous_keys:
        raise ValueError("Holdout-2 source images overlap an earlier cohort")
    if previous_hashes & {row["sha256"] for row in cases}:
        raise ValueError("Holdout-2 normalized images overlap an earlier cohort")
    for row in cases:
        if not re.fullmatch(r"[a-z]{2}-[0-9a-f]{12}\.png", row["id"]):
            raise ValueError("Expected an opaque case ID")
        image = root / "images" / row["id"]
        if hashlib.sha256(image.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError("Stored holdout-2 image failed verification")
    return manifest


def checked_holdout3_manifest(root: Path, previous_manifests: list[dict]) -> dict:
    return checked_holdout2_manifest(root, previous_manifests, seed=HOLDOUT3_SEED,
                                     single_count=28, multi_count=32)
