"""Standard-library GLINT development scoring and frozen-union augmentation."""
from __future__ import annotations

import hashlib
from itertools import combinations
import json
import math
from pathlib import Path

from infra.detector_union_frozen import evaluate_frozen

REPO = "Deepnoid/GLINT-CXR"
REVISION = "32e07d6db073f9a83449ad5518ae989739b52905"
WEIGHT_SHA256 = "7accd30f33da4e7880dbf39876e076c04355c579bec0af07776f5ac344cef296"
WEIGHT_BYTES = 1814192788
PROMPTS = (
    ("Atelectasis", "There is atelectasis."),
    ("Calcification", "There is calcification."),
    ("Cardiomegaly", "There is cardiomegaly."),
    ("Consolidation", "There is consolidation."),
    ("Diffuse Nodule", "There are diffuse nodules."),
    ("Effusion", "There is pleural effusion."),
    ("Emphysema", "There is emphysema."),
    ("Fibrosis", "There is fibrosis."),
    ("Fracture", "There is a fracture."),
    ("Mass", "There is a mass."),
    ("Nodule", "There is a nodule."),
    ("Pleural Thickening", "There is pleural thickening."),
    ("Pneumothorax", "There is pneumothorax."),
)
REQUIRED_FILES = (
    "LICENSE.md", "LICENSES/Apache-2.0.txt", "LICENSES/CC-BY-NC-4.0.txt", "README.md",
    "align_layers.py", "common_layers.py", "config.json", "configuration_glint.py", "dfr.py",
    "losses.py", "model.safetensors", "modeling_glint.py", "preprocessor_config.json",
    "text_encoders.py", "tokenizer.json", "tokenizer_config.json", "utils.py", "vision_encoders.py", "vocab.txt",
)
PERCENTILES = (99, 95, 90, 85, 80, 75, 50, 25, 0)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_assets(root: Path) -> dict:
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if manifest["repo"] != REPO or manifest["revision"] != REVISION:
        raise ValueError("GLINT asset source or revision changed")
    files = {row["path"]: row for row in manifest["files"]}
    if set(files) != set(REQUIRED_FILES):
        raise ValueError("GLINT asset manifest does not match the reviewed allowlist")
    for name, row in files.items():
        path = root / name
        if path.stat().st_size != row["bytes"] or sha256_file(path) != row["sha256"]:
            raise ValueError(f"GLINT asset failed verification: {name}")
    weight = files["model.safetensors"]
    if weight["bytes"] != WEIGHT_BYTES or weight["sha256"] != WEIGHT_SHA256:
        raise ValueError("GLINT model weights differ from the pinned publisher digest")
    return manifest


def quantile(values: list[float], probability: float) -> float:
    """NumPy-compatible linear quantile for one-dimensional finite values."""
    ordered = sorted(values)
    if not ordered or not 0 <= probability <= 1 or not all(math.isfinite(v) for v in ordered):
        raise ValueError("Quantile needs finite values and probability in [0, 1]")
    position = (len(ordered) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def _counts(fired: set[str], truth: dict[str, str]) -> dict:
    abnormal = {case for case, label in truth.items() if label == "abnormal"}
    normal = {case for case, label in truth.items() if label == "normal"}
    return {
        "abnormal_flagged": len(fired & abnormal), "abnormal_total": len(abnormal),
        "normal_flagged": len(fired & normal), "normal_total": len(normal),
        "recall": len(fired & abnormal) / len(abnormal),
        "normal_flag_rate": len(fired & normal) / len(normal),
        "missed_abnormal": sorted(abnormal - fired), "flagged_normal": sorted(fired & normal),
    }


def _auc(scores: dict[str, float], truth: dict[str, str]) -> float:
    abnormal = [scores[case] for case, label in truth.items() if label == "abnormal"]
    normal = [scores[case] for case, label in truth.items() if label == "normal"]
    wins = sum(value > other for value in abnormal for other in normal)
    ties = sum(value == other for value in abnormal for other in normal)
    return (wins + 0.5 * ties) / (len(abnormal) * len(normal))


def evaluate_glint_addition(base_records: list[dict], glint_records: list[dict],
                            truth: dict[str, str], spec: dict) -> dict:
    """Tune only GLINT's cut on development; the previous team stays untouched."""
    baseline = evaluate_frozen(base_records, truth, spec)
    scores = {row["case_id"]: float(row["score"]) for row in glint_records}
    if len(scores) != len(glint_records) or set(scores) != set(truth):
        raise ValueError("GLINT needs exactly one score per development image")
    if not all(math.isfinite(value) and 0 <= value <= 1 for value in scores.values()):
        raise ValueError("GLINT probabilities must be finite and in [0, 1]")
    base_fired = {case for case in truth if case not in baseline["union"]["missed_abnormal"]
                  and not (truth[case] == "normal" and case not in baseline["union"]["flagged_normal"])}
    normal_scores = [scores[case] for case, label in truth.items() if label == "normal"]
    cuts = {"fixed_0.5": 0.5, "zero_normal": max(normal_scores)}
    cuts.update({f"normal_{percentile}": quantile(normal_scores, percentile / 100)
                 for percentile in PERCENTILES})

    policies = {}
    for name, cut in cuts.items():
        glint_fired = {case for case in truth if scores[case] > cut}
        policies[name] = {
            "cut": cut, "glint": _counts(glint_fired, truth),
            "frozen_plus_glint": _counts(base_fired | glint_fired, truth),
        }
    full = [(name, row) for name, row in policies.items()
            if row["frozen_plus_glint"]["abnormal_flagged"] == row["frozen_plus_glint"]["abnormal_total"]]
    best_full = min(full, key=lambda item: (item[1]["frozen_plus_glint"]["normal_flagged"], item[0])) if full else None
    best_name, best_row = min(
        policies.items(),
        key=lambda item: (-item[1]["frozen_plus_glint"]["abnormal_flagged"],
                          item[1]["frozen_plus_glint"]["normal_flagged"], item[0]))
    return {
        "baseline_union": baseline["union"],
        "glint_auc": _auc(scores, truth), "policies": policies,
        "best_full_coverage": ({"policy": best_full[0], **best_full[1]} if best_full else None),
        "best": {"policy": best_name, **best_row},
        "development_only": True, "holdout_scores_used": False,
    }


def evaluate_glint_subsets(base_records: list[dict], glint_records: list[dict],
                           truth: dict[str, str], spec: dict) -> dict:
    """Search subsets containing GLINT while every old detector keeps its frozen cut."""
    old = tuple(spec["detectors"])
    cells = {(row["detector"], row["case_id"]): float(row["score"])
             for row in base_records if row["detector"] in old}
    expected = {(detector, case) for detector in old for case in truth}
    if len(cells) != sum(row["detector"] in old for row in base_records) or set(cells) != expected:
        raise ValueError("Every old detector needs one score per image for subset screening")
    glint_scores = {row["case_id"]: float(row["score"]) for row in glint_records}
    if len(glint_scores) != len(glint_records) or set(glint_scores) != set(truth):
        raise ValueError("GLINT needs exactly one score per image for subset screening")
    old_flags = {detector: {case for case in truth
                            if cells[detector, case] > spec["detectors"][detector]["cut"]}
                 for detector in old}
    normal_scores = [glint_scores[case] for case, label in truth.items() if label == "normal"]
    cuts = {"fixed_0.5": 0.5, "zero_normal": max(normal_scores)}
    cuts.update({f"normal_{percentile}": quantile(normal_scores, percentile / 100)
                 for percentile in PERCENTILES})

    policies = {}
    full_candidates = []
    for policy, cut in cuts.items():
        flags = {**old_flags, "glint": {case for case in truth if glint_scores[case] > cut}}
        rows = []
        for size in range(0, len(old) + 1):
            for others in combinations(old, size):
                members = (*others, "glint")
                fired = set().union(*(flags[member] for member in members))
                rows.append({"detectors": list(members), **_counts(fired, truth)})
        best = min(rows, key=lambda row: (-row["abnormal_flagged"], row["normal_flagged"],
                                          len(row["detectors"]), row["detectors"]))
        full = [row for row in rows if row["abnormal_flagged"] == row["abnormal_total"]]
        best_full = min(full, key=lambda row: (row["normal_flagged"], len(row["detectors"]),
                                               row["detectors"])) if full else None
        policies[policy] = {"cut": cut, "best": best, "best_full_coverage": best_full}
        if best_full:
            full_candidates.append((policy, cut, best_full))
    best_full = min(full_candidates,
                    key=lambda item: (item[2]["normal_flagged"], len(item[2]["detectors"]),
                                      item[0], item[2]["detectors"])) if full_candidates else None
    return {
        "policies": policies,
        "best_full_coverage": ({"policy": best_full[0], "cut": best_full[1], **best_full[2]}
                               if best_full else None),
        "old_cuts_changed": False, "development_only": True, "holdout_scores_used": False,
    }
