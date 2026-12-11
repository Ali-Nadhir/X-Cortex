"""Offline threshold policies for the six-detector candidate union.

Every policy sets each detector's cut from the development normals only, then
measures abnormal-image coverage and normal-image flags on the same cohort.
That is development tuning, not held-out validation.
"""
from __future__ import annotations

from itertools import combinations

import numpy as np

from infra.detector_union_eval import DETECTORS


POLICIES = ("fixed", "zero_normal", "normal_99", "normal_95", "normal_90", "normal_80")
POLICY_DESCRIPTIONS = {
    "fixed": "Published or prior-pilot operating points; no normal calibration.",
    "zero_normal": "Each detector cut strictly above its highest development-normal score.",
    "normal_99": "Each detector cut at the 99th percentile of development-normal scores.",
    "normal_95": "Each detector cut at the 95th percentile of development-normal scores.",
    "normal_90": "Each detector cut at the 90th percentile of development-normal scores.",
    "normal_80": "Each detector cut at the 80th percentile of development-normal scores.",
}


def _cells(records: list[dict], truth: dict[str, str]) -> dict[tuple[str, str], float]:
    cells = {(row["detector"], row["case_id"]): float(row["score"]) for row in records}
    expected = {(detector, case) for detector in DETECTORS for case in truth}
    if len(cells) != len(records) or set(cells) != expected:
        raise ValueError("Every detector needs exactly one scalar score for every image")
    if set(truth.values()) - {"abnormal", "normal"} or len(set(truth.values())) != 2:
        raise ValueError("Both abnormal and normal truth labels are required")
    return cells


def thresholds(records: list[dict], truth: dict[str, str], policy: str,
               fixed_points: dict[str, float]) -> dict[str, float]:
    """Return per-detector cuts; a flag requires score strictly greater than the cut."""
    if policy not in POLICIES:
        raise ValueError(f"Unknown policy {policy}")
    cells = _cells(records, truth)
    normal = {case for case, label in truth.items() if label == "normal"}
    if policy == "fixed":
        return {detector: float(fixed_points[detector]) for detector in DETECTORS}
    quantile = {"normal_99": 0.99, "normal_95": 0.95,
                "normal_90": 0.90, "normal_80": 0.80}.get(policy)
    cuts = {}
    for detector in DETECTORS:
        values = np.asarray([cells[detector, case] for case in sorted(normal)], dtype=np.float64)
        if not np.isfinite(values).all():
            raise ValueError(f"{detector} has nonfinite development-normal scores")
        # Strict > guarantees zero normal flags at the maximum. Percentiles use
        # linear interpolation so the expected normal-flag rate is 1 - quantile.
        cuts[detector] = (float(values.max()) if quantile is None
                          else float(np.quantile(values, quantile, method="linear")))
    return cuts


def measure(records: list[dict], truth: dict[str, str], cuts: dict[str, float],
            members: tuple[str, ...]) -> dict:
    cells = _cells(records, truth)
    abnormal = {case for case, label in truth.items() if label == "abnormal"}
    normal = {case for case, label in truth.items() if label == "normal"}
    fired = {case for case in truth
             if any(cells[detector, case] > cuts[detector] for detector in members)}
    return {
        "detectors": list(members), "detector_count": len(members),
        "abnormal_flagged": len(fired & abnormal), "abnormal_total": len(abnormal),
        "normal_flagged": len(fired & normal), "normal_total": len(normal),
        "recall": len(fired & abnormal) / len(abnormal),
        "normal_flag_rate": len(fired & normal) / len(normal),
        "missed_abnormal": sorted(abnormal - fired),
        "flagged_normal": sorted(fired & normal),
    }


def evaluate_policy(records: list[dict], truth: dict[str, str], policy: str,
                    fixed_points: dict[str, float]) -> dict:
    cuts = thresholds(records, truth, policy, fixed_points)
    individual = {detector: measure(records, truth, cuts, (detector,)) for detector in DETECTORS}
    subsets = [measure(records, truth, cuts, members)
               for size in range(1, len(DETECTORS) + 1)
               for members in combinations(DETECTORS, size)]
    full = [row for row in subsets if row["abnormal_flagged"] == row["abnormal_total"]]
    best_full = min(full, key=lambda row: (row["normal_flagged"], row["detector_count"],
                                           row["detectors"])) if full else None
    best = min(subsets, key=lambda row: (-row["abnormal_flagged"], row["normal_flagged"],
                                         row["detector_count"], row["detectors"]))
    return {
        "policy": policy, "description": POLICY_DESCRIPTIONS[policy], "cuts": cuts,
        "individual": individual, "subsets": subsets,
        "full_coverage_subset_count": len(full),
        "best_full_coverage": best_full, "best": best,
    }


def evaluate_policies(records: list[dict], truth: dict[str, str],
                      fixed_points: dict[str, float]) -> dict:
    return {
        "policies": {policy: evaluate_policy(records, truth, policy, fixed_points)
                     for policy in POLICIES},
        "interpretation": "Cuts are tuned on development normals; coverage is not held-out.",
    }


def greedy_union(records: list[dict], truth: dict[str, str], cuts: dict[str, float]) -> list[dict]:
    """Add the detector with the largest abnormal-coverage gain at each step."""
    chosen: list[str] = []
    remaining = list(DETECTORS)
    previous = measure(records, truth, cuts, tuple(chosen))
    steps = []
    while remaining:
        scored = []
        for detector in remaining:
            current = measure(records, truth, cuts, tuple(chosen + [detector]))
            added_abnormal = current["abnormal_flagged"] - previous["abnormal_flagged"]
            added_normal = current["normal_flagged"] - previous["normal_flagged"]
            scored.append((-added_abnormal, added_normal, DETECTORS.index(detector), detector, current))
        neg_gain, added_normal, _, detector, current = min(scored)
        chosen.append(detector)
        remaining.remove(detector)
        steps.append({
            "added": detector, "new_abnormal": -neg_gain, "new_normal_flags": added_normal,
            "abnormal_flagged": current["abnormal_flagged"],
            "normal_flagged": current["normal_flagged"], "detectors": list(chosen),
        })
        previous = current
    return steps


def score_separation(records: list[dict], truth: dict[str, str]) -> dict:
    """Rank-based separation per detector, insensitive to each model's score scale."""
    cells = _cells(records, truth)
    abnormal = sorted(case for case, label in truth.items() if label == "abnormal")
    normal = sorted(case for case, label in truth.items() if label == "normal")
    result = {}
    for detector in DETECTORS:
        a = np.asarray([cells[detector, case] for case in abnormal])
        n = np.asarray([cells[detector, case] for case in normal])
        greater = (a[:, None] > n[None, :]).sum()
        equal = (a[:, None] == n[None, :]).sum()
        result[detector] = {
            "auc": float((greater + 0.5 * equal) / (len(a) * len(n))),
            "abnormal_min": float(a.min()), "abnormal_median": float(np.median(a)),
            "abnormal_max": float(a.max()),
            "normal_median": float(np.median(n)), "normal_max": float(n.max()),
        }
    return result
