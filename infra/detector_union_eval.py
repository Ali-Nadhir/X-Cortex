"""Normalize six detector outputs to abnormal candidates and evaluate every union."""
from __future__ import annotations

from itertools import combinations

DETECTORS = ("yolo", "densenet", "resnet", "biovil", "anomalyclip", "qfae")
OPERATING_POINTS = {
    "yolo": 0.25,
    "densenet": 1.0,       # maximum raw score / publisher per-class threshold
    "resnet": 1.0,         # maximum raw score / publisher per-class threshold
    "biovil": 0.0,         # maximum positive-minus-negative margin
    "anomalyclip": 0.5,    # generic softmax cut; not clinically validated
    "qfae": 0.0,           # no published operating point; exposes any positive response
}
THRESHOLD_ROLES = {
    "yolo": "publisher inference confidence",
    "densenet": "publisher per-class operating points",
    "resnet": "publisher per-class operating points",
    "biovil": "prior pilot margin cut",
    "anomalyclip": "uncalibrated generic softmax cut",
    "qfae": "uncalibrated positive-response cut; no published threshold",
}


def evaluate_union(records: list[dict], truth: dict[str, str]) -> dict:
    cells = {(row["detector"], row["case_id"]): float(row["score"]) for row in records}
    expected = {(detector, case) for detector in DETECTORS for case in truth}
    if len(cells) != len(records) or set(cells) != expected:
        raise ValueError("Every detector needs exactly one scalar score for every image")
    if set(truth.values()) - {"abnormal", "normal"} or len(set(truth.values())) != 2:
        raise ValueError("Both abnormal and normal truth labels are required")

    flags = {
        detector: {case for case in truth if cells[detector, case] >= OPERATING_POINTS[detector]}
        for detector in DETECTORS
    }

    def measure(members: tuple[str, ...]) -> dict:
        fired = set().union(*(flags[member] for member in members)) if members else set()
        abnormal = {case for case, label in truth.items() if label == "abnormal"}
        normal = {case for case, label in truth.items() if label == "normal"}
        return {
            "detectors": list(members), "detector_count": len(members),
            "abnormal_flagged": len(fired & abnormal), "abnormal_total": len(abnormal),
            "normal_flagged": len(fired & normal), "normal_total": len(normal),
            "recall": len(fired & abnormal) / len(abnormal),
            "normal_flag_rate": len(fired & normal) / len(normal),
            "missed_abnormal": sorted(abnormal - fired),
            "flagged_normal": sorted(fired & normal),
        }

    individual = {detector: measure((detector,)) for detector in DETECTORS}
    subsets = [measure(members) for size in range(1, len(DETECTORS) + 1)
               for members in combinations(DETECTORS, size)]
    full = [row for row in subsets if row["abnormal_flagged"] == row["abnormal_total"]]
    best_full = min(full, key=lambda row: (row["normal_flagged"], row["detector_count"], row["detectors"])) if full else None
    best_recall = min(subsets, key=lambda row: (-row["abnormal_flagged"], row["normal_flagged"],
                                                row["detector_count"], row["detectors"]))
    cumulative = []
    for size in range(1, len(DETECTORS) + 1):
        cumulative.append(measure(DETECTORS[:size]))
    return {
        "operating_points": OPERATING_POINTS, "threshold_roles": THRESHOLD_ROLES,
        "individual": individual, "cumulative_in_inventory_order": cumulative,
        "subsets": subsets, "full_coverage_subset_count": len(full),
        "best_full_coverage": best_full, "best_recall": best_recall,
        "always_on_detectors": [detector for detector in DETECTORS
                                if individual[detector]["abnormal_flagged"] == individual[detector]["abnormal_total"]
                                and individual[detector]["normal_flagged"] == individual[detector]["normal_total"]],
    }
