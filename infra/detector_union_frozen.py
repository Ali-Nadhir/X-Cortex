"""Evaluate one frozen detector-union specification without threshold search."""
from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC_PATH = ROOT / "configs" / "detector-union-candidate-v1.json"


def load_spec(path: Path = SPEC_PATH) -> dict:
    spec = json.loads(path.read_text(encoding="utf-8"))
    validate_spec(spec)
    return spec


def validate_spec(spec: dict) -> None:
    if spec.get("schema_version") != 1 or spec.get("flag_rule") != "score > cut":
        raise ValueError("Unsupported frozen detector-union specification")
    detectors = spec.get("detectors")
    if not isinstance(detectors, dict) or not detectors:
        raise ValueError("Frozen specification needs detectors")
    if set(detectors) - {"yolo", "densenet", "resnet", "biovil", "anomalyclip", "qfae", "glint"}:
        raise ValueError("Unknown detector in frozen specification")
    roles = set()
    for name, detector in detectors.items():
        if detector.get("role") not in {"coverage", "location"}:
            raise ValueError(f"Invalid role for {name}")
        cut = detector.get("cut")
        if not isinstance(cut, (int, float)) or not math.isfinite(cut):
            raise ValueError(f"Invalid cut for {name}")
        roles.add(detector["role"])
    if roles != {"coverage", "location"}:
        raise ValueError("The candidate needs both coverage and location members")
    if detectors.get("yolo", {}).get("role") != "location":
        raise ValueError("YOLO must be the frozen location member")


def _counts(fired: set[str], truth: dict[str, str]) -> dict:
    abnormal = {case for case, label in truth.items() if label == "abnormal"}
    normal = {case for case, label in truth.items() if label == "normal"}
    return {
        "abnormal_flagged": len(fired & abnormal), "abnormal_total": len(abnormal),
        "normal_flagged": len(fired & normal), "normal_total": len(normal),
        "recall": len(fired & abnormal) / len(abnormal),
        "normal_flag_rate": len(fired & normal) / len(normal),
        "missed_abnormal": sorted(abnormal - fired),
        "flagged_normal": sorted(fired & normal),
    }


def evaluate_frozen(records: list[dict], truth: dict[str, str], spec: dict) -> dict:
    """Score every frozen member; no subsets, percentiles, or cuts are fitted here."""
    validate_spec(spec)
    detectors = tuple(spec["detectors"])
    known = {"yolo", "densenet", "resnet", "biovil", "anomalyclip", "qfae", "glint"}
    if any(row.get("detector") not in known for row in records):
        raise ValueError("Raw predictions contain an unknown detector")
    # A development archive may contain explicitly excluded models. Only frozen
    # members participate; their raw rows must still be complete and unique.
    selected = [row for row in records if row["detector"] in detectors]
    cells = {(row["detector"], row["case_id"]): float(row["score"]) for row in selected}
    expected = {(detector, case) for detector in detectors for case in truth}
    if len(cells) != len(selected) or set(cells) != expected:
        raise ValueError("Every frozen detector needs exactly one scalar score for every image")
    if not all(math.isfinite(value) for value in cells.values()):
        raise ValueError("Frozen detector scores must be finite")
    if set(truth.values()) - {"abnormal", "normal"} or len(set(truth.values())) != 2:
        raise ValueError("Both abnormal and normal truth labels are required")

    flags = {
        detector: {case for case in truth if cells[detector, case] > spec["detectors"][detector]["cut"]}
        for detector in detectors
    }
    coverage = tuple(detector for detector in detectors if spec["detectors"][detector]["role"] == "coverage")
    coverage_fired = set().union(*(flags[detector] for detector in coverage))
    union_fired = set().union(*flags.values())

    yolo_cut = spec["detectors"]["yolo"]["cut"]
    location_boxes = {}
    for row in records:
        if row["detector"] != "yolo":
            continue
        details = row.get("details")
        if not isinstance(details, dict) or not isinstance(details.get("boxes"), list):
            raise ValueError("YOLO location details are missing or malformed")
        boxes = details["boxes"]
        kept = [box for box in boxes if math.isfinite(float(box["score"])) and float(box["score"]) > yolo_cut]
        location_boxes[row["case_id"]] = kept
    if set(location_boxes) != set(truth):
        raise ValueError("YOLO location details are missing for some images")

    map_cases = set()
    if "glint" in detectors:
        glint_cases = set()
        for row in records:
            if row["detector"] != "glint":
                continue
            details = row.get("details")
            shape = details.get("map_shape") if isinstance(details, dict) else None
            if (not isinstance(shape, list) or len(shape) != 2
                    or any(not isinstance(value, int) or value <= 0 for value in shape)):
                raise ValueError("GLINT dense-map details are missing or malformed")
            glint_cases.add(row["case_id"])
            if cells["glint", row["case_id"]] > spec["detectors"]["glint"]["cut"]:
                map_cases.add(row["case_id"])
        if glint_cases != set(truth):
            raise ValueError("GLINT dense-map details are missing for some images")

    abnormal = {case for case, label in truth.items() if label == "abnormal"}
    normal = {case for case, label in truth.items() if label == "normal"}
    any_location = {case for case in truth if location_boxes[case] or case in map_cases}
    return {
        "spec_id": spec["id"], "flag_rule": spec["flag_rule"],
        "cuts": {detector: spec["detectors"][detector]["cut"] for detector in detectors},
        "individual": {detector: _counts(flags[detector], truth) for detector in detectors},
        "coverage_union": _counts(coverage_fired, truth),
        "union": _counts(union_fired, truth),
        "locations": {
            "abnormal_images_with_boxes": sum(bool(location_boxes[case]) for case in abnormal),
            "normal_images_with_boxes": sum(bool(location_boxes[case]) for case in normal),
            "boxes": sum(map(len, location_boxes.values())),
            "abnormal_images_with_maps": len(map_cases & abnormal),
            "normal_images_with_maps": len(map_cases & normal),
            "abnormal_images_with_any_location": len(any_location & abnormal),
            "normal_images_with_any_location": len(any_location & normal),
            "boxes_per_image": {case: len(location_boxes[case]) for case in sorted(truth)},
        },
        "threshold_search_performed": False,
    }


def check_development(records: list[dict], truth: dict[str, str], spec: dict) -> dict:
    metrics = evaluate_frozen(records, truth, spec)
    expected = spec["development"]["expected"]
    for section in ("coverage_union", "union"):
        for key, value in expected[section].items():
            if metrics[section][key] != value:
                raise ValueError(f"Frozen {section} {key}={metrics[section][key]} != expected {value}")
    for key, value in expected["locations"].items():
        if metrics["locations"][key] != value:
            raise ValueError(f"Frozen locations {key}={metrics['locations'][key]} != expected {value}")
    return metrics
