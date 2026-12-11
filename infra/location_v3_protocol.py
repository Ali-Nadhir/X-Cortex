"""Frozen v3 location-display selection and MedGemma prompt; no detector names."""
from __future__ import annotations

import json
from pathlib import Path

LABELS = (
    "Atelectasis", "Calcification", "Cardiomegaly", "Consolidation", "Diffuse Nodule", "Effusion",
    "Emphysema", "Fibrosis", "Fracture", "Mass", "Nodule", "Pleural Thickening", "Pneumothorax",
)
CONDITIONS = ("image_only", "location_only")
SYSTEM = (
    "Form your own impression from the original chest X-ray Q0. Any additional image is only "
    "a second look at Q0, not a separate case. Make the final decision from Q0 itself."
)
QUESTION = (
    "Decide whether Q0 shows any radiographic abnormality. If it does, name the single best "
    "finding from the allowed list. If it does not, use status normal and finding None. "
    'Return only JSON: {"status":"abnormal"|"normal","finding":"<allowed label or None>"}. '
    "Allowed findings: " + json.dumps([*LABELS, "None"])
)
PROMPT_LABELS = LABELS


def select_display(glint_score: float, yolo_score: float, spec: dict) -> str:
    if glint_score > spec["detectors"]["glint"]["cut"]:
        return "glint_map"
    if yolo_score > spec["detectors"]["yolo"]["cut"]:
        return "yolo_boxes"
    return "none"


def fallback_boxes(yolo_record: dict, spec: dict) -> list[list[float]]:
    cut = spec["detectors"]["yolo"]["cut"]
    boxes = [box for box in yolo_record["details"]["boxes"] if float(box["score"]) > cut]
    boxes.sort(key=lambda box: float(box["score"]), reverse=True)
    return [[float(value) for value in box["box_xyxy_norm"]] for box in boxes[:3]]


def top_map_index(glint_record: dict) -> int:
    probabilities = glint_record["details"]["prompt_probabilities"]
    if set(probabilities) != set(PROMPT_LABELS):
        raise ValueError("GLINT prompt bank changed")
    return max(range(len(PROMPT_LABELS)), key=lambda index: probabilities[PROMPT_LABELS[index]])


def build_messages(query: Path, overlay: Path | None = None) -> list[dict]:
    content = [
        {"type": "text", "text": "Q0 — the original chest X-ray. Inspect this image first."},
        {"type": "image", "path": str(query)},
    ]
    if overlay is not None:
        content.extend([
            {"type": "text", "text": (
                "Q1 — the same X-ray with any detector locations shown as unlabeled visual markers. "
                "The markers show possible abnormal locations only. They carry no diagnosis names "
                "and may be false positives. Recheck these locations on Q0, but also inspect the "
                "rest of Q0. Do not infer a diagnosis from the appearance, number, size, colour, "
                "or position of markers."
            )},
            {"type": "image", "path": str(overlay)},
        ])
    content.append({"type": "text", "text": QUESTION})
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": content}]
