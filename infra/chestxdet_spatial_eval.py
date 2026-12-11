"""Scoring and single-answer inputs for the detector-first ChestX-Det pilot."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

LABELS = (
    "Atelectasis", "Calcification", "Cardiomegaly", "Consolidation", "Diffuse Nodule", "Effusion",
    "Emphysema", "Fibrosis", "Fracture", "Mass", "Nodule", "Pleural Thickening", "Pneumothorax",
)
NO_FINDING = "No abnormality identified"
ANSWER_SCHEMA = {"type": "object", "properties": {"finding": {"enum": [*LABELS, NO_FINDING], "type": "string"}},
                 "required": ["finding"], "additionalProperties": False}
CONDITIONS = ("image_only", "boxes_and_named", "detector_evidence")
NAME_LOOKUP = {label.casefold(): label for label in LABELS} | {
    "pleural effusion": "Effusion", "pulmonary fibrosis": "Fibrosis",
}


def canonical_box_name(label: str) -> str:
    return NAME_LOOKUP.get(label.casefold(), label)


def box_iou(left, right) -> float:
    x = max(0, min(left[2], right[2]) - max(left[0], right[0]))
    y = max(0, min(left[3], right[3]) - max(left[1], right[1]))
    overlap = x * y
    a = (left[2] - left[0]) * (left[3] - left[1])
    b = (right[2] - right[0]) * (right[3] - right[1])
    return float(overlap / (a + b - overlap)) if overlap else 0.0


def mask_iou(left: np.ndarray, right: np.ndarray) -> float:
    overlap = np.count_nonzero(left & right)
    return float(overlap / np.count_nonzero(left | right)) if overlap else 0.0


def score_regions(case: str, annotation: dict, image_size: tuple[int, int], boxes, masks, heatmap) -> dict:
    width, height = image_size
    if heatmap.shape != (height, width) or not np.isfinite(heatmap).all():
        raise ValueError("Heatmap is not aligned with the original image")
    peak_y, peak_x = np.unravel_index(int(np.argmax(heatmap)), heatmap.shape)
    has_peak = bool(np.ptp(heatmap) > 0)
    box_masks = []
    for proposal in boxes:
        x0, y0, x1, y1 = proposal.box_xyxy_norm
        raster = np.zeros((height, width), dtype=bool)
        raster[int(y0*height):int(np.ceil(y1*height)), int(x0*width):int(np.ceil(x1*width))] = True
        box_masks.append(raster)
    regions = []
    for index, (label, box, polygon) in enumerate(zip(annotation["syms"], annotation["boxes"],
                                                       annotation["polygons"], strict=True)):
        normalized = np.array(box, dtype=float) / [width, height, width, height]
        mask_image = Image.new("1", (width, height))
        ImageDraw.Draw(mask_image).polygon([tuple(point) for point in polygon], fill=1)
        gold_mask = np.asarray(mask_image, dtype=bool)
        ious = [box_iou(p.box_xyxy_norm, normalized) for p in boxes]
        regions.append({
            "annotation_id": f"{case}:{index}", "label": label,
            "box_iou": max(ious, default=0.0),
            "named_box_iou": max((iou for proposal, iou in zip(boxes, ious, strict=True)
                                  if canonical_box_name(proposal.label) == label), default=0.0),
            "box_as_mask_iou": max((mask_iou(raster, gold_mask) for raster in box_masks), default=0.0),
            "medsam_mask_iou": max((mask_iou(p.mask, gold_mask) for p in masks), default=0.0),
            "qfae_peak_inside": bool(has_peak and gold_mask[peak_y, peak_x]),
            "image_center_inside": bool(gold_mask[height//2, width//2]),
        })
    return {"case_id": case, "regions": regions, "box_proposals": len(boxes), "mask_proposals": len(masks),
            "qfae_peak_xy": [int(peak_x), int(peak_y)] if has_peak else None}


def spatial_totals(cases: list[dict]) -> dict:
    rows = [row for case in cases for row in case["regions"]]
    box = {row["annotation_id"] for row in rows if row["box_iou"] >= .5}
    box_mask = {row["annotation_id"] for row in rows if row["box_as_mask_iou"] >= .5}
    masks = {row["annotation_id"] for row in rows if row["medsam_mask_iou"] >= .5}
    heatmap = {row["annotation_id"] for row in rows if row["qfae_peak_inside"]}
    return {
        "annotation_count": len(rows), "case_count": len(cases),
        "box_iou_at_least_half": len(box),
        "named_box_iou_at_least_half": sum(row["named_box_iou"] >= .5 for row in rows),
        "box_as_mask_iou_at_least_half": len(box_mask), "medsam_mask_iou_at_least_half": len(masks),
        "mask_additions_vs_box_as_mask": sorted(masks - box_mask),
        "mask_losses_vs_box_as_mask": sorted(box_mask - masks),
        "qfae_peak_inside_polygons": len(heatmap),
        "center_inside_polygons": sum(row["image_center_inside"] for row in rows),
        "qfae_peak_on_regions_missed_by_geometry": sorted(heatmap - (box | masks)),
        "box_proposals": sum(case["box_proposals"] for case in cases),
        "mask_proposals": sum(case["mask_proposals"] for case in cases),
    }


def _hint_lines(evidence: dict) -> str:
    hints: dict[str, list[str]] = {}
    for candidate in evidence["candidates"]:
        for proposal in candidate["proposals"]:
            if proposal.get("parent_mark_id"):
                hint = f"{proposal['mark_id']} traces {proposal['parent_mark_id']}"
            else:
                hint = proposal.get("mark_text") or proposal["label"]
            if hint:
                hints.setdefault(proposal["detector_id"], []).append(hint)
    return "\n".join(f"{source}: {', '.join(dict.fromkeys(items))}" for source, items in hints.items())


def build_messages(query: Path, overlay: Path | None = None, evidence: dict | None = None) -> list[dict]:
    content = [{"type": "text", "text": "Q0 — the original X-ray. Inspect this image first."},
               {"type": "image", "path": str(query)}]
    if overlay is not None:
        content.extend([{"type": "text", "text": "Q1 — a marked copy for a second look at Q0."},
                        {"type": "image", "path": str(overlay)}])
    if evidence is not None:
        hints = _hint_lines(evidence)
        if hints:
            content.append({"type": "text", "text": "Hints for a second look:\n" + hints})
    content.append({"type": "text", "text": "Choose the one best finding supported by the original X-ray Q0. "
                    "Return only a JSON object with one finding field. Allowed values: " +
                    json.dumps([*LABELS, NO_FINDING])})
    return [{"role": "system", "content": "Form your own impression from the original X-ray Q0. "
             "If you have detector hints, use them to decide where or what to recheck on Q0. "
             "Keep a suggested finding only if you can support it on Q0. "
             "You may choose a finding outside the marks or absent from the hints."},
            {"role": "user", "content": content}]


def parse_answer(text: str) -> str:
    def unique(pairs):
        if len(pairs) != 1:
            raise ValueError("Expected exactly one finding field")
        return dict(pairs)

    data = json.loads(text, object_pairs_hook=unique)
    if not isinstance(data, dict) or set(data) != {"finding"} or data["finding"] not in (*LABELS, NO_FINDING):
        raise ValueError("Expected one allowed finding")
    return data["finding"]


def paired_results(records: list[dict], gold: dict) -> dict:
    cells = {(r["case_id"], r["condition"]): r for r in records}
    expected = {(case, condition) for case in gold for condition in CONDITIONS}
    if len(cells) != len(records) or set(cells) != expected:
        raise ValueError("Every case must have exactly one result per condition")
    scorable = {case for case, labels in gold.items() if labels}
    single = {case for case, labels in gold.items() if len(labels) == 1}
    hit_sets = {}
    results = {}
    for condition in CONDITIONS:
        hits = {case for case in scorable if cells[case, condition]["answer"] in gold[case]}
        hit_sets[condition] = hits
        results[condition] = {"match": len(hits), "scorable": len(scorable),
                              "single_label_match": len(hits & single), "single_label_total": len(single),
                              "valid": sum(cells[case, condition]["answer"] is not None for case in gold)}
    comparisons = {
        f"{condition}_vs_{baseline}": {
            "gained_cases": sorted(hit_sets[condition] - hit_sets[baseline]),
            "lost_cases": sorted(hit_sets[baseline] - hit_sets[condition]),
        }
        for index, condition in enumerate(CONDITIONS)
        for baseline in CONDITIONS[:index]
    }
    return {"conditions": results, "unannotated_cases": sorted(set(gold) - scorable),
            "comparisons": comparisons, **comparisons["detector_evidence_vs_image_only"]}
