"""Small positive-only check of unlabeled, known location cues for MedGemma."""
from __future__ import annotations

import json
import math
from pathlib import Path
import re
from typing import Any

from PIL import Image, ImageDraw

from infra.chestxdet_binary_eval import ANSWER_SCHEMA, build_messages, parse_answer
from infra.modal_chestxdet_spatial import DATASET, digest_bytes, verified_gold, write_json

DEVELOPMENT_REPORT = Path("/output/chestxdet-spatial/dev20-20261118T210517413871Z/detectors.json")
IMAGE_ROOT = Path("/data") / DATASET / "train"
SELECTION_SEED = "chestx-det-binary-location-2026-v1"
CASE_COUNT = 8


def _largest_drawable_box(boxes, size: tuple[int, int]) -> tuple[int, int, int, int] | None:
    width, height = size
    drawable = []
    for x0, y0, x1, y1 in boxes:
        if not all(math.isfinite(value) for value in (x0, y0, x1, y1)):
            continue
        if 0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height:
            box = (math.floor(x0), math.floor(y0), min(width - 1, math.ceil(x1)), min(height - 1, math.ceil(y1)))
            if box[2] > box[0] and box[3] > box[1]:
                drawable.append(box)
    return max(drawable, key=lambda box: (box[2] - box[0]) * (box[3] - box[1]), default=None)


def run_oracle_probe(backend: Any, out: Path, batch_size: int) -> dict:
    """Compare two copies of the same image, with an unlabeled outline on one copy."""
    if batch_size < 1:
        raise ValueError("A positive batch size is required")
    source_report = json.loads(DEVELOPMENT_REPORT.read_bytes())
    if source_report["state"] != "complete" or len(source_report["cases"]) != 20:
        raise ValueError("Missing completed ChestX-Det development input report")
    hashes = {case["case_id"]: case["q0_sha256"] for case in source_report["cases"]}
    if len(hashes) != 20 or any(not re.fullmatch(r"[0-9]+\.png", case) for case in hashes):
        raise ValueError("Invalid ChestX-Det input IDs")
    annotations = verified_gold()
    ordering = sorted(hashes, key=lambda case: digest_bytes(f"{SELECTION_SEED}:{case}".encode()))
    target = out / "annotation_probe"
    target.mkdir(parents=True, exist_ok=True)
    cases = []
    for case_id in ordering:
        if not annotations[case_id]["boxes"]:
            continue
        query = IMAGE_ROOT / case_id
        if digest_bytes(query.read_bytes()) != hashes[case_id]:
            raise ValueError(f"Original image changed for {case_id}")
        with Image.open(query) as source:
            box = _largest_drawable_box(annotations[case_id]["boxes"], source.size)
            if box is None:
                continue
            marked_image = source.convert("RGB")
        ImageDraw.Draw(marked_image).rectangle(box, outline=(0, 210, 255), width=max(2, round(min(marked_image.size) / 250)))
        marked = target / case_id
        marked_image.save(marked, format="PNG")
        cases.append((case_id, query, marked))
        if len(cases) == CASE_COUNT:
            break
    if len(cases) != CASE_COUNT:
        raise ValueError(f"Only {len(cases)} ChestX-Det cases have drawable annotations")

    records = []
    for condition, marked_copy in (("duplicate_original", False), ("annotation_outline", True)):
        for start in range(0, len(cases), batch_size):
            batch = cases[start:start + batch_size]
            messages = [build_messages(query, marked if marked_copy else query) for _, query, marked in batch]
            generations = backend.generate_batch(messages, response_schema=ANSWER_SCHEMA)
            for (case_id, _, marked), generation in zip(batch, generations, strict=True):
                if generation["finish_reason"] == "timeout":
                    raise TimeoutError("MedGemma timed out during the positive-only outline check")
                if generation["image_count"] != 2:
                    raise ValueError("Both outline check conditions require exactly two images")
                answer = None
                if generation["status"] == "completed":
                    try:
                        answer = parse_answer(generation["text"])
                    except ValueError:
                        pass
                records.append({
                    "case_id": case_id, "condition": condition, "answer": answer, "generation": generation,
                    "q0_sha256": hashes[case_id],
                    "q1_sha256": digest_bytes(marked.read_bytes()) if marked_copy else hashes[case_id],
                })
    calls = {
        condition: sorted(row["case_id"] for row in records
                          if row["condition"] == condition and row["answer"] == "abnormal")
        for condition in ("duplicate_original", "annotation_outline")
    }
    report = {
        "cohort": "Eight annotated positives from the ChestX-Det development pilot",
        "mark": "Largest drawable reference box with no finding name",
        "selection_seed": SELECTION_SEED, "positive_total": CASE_COUNT, "records": records,
        "abnormal_calls": {condition: len(ids) for condition, ids in calls.items()},
        "valid_calls": {condition: sum(row["answer"] is not None for row in records if row["condition"] == condition)
                        for condition in calls},
        "gained_cases": sorted(set(calls["annotation_outline"]) - set(calls["duplicate_original"])),
        "lost_cases": sorted(set(calls["duplicate_original"]) - set(calls["annotation_outline"])),
    }
    write_json(target / "reasoner.json", report)
    return report
