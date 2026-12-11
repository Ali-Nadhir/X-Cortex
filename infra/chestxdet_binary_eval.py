"""Build inputs and score paired normal-versus-abnormal MedGemma calls."""
from __future__ import annotations

import json
from pathlib import Path

from infra.chestxdet_spatial_eval import _hint_lines


CONDITIONS = ("image_only", "duplicate_original", "detector_evidence")
STATUSES = ("normal", "abnormal")
ANSWER_SCHEMA = {
    "type": "object",
    "properties": {"status": {"type": "string", "enum": list(STATUSES)}},
    "required": ["status"],
    "additionalProperties": False,
}


def build_messages(query: Path, overlay: Path | None = None, evidence: dict | None = None) -> list[dict]:
    content = [
        {"type": "text", "text": "Q0 — the original chest X-ray. Inspect this image first."},
        {"type": "image", "path": str(query)},
    ]
    if overlay is not None:
        content.extend([
            {"type": "text", "text": "Q1 — a copy of the same X-ray for a second look."},
            {"type": "image", "path": str(overlay)},
        ])
    if evidence is not None:
        hints = _hint_lines(evidence)
        if hints:
            content.append({"type": "text", "text": "Detector hints for a second look:\n" + hints})
    content.append({
        "type": "text",
        "text": 'Does Q0 show a radiographic abnormality? Give only {"status":"abnormal"} or {"status":"normal"}.',
    })
    return [
        {"role": "system", "content": "Form your own impression from the original chest X-ray Q0. "
         "Use any detector hints only to decide where or what to recheck on Q0. "
         "Base your answer on what is visible in Q0, including regions beyond any marks."},
        {"role": "user", "content": content},
    ]


def parse_answer(text: str) -> str:
    def one_field(pairs):
        if len(pairs) != 1:
            raise ValueError("Expected exactly one status field")
        return dict(pairs)

    answer = json.loads(text, object_pairs_hook=one_field)
    if not isinstance(answer, dict) or set(answer) != {"status"} or answer["status"] not in STATUSES:
        raise ValueError("Expected a normal or abnormal status")
    return answer["status"]


def paired_results(records: list[dict], gold: dict[str, str]) -> dict:
    cells = {(row["case_id"], row["condition"]): row["answer"] for row in records}
    expected = {(case, condition) for case in gold for condition in CONDITIONS}
    if len(cells) != len(records) or set(cells) != expected:
        raise ValueError("Every case must have exactly one result per condition")
    positives = {case for case, label in gold.items() if label == "abnormal"}
    negatives = {case for case, label in gold.items() if label == "normal"}
    if not positives or not negatives or len(positives | negatives) != len(gold):
        raise ValueError("The cohort must have verified normal and abnormal labels")

    results = {}
    hits = {}
    for condition in CONDITIONS:
        abnormal = {case for case in gold if cells[case, condition] == "abnormal"}
        normal = {case for case in gold if cells[case, condition] == "normal"}
        invalid = set(gold) - (abnormal | normal)
        true_positive, true_negative = positives & abnormal, negatives & normal
        false_positive, false_negative = negatives & abnormal, positives & normal
        hits[condition] = {"abnormal": true_positive, "normal": true_negative}
        results[condition] = {
            "true_positive": len(true_positive), "false_negative": len(false_negative),
            "true_negative": len(true_negative), "false_positive": len(false_positive),
            "abnormal_total": len(positives), "normal_total": len(negatives),
            "invalid_abnormal": len(invalid & positives), "invalid_normal": len(invalid & negatives),
            "invalid_cases": sorted(invalid), "valid": len(gold) - len(invalid),
            "sensitivity": len(true_positive) / len(positives),
            "specificity": len(true_negative) / len(negatives),
            "missed_abnormal_cases": sorted(false_negative), "false_alarm_cases": sorted(false_positive),
        }
    comparisons = {
        f"{condition}_vs_{baseline}": {
            label: {
                "gained_cases": sorted(hits[condition][label] - hits[baseline][label]),
                "lost_cases": sorted(hits[baseline][label] - hits[condition][label]),
            }
            for label in STATUSES
        }
        for index, condition in enumerate(CONDITIONS)
        for baseline in CONDITIONS[:index]
    }
    return {"conditions": results, "comparisons": comparisons}
