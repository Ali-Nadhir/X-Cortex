"""Two-arm hint pilot: prompts, answer contract and scoring.

Arm A receives the original X-ray only. Arm B receives the same X-ray, a
separately rendered copy with VinDr YOLO boxes, and a short hint list. Both
arms answer one question: abnormal or normal, and if abnormal, the single
best finding name.
"""
from __future__ import annotations

import json
from pathlib import Path

from infra.chestxdet_spatial_eval import LABELS, NAME_LOOKUP

NONE = "None"
STATUSES = ("normal", "abnormal")
CONDITIONS = ("image_only", "detector_hints")
ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "status": {"type": "string", "enum": list(STATUSES)},
        "finding": {"type": "string", "enum": [*LABELS, NONE]},
    },
    "required": ["status", "finding"],
    "additionalProperties": False,
}


def build_messages(query: Path, overlay: Path | None = None, hints: str | None = None) -> list[dict]:
    content = [
        {"type": "text", "text": "Q0 — the original chest X-ray. Inspect this image first."},
        {"type": "image", "path": str(query)},
    ]
    if overlay is not None:
        content.extend([
            {"type": "text", "text": "Q1 — the same X-ray with detector boxes drawn for a second look."},
            {"type": "image", "path": str(overlay)},
        ])
    if hints:
        content.append({"type": "text", "text": "Detector hints for a second look (machine output, may be wrong):\n" + hints})
    content.append({
        "type": "text",
        "text": "Decide whether Q0 shows any radiographic abnormality. "
                "If it does, name the single best finding from the allowed list. "
                "If it does not, use status normal and finding None. "
                'Return only JSON: {"status":"abnormal"|"normal","finding":"<allowed label or None>"}. '
                "Allowed findings: " + json.dumps([*LABELS, NONE]),
    })
    return [
        {"role": "system", "content": "Form your own impression from the original chest X-ray Q0. "
         "Detector hints are auxiliary machine output. Use them only to decide where or what to recheck on Q0. "
         "Keep a suggested finding only if you can see support for it on Q0, including regions outside any box."},
        {"role": "user", "content": content},
    ]


def canonical(name: str) -> str:
    return NAME_LOOKUP.get(name.casefold(), name)


def parse_answer(text: str) -> dict:
    def unique(pairs):
        if len(pairs) != 2:
            raise ValueError("Expected exactly the status and finding fields")
        return dict(pairs)

    data = json.loads(text, object_pairs_hook=unique)
    if not isinstance(data, dict) or set(data) != {"status", "finding"}:
        raise ValueError("Expected status and finding")
    status, finding = data["status"], data["finding"]
    if status not in STATUSES or finding not in (*LABELS, NONE):
        raise ValueError("Value outside the answer contract")
    if status == "normal" and finding != NONE:
        raise ValueError("A normal answer cannot name a finding")
    if status == "abnormal" and finding == NONE:
        raise ValueError("An abnormal answer must name a finding")
    return {"status": status, "finding": finding}


def outcome(answer: dict | None, case: str, truth: dict) -> str:
    """full | partial | missed | correct_normal | false_alarm | invalid."""
    if answer is None:
        return "invalid"
    if truth["label"] == "normal":
        return "correct_normal" if answer["status"] == "normal" else "false_alarm"
    if answer["status"] == "normal":
        return "missed"
    return "full" if canonical(answer["finding"]) in truth["gold"] else "partial"


def score_records(records: list[dict], truth: dict[str, dict],
                  condition_names: tuple[str, ...] = CONDITIONS) -> dict:
    cells = {(row["case_id"], row["condition"]): row for row in records}
    expected = {(case, condition) for case in truth for condition in condition_names}
    if len(cells) != len(records) or set(cells) != expected:
        raise ValueError("Every case needs exactly one answer per condition")

    def tally(condition: str, cases: list[str]) -> dict:
        counts = {key: 0 for key in ("full", "partial", "missed", "correct_normal", "false_alarm", "invalid")}
        for case in cases:
            counts[outcome(cells[case, condition]["answer"], case, truth[case])] += 1
        return counts

    positives = sorted(case for case, row in truth.items() if row["label"] == "abnormal")
    negatives = sorted(case for case, row in truth.items() if row["label"] == "normal")
    if not positives or not negatives:
        raise ValueError("Both classes are required")

    conditions, by_source = {}, {}
    for condition in condition_names:
        counts = tally(condition, sorted(truth))
        positives_counts = tally(condition, positives)
        negatives_counts = tally(condition, negatives)
        called = positives_counts["full"] + positives_counts["partial"]
        conditions[condition] = {
            **counts,
            "positive_total": len(positives), "negative_total": len(negatives),
            "sensitivity": called / len(positives),
            "exact_name_rate": positives_counts["full"] / len(positives),
            "name_precision": positives_counts["full"] / called if called else None,
            "specificity": negatives_counts["correct_normal"] / len(negatives),
            "valid": len(truth) - counts["invalid"],
        }
        sources = sorted({row["source"] for row in truth.values()})
        by_source[condition] = {
            source: tally(condition, sorted(case for case, row in truth.items() if row["source"] == source))
            for source in sources
        }

    def correct(condition: str, case: str) -> bool:
        result = outcome(cells[case, condition]["answer"], case, truth[case])
        return result in {"full", "correct_normal"}

    comparisons = {}
    for condition in condition_names[1:]:
        base = condition_names[0]
        comparisons[f"{condition}_vs_{base}"] = {
            "gained_cases": sorted(case for case in truth if correct(condition, case) and not correct(base, case)),
            "lost_cases": sorted(case for case in truth if correct(base, case) and not correct(condition, case)),
            "positive_full_gained": sorted(case for case in positives
                                           if outcome(cells[case, condition]["answer"], case, truth[case]) == "full"
                                           and outcome(cells[case, base]["answer"], case, truth[case]) != "full"),
            "positive_full_lost": sorted(case for case in positives
                                         if outcome(cells[case, base]["answer"], case, truth[case]) == "full"
                                         and outcome(cells[case, condition]["answer"], case, truth[case]) != "full"),
            "negative_gained": sorted(case for case in negatives
                                      if outcome(cells[case, condition]["answer"], case, truth[case]) == "correct_normal"
                                      and outcome(cells[case, base]["answer"], case, truth[case]) != "correct_normal"),
            "negative_lost": sorted(case for case in negatives
                                    if outcome(cells[case, base]["answer"], case, truth[case]) == "correct_normal"
                                    and outcome(cells[case, condition]["answer"], case, truth[case]) != "correct_normal"),
        }
    return {"conditions": conditions, "by_source": by_source, "comparisons": comparisons}


def exact_mcnemar(gained: int, lost: int) -> float:
    from math import comb

    total = gained + lost
    if total == 0:
        return 1.0
    tail = sum(comb(total, index) for index in range(min(gained, lost) + 1))
    return min(1.0, 2 * tail / 2 ** total)
