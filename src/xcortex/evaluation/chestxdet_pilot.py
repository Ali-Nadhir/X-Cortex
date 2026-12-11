"""Prompt and annotation-based scoring for the paired ChestX-Det pilot."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Literal, get_args

from pydantic import BaseModel, ConfigDict, Field, model_validator

FindingLabel = Literal[
    "Atelectasis", "Calcification", "Cardiomegaly", "Consolidation", "Diffuse Nodule", "Effusion",
    "Emphysema", "Fibrosis", "Fracture", "Mass", "Nodule", "Pleural Thickening", "Pneumothorax",
]
LABELS: tuple[str, ...] = get_args(FindingLabel)
CONDITIONS = ("image_only", "detectors", "all_labels")


class PilotAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    present: list[FindingLabel] = Field(max_length=len(LABELS))
    uncertain: list[FindingLabel] = Field(max_length=len(LABELS))

    @model_validator(mode="after")
    def distinct_findings(self):
        findings = self.present + self.uncertain
        if len(findings) != len(set(findings)):
            raise ValueError("Each finding may appear at most once")
        return self


FINDING_VERDICTS = ("present", "uncertain")
ANSWER_SCHEMA = {
    "type": "object",
    "properties": {label: {"type": "string", "enum": list(FINDING_VERDICTS)} for label in LABELS},
    "additionalProperties": False,
}
SYSTEM_PROMPT = (
    "Independently inspect Q0, an unmarked chest radiograph. Identify abnormalities you can support "
    "from Q0. Auxiliary proposals, if supplied, are fallible hypotheses. A score describes its own "
    "detector and does not establish a diagnosis. Reject unsupported proposals and include findings "
    "you see even if they were not proposed. Return exactly one JSON object. Each key must be an "
    "allowed finding name, and its value must be the string present for a supported finding or "
    "uncertain for an equivocal finding. Omit unsupported findings. Return {} if neither supported "
    "nor equivocal findings exist. Do not repeat a key, explain the answer in prose, or call tools."
)


def _detector_ledger(candidates: list[dict]) -> list[dict]:
    by_label: dict[str, list[dict]] = {}
    for row in candidates:
        label = row["label"]
        source = {key: row[key] for key in ("detector_id", "score", "score_type", "threshold")}
        if label not in LABELS:
            raise ValueError(f"Unknown detector finding: {label!r}")
        if any(not isinstance(source[key], str) or not source[key] for key in ("detector_id", "score_type")):
            raise ValueError("Detector source and score type must be nonempty text")
        for key in ("score", "threshold"):
            if type(source[key]) not in (float, int) or not math.isfinite(source[key]):
                raise ValueError(f"Detector {key} must be a finite number")
        by_label.setdefault(label, []).append(source)
    return [
        {"label": label, "sources": sorted(by_label[label], key=lambda source: source["detector_id"])}
        for label in LABELS if label in by_label
    ]


def build_messages(image_path: str | Path, condition: str, candidates: list[dict] | None = None) -> list[dict]:
    """Keep Q0, vocabulary and task identical across all three conditions."""
    if condition not in CONDITIONS:
        raise ValueError(f"Unknown pilot condition: {condition!r}")
    if condition == "detectors" and candidates is None:
        raise ValueError("Detector condition requires its candidate list, which may be empty")
    if condition != "detectors" and candidates is not None:
        raise ValueError("Only the detector condition accepts per-image candidates")
    text = "Allowed finding names (output vocabulary): " + json.dumps(LABELS, separators=(",", ":"))
    if condition == "all_labels":
        text += "\nUnscored possible findings: " + json.dumps(LABELS, separators=(",", ":"))
    if candidates is not None:
        text += "\nImage-level detector proposals: " + json.dumps(_detector_ledger(candidates), separators=(",", ":"))
    text += '\nReturn a JSON object mapping findings on Q0 to "present" or "uncertain".'
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": [
            {"type": "text", "text": "Q0: original chest radiograph."},
            {"type": "image", "path": str(image_path)},
            {"type": "text", "text": text},
        ]},
    ]


def _unique_json_object(items: list[tuple[str, object]]) -> dict:
    result: dict[str, object] = {}
    for key, value in items:
        if key in result:
            raise ValueError(f"Repeated JSON key: {key!r}")
        result[key] = value
    return result


def parse_answer(text: str) -> dict[str, list[str]]:
    """Validate the finding-to-verdict object and normalize it for scoring."""
    data = json.loads(text, object_pairs_hook=_unique_json_object)
    if not isinstance(data, dict) or any(label not in LABELS or verdict not in FINDING_VERDICTS
                                         for label, verdict in data.items()):
        raise ValueError("Expected an object mapping allowed findings to present or uncertain")
    return {verdict: [label for label in LABELS if data.get(label) == verdict] for verdict in FINDING_VERDICTS}


def _ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def summarize(records: list[dict], gold_by_case: dict[str, list[str]]) -> dict:
    """Score every assigned case. Invalid answers get zero finding credit.

    Records use case_id, condition, answer (parsed JSON or None), and, for the
    detector condition, candidates (the supplied candidate label names).
    """
    if not gold_by_case or any(not set(labels).issubset(LABELS) for labels in gold_by_case.values()):
        raise ValueError("Expected nonempty pilot cohort with known finding labels")
    indexed: dict[tuple[str, str], dict] = {}
    for record in records:
        key = (record["case_id"], record["condition"])
        if key[0] not in gold_by_case or key[1] not in CONDITIONS or key in indexed:
            raise ValueError(f"Unexpected or duplicate result cell: {key!r}")
        indexed[key] = record

    results: dict[str, dict] = {}
    case_details: dict[str, dict[str, dict]] = {}
    detector_filter = dict(cases_with_detector_evidence=0, annotated_candidates=0, retained=0,
                           uncertain=0, omitted=0, lost_on_failed_generation=0,
                           annotated_not_proposed=0, recovered_without_proposal=0,
                           unmatched_candidates=0, unmatched_candidates_retained=0)
    for condition in CONDITIONS:
        cases: dict[str, dict] = {}
        for case_id, annotations in gold_by_case.items():
            gold = set(annotations)
            record = indexed.get((case_id, condition))
            answer = record.get("answer") if record is not None else None
            valid = answer is not None
            result = PilotAnswer.model_validate(answer) if valid else None
            present = set(result.present) if result is not None else set()
            uncertain = set(result.uncertain) if result is not None else set()
            cases[case_id] = {
                "status": "missing" if record is None else "valid" if valid else "failed",
                "matched": sorted(present & gold), "missed": sorted(gold - present),
                "unmatched": sorted(present - gold), "annotated_uncertain": sorted(uncertain & gold),
            }
            if condition == "detectors" and record is not None and "candidates" in record:
                proposed = set(record["candidates"])
                if not proposed.issubset(LABELS):
                    raise ValueError("Unknown finding in recorded candidates")
                annotated_proposals = proposed & gold
                detector_filter["cases_with_detector_evidence"] += 1
                detector_filter["annotated_candidates"] += len(annotated_proposals)
                detector_filter["retained"] += len(annotated_proposals & present)
                detector_filter["uncertain"] += len(annotated_proposals & uncertain)
                detector_filter["omitted"] += len(annotated_proposals - present - uncertain) if valid else 0
                detector_filter["lost_on_failed_generation"] += 0 if valid else len(annotated_proposals)
                detector_filter["annotated_not_proposed"] += len(gold - proposed)
                detector_filter["recovered_without_proposal"] += len((gold - proposed) & present)
                detector_filter["unmatched_candidates"] += len(proposed - gold)
                detector_filter["unmatched_candidates_retained"] += len((proposed - gold) & present)

        case_details[condition] = cases
        matched = sum(len(case["matched"]) for case in cases.values())
        missed = sum(len(case["missed"]) for case in cases.values())
        unmatched = sum(len(case["unmatched"]) for case in cases.values())
        results[condition] = {
            "assigned": len(cases), "valid": sum(case["status"] == "valid" for case in cases.values()),
            "failed": sum(case["status"] == "failed" for case in cases.values()),
            "missing": sum(case["status"] == "missing" for case in cases.values()),
            "matched": matched, "missed": missed, "unmatched": unmatched,
            "annotated_uncertain": sum(len(case["annotated_uncertain"]) for case in cases.values()),
            "recall": _ratio(matched, matched + missed), "precision": _ratio(matched, matched + unmatched),
            "f1": _ratio(2 * matched, 2 * matched + missed + unmatched),
        }

    paired = {}
    for baseline, comparison in (("image_only", "detectors"), ("image_only", "all_labels"), ("all_labels", "detectors")):
        wins, losses, tradeoffs, ties, unavailable = [], [], [], [], []
        gained, lost = 0, 0
        transitions = {"recovered": [], "regressed": []}
        for case_id in gold_by_case:
            before, after = case_details[baseline][case_id], case_details[comparison][case_id]
            before_valid, after_valid = before["status"] == "valid", after["status"] == "valid"
            gained += len(set(after["matched"]) - set(before["matched"]))
            lost += len(set(before["matched"]) - set(after["matched"]))
            if not (before_valid and after_valid):
                unavailable.append(case_id)
                if before_valid != after_valid:
                    transitions["recovered" if after_valid else "regressed"].append(case_id)
                continue
            matched_delta = len(after["matched"]) - len(before["matched"])
            unmatched_delta = len(after["unmatched"]) - len(before["unmatched"])
            if matched_delta >= 0 and unmatched_delta <= 0 and (matched_delta or unmatched_delta):
                wins.append(case_id)
            elif matched_delta <= 0 and unmatched_delta >= 0 and (matched_delta or unmatched_delta):
                losses.append(case_id)
            elif matched_delta or unmatched_delta:
                tradeoffs.append(case_id)
            else:
                ties.append(case_id)
        paired[f"{comparison}_vs_{baseline}"] = {
            "assigned_pairs": len(gold_by_case), "matched_finding_gains": gained, "matched_finding_losses": lost,
            "improved_cases": wins, "worsened_cases": losses, "tradeoff_cases": tradeoffs, "tied_cases": ties,
            "pairs_with_unavailable_answer": unavailable, "validity_transitions": transitions,
        }
    return {"conditions": results, "paired": paired, "detector_candidate_filter": detector_filter,
            "cases": case_details, "empty_annotation_cases": sum(not labels for labels in gold_by_case.values()),
            "scoring_note": "Unmatched predictions are disagreements with available annotations. Empty annotations "
                            "do not establish normality. Failed or missing answers earn no matched finding credit."}
