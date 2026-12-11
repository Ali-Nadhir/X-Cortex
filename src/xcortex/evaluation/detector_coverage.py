"""Development-only detector subset selection from independently matched proposals.

No model, image interpretation or MCQ answer extraction occurs here. Finding
matches are evaluation annotations supplied by a reviewer/matcher, never context
for MedGemma. Coverage of these finite gold findings is not universal recall.
"""
from __future__ import annotations

import argparse
from collections import Counter
from decimal import Decimal, ROUND_CEILING
import hashlib
from itertools import combinations
import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class _Record(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class GoldFinding(_Record):
    finding_id: str = Field(min_length=1)
    label: str = Field(min_length=1)
    # Optional normalized xyxy geometry. Matching is supplied, not inferred here.
    box_xyxy: tuple[float, float, float, float] | None = None

    @model_validator(mode="after")
    def geometry(self):
        if self.box_xyxy is not None:
            x0, y0, x1, y1 = self.box_xyxy
            if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
                raise ValueError("box_xyxy must be nonempty normalized xyxy geometry")
        return self


class AnnotatedImage(_Record):
    sample_id: str = Field(min_length=1)
    case_id: str = Field(min_length=1)
    study_id: str = Field(min_length=1)
    patient_id: str | None = None
    image_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    status: Literal["annotated", "unannotated"] = "annotated"
    findings_exhaustive: bool = False
    annotation_source: str = Field(min_length=1)
    reviewer: str = Field(min_length=1)
    findings: tuple[GoldFinding, ...] = ()

    @model_validator(mode="after")
    def coherent(self):
        if len({f.finding_id for f in self.findings}) != len(self.findings):
            raise ValueError("Duplicate finding_id in image annotation")
        if self.status == "unannotated" and (self.findings or self.findings_exhaustive):
            raise ValueError("Unannotated images cannot supply findings or exhaustive negatives")
        return self


class AnnotationManifest(_Record):
    schema_version: Literal[1] = 1
    benchmark: Literal["ChestAgentBench"] = "ChestAgentBench"
    benchmark_revision: str = Field(min_length=1)
    cohort_id: str = Field(min_length=1)
    split: Literal["development", "evaluation"]
    ontology: str = Field(min_length=1)
    matching_policy: str = Field(min_length=1)
    matching_level: Literal["finding_identity", "localized_finding"] = "finding_identity"
    samples: tuple[AnnotatedImage, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def unique_samples(self):
        if len({s.sample_id for s in self.samples}) != len(self.samples):
            raise ValueError("Duplicate sample_id in annotation manifest")
        if len({s.image_sha256 for s in self.samples}) != len(self.samples):
            raise ValueError("Duplicate image hashes inflate the coverage denominator")
        return self


class DetectorSpec(_Record):
    detector_id: str = Field(min_length=1)
    model_revision: str = Field(min_length=1)
    checkpoint_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    scope: tuple[str, ...] = Field(min_length=1)
    # Include class thresholds, map threshold/region extraction and preprocessing.
    operating_point: dict[str, Any] = Field(min_length=1)


class Proposal(_Record):
    proposal_id: str = Field(min_length=1)
    kind: Literal["image_score", "finding_label", "box", "mask", "heatmap_region"]
    label: str | None = None
    score: float | None = None
    matched_finding_ids: tuple[str, ...] = ()

    @model_validator(mode="after")
    def coherent(self):
        if len(set(self.matched_finding_ids)) != len(self.matched_finding_ids):
            raise ValueError("Duplicate matched finding IDs")
        if self.kind == "image_score" and self.matched_finding_ids:
            raise ValueError("An image-level score cannot establish finding-level coverage")
        return self


class DetectorPrediction(_Record):
    sample_id: str = Field(min_length=1)
    image_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    detector_id: str = Field(min_length=1)
    status: Literal["completed", "failed", "unsupported", "not_run"]
    error: str | None = None
    # None means image abnormality was not evaluated by this detector.
    abnormality_flag: bool | None = None
    matching_reviewer: str | None = None
    proposals: tuple[Proposal, ...] = ()

    @model_validator(mode="after")
    def coherent(self):
        if len({p.proposal_id for p in self.proposals}) != len(self.proposals):
            raise ValueError("Duplicate proposal_id for detector/image")
        if self.status != "completed" and (self.proposals or self.abnormality_flag is not None):
            raise ValueError("Failed/unsupported/not_run rows cannot provide predictions")
        if self.status == "completed" and not (self.matching_reviewer or "").strip():
            raise ValueError("Completed predictions require independent matching review")
        return self


class PredictionManifest(_Record):
    schema_version: Literal[1] = 1
    cohort_id: str = Field(min_length=1)
    matching_policy: str = Field(min_length=1)
    detectors: tuple[DetectorSpec, ...] = Field(min_length=1)
    predictions: tuple[DetectorPrediction, ...]

    @model_validator(mode="after")
    def unique(self):
        if len({d.detector_id for d in self.detectors}) != len(self.detectors):
            raise ValueError("Duplicate detector_id in specs")
        keys = {(p.sample_id, p.detector_id) for p in self.predictions}
        if len(keys) != len(self.predictions):
            raise ValueError("Duplicate detector/sample prediction")
        return self


def _hash(value: Any) -> str:
    if isinstance(value, BaseModel):
        value = value.model_dump(mode="json")
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _validate_pair(annotations: AnnotationManifest, predictions: PredictionManifest):
    if annotations.cohort_id != predictions.cohort_id:
        raise ValueError("Annotation and prediction cohort IDs differ")
    if annotations.matching_policy != predictions.matching_policy:
        raise ValueError("Matching policies differ")
    samples = {s.sample_id: s for s in annotations.samples}
    specs = {d.detector_id: d for d in predictions.detectors}
    rows = {(p.sample_id, p.detector_id): p for p in predictions.predictions}
    expected = {(sample, detector) for sample in samples for detector in specs}
    missing, unexpected = expected - rows.keys(), rows.keys() - expected
    if missing or unexpected:
        raise ValueError(f"Prediction matrix incomplete or unknown: missing={sorted(missing)}, unknown={sorted(unexpected)}")
    for (sample_id, _), row in rows.items():
        sample = samples[sample_id]
        if sample.image_sha256 != row.image_sha256:
            raise ValueError(f"Prediction image hash differs for {sample_id}")
        gold_ids = {f.finding_id for f in sample.findings}
        for proposal in row.proposals:
            if not set(proposal.matched_finding_ids) <= gold_ids:
                raise ValueError(f"Unknown matched gold finding in sample {sample_id}")
            if (annotations.matching_level == "localized_finding"
                    and proposal.matched_finding_ids and proposal.kind not in {"box", "mask", "heatmap_region"}):
                raise ValueError("Localization coverage requires spatial proposals and reviewed matching")
    return samples, specs, rows


def coverage_report(annotations: AnnotationManifest, predictions: PredictionManifest,
                    detector_ids: tuple[str, ...] | list[str]) -> dict[str, Any]:
    """Score a declared union against the same finite, annotated gold findings.

    Missing matrix rows are rejected, so absent execution must be recorded as an
    explicit failure/not_run. Those statuses contribute misses, not exclusions.
    """
    samples, specs, rows = _validate_pair(annotations, predictions)
    selected = tuple(sorted(detector_ids))
    if len(set(selected)) != len(selected) or not set(selected) <= specs.keys():
        raise ValueError("Selection contains duplicate or unknown detector IDs")
    gold = {(s.sample_id, f.finding_id): f.label for s in samples.values()
            if s.status == "annotated" for f in s.findings}
    covered: set[tuple[str, str]] = set()
    proposals = unmatched = false_positives = 0
    statuses: Counter[str] = Counter()
    individual: dict[str, set[tuple[str, str]]] = {d: set() for d in selected}
    image_positive_total = image_positive_hits = image_negative_total = image_false_positives = 0
    image_missing_decisions = 0
    for sample in samples.values():
        flags = []
        for detector in selected:
            row = rows[sample.sample_id, detector]
            statuses[row.status] += 1
            if row.status != "completed":
                continue
            if row.abnormality_flag is not None:
                flags.append(row.abnormality_flag)
            for proposal in row.proposals:
                proposals += 1
                matches = {(sample.sample_id, f) for f in proposal.matched_finding_ids}
                individual[detector].update(matches)
                covered.update(matches)
                if not matches:
                    unmatched += 1
                    # An image score is not a distinct false-positive finding.
                    if (sample.status == "annotated" and sample.findings_exhaustive
                            and proposal.kind != "image_score"):
                        false_positives += 1
        if sample.status != "annotated":
            continue
        if sample.findings:
            image_positive_total += 1
            image_positive_hits += int(any(flags))
            image_missing_decisions += int(not flags)
        elif sample.findings_exhaustive:
            image_negative_total += 1
            image_false_positives += int(any(flags))
            image_missing_decisions += int(not flags)
    covered &= gold.keys()
    missed = sorted(gold.keys() - covered)
    by_label = {}
    for label in sorted(set(gold.values())):
        label_gold = {k for k, v in gold.items() if v == label}
        hit = len(label_gold & covered)
        by_label[label] = {"positive_findings": len(label_gold), "covered": hit,
                           "recall": hit / len(label_gold)}
    marginal = {}
    for detector in selected:
        others: set[tuple[str, str]] = set()
        for other in selected:
            if other != detector:
                others.update(individual[other])
        marginal[detector] = {
            "covered_alone": len(individual[detector]),
            "unique_contribution_in_selected_union": len(individual[detector] - others),
        }
    exhaustive_samples = sum(s.status == "annotated" and s.findings_exhaustive for s in samples.values())
    return {
        "metric": annotations.matching_level,
        "detector_ids": list(selected), "gold_findings": len(gold),
        "covered_findings": len(covered), "finding_recall": len(covered) / len(gold) if gold else None,
        "missed_findings": [{"sample_id": s, "finding_id": f, "label": gold[s, f]} for s, f in missed],
        "samples": len(samples), "unannotated_samples": sum(s.status == "unannotated" for s in samples.values()),
        "exhaustively_annotated_samples": exhaustive_samples,
        "proposals": proposals, "proposals_per_sample": proposals / len(samples),
        "unmatched_proposals": unmatched,
        "false_positive_finding_proposals_on_exhaustive_samples": false_positives if exhaustive_samples else None,
        "false_positive_scope": "Only reviewed unmatched non-image-score proposals on samples exhaustive for the declared ontology",
        "prediction_status_counts": dict(sorted(statuses.items())),
        "per_label": by_label, "per_detector": marginal,
        "image_abnormality": {
            "positive_images": image_positive_total, "positive_images_flagged": image_positive_hits,
            "sensitivity": image_positive_hits / image_positive_total if image_positive_total else None,
            "exhaustive_negative_images": image_negative_total, "false_positive_images": image_false_positives,
            "missing_image_decisions": image_missing_decisions,
            "note": "Separate image-level flags only; missing decisions remain positive misses. Not finding localization.",
        },
    }


class FrozenSelection(_Record):
    schema_version: Literal[1] = 1
    benchmark: Literal["ChestAgentBench"] = "ChestAgentBench"
    benchmark_revision: str
    ontology: str
    matching_policy: str
    matching_level: Literal["finding_identity", "localized_finding"]
    target_recall: float = Field(gt=0, le=1)
    target_met_on_development: bool
    selected_detector_ids: tuple[str, ...]
    selected_spec_hashes: dict[str, str]
    development_case_ids: tuple[str, ...]
    development_patient_ids: tuple[str, ...]
    development_patient_identity_complete: bool
    development_image_hashes: tuple[str, ...]
    annotation_manifest_sha256: str
    prediction_manifest_sha256: str
    development_report: dict[str, Any]
    selection_method: Literal["exact_minimum_cardinality_set_cover"] = "exact_minimum_cardinality_set_cover"
    selection_objective: Literal["requested_coverage", "maximum_achievable_coverage"]
    selection_sha256: str

    @model_validator(mode="after")
    def integrity(self):
        if self.selection_sha256 != _hash(self.model_dump(mode="json", exclude={"selection_sha256"})):
            raise ValueError("Frozen selection hash mismatch")
        if set(self.selected_detector_ids) != self.selected_spec_hashes.keys():
            raise ValueError("Frozen selection detector/spec IDs differ")
        return self


def filtering_report(annotations: AnnotationManifest, candidates: PredictionManifest,
                     detector_ids: tuple[str, ...] | list[str],
                     final_findings: PredictionManifest, *, reasoner_id: str) -> dict[str, Any]:
    """Measure independently reviewed findings before and after reasoning.

    Final reports must be matched against the same gold finding IDs; an MCQ
    choice or model self-assessment is not an annotation. Review remains external.
    """
    candidate_report = coverage_report(annotations, candidates, detector_ids)
    final_report = coverage_report(annotations, final_findings, [reasoner_id])

    def covered(predictions, selected):
        return {(row.sample_id, finding) for row in predictions.predictions
                if row.status == "completed" and row.detector_id in selected
                for proposal in row.proposals for finding in proposal.matched_finding_ids}

    proposed = covered(candidates, set(detector_ids))
    final = covered(final_findings, {reasoner_id})
    retained = proposed & final
    return {
        "candidate_union": candidate_report, "final_findings": final_report,
        "candidate_true_findings": len(proposed), "retained_true_findings": len(retained),
        "true_finding_retention": len(retained) / len(proposed) if proposed else None,
        "lost_true_findings": [{"sample_id": sample, "finding_id": finding} for sample, finding in sorted(proposed - final)],
        "additional_true_findings": [{"sample_id": sample, "finding_id": finding} for sample, finding in sorted(final - proposed)],
        "candidate_annotation_sha256": _hash(candidates), "final_annotation_sha256": _hash(final_findings),
        "gold_annotation_sha256": _hash(annotations),
        "note": "Reviewed before/after finding outcomes; unmatched candidate proposals and final false assertions are separate burdens, not automatically paired suppression events",
    }


def select_detectors(annotations: AnnotationManifest, predictions: PredictionManifest,
                     *, target_recall: float = 1.0, max_detectors: int = 20) -> FrozenSelection:
    """Find the smallest development subset retaining requested coverage.

    If the requested target is unattainable, return the smallest subset retaining
    the full pool's achievable coverage, explicitly marking the target unmet.
    Ties use sorted detector IDs. This is not selection on final evaluation data.
    """
    if annotations.split != "development":
        raise ValueError("Detector selection is allowed only on development annotations")
    if not 0 < target_recall <= 1:
        raise ValueError("target_recall must be in (0, 1]")
    samples, specs, rows = _validate_pair(annotations, predictions)
    if not 1 <= max_detectors <= 20 or len(specs) > max_detectors:
        raise ValueError("Exact selection supports at most 20 candidates; reduce/preregister the candidate pool")
    gold = sorted((s.sample_id, f.finding_id) for s in samples.values()
                  if s.status == "annotated" for f in s.findings)
    if not gold:
        raise ValueError("Selection requires annotated positive findings; no recall denominator exists")
    indices = {key: i for i, key in enumerate(gold)}
    masks: dict[str, int] = {detector: 0 for detector in specs}
    for (sample_id, detector), row in rows.items():
        for proposal in row.proposals:
            for finding_id in proposal.matched_finding_ids:
                masks[detector] |= 1 << indices[sample_id, finding_id]
    full_mask = 0
    for mask in masks.values():
        full_mask |= mask
    requested = int((Decimal(str(target_recall)) * len(gold)).to_integral_value(rounding=ROUND_CEILING))
    achievable = full_mask.bit_count()
    required = min(requested, achievable)
    selected: tuple[str, ...] | None = None
    for size in range(len(specs) + 1):
        for candidate in combinations(sorted(specs), size):
            union = 0
            for detector in candidate:
                union |= masks[detector]
            if union.bit_count() >= required:
                selected = candidate
                break
        if selected is not None:
            break
    assert selected is not None
    report = coverage_report(annotations, predictions, selected)
    report["all_candidate_union"] = coverage_report(annotations, predictions, sorted(specs))
    value = {
        "schema_version": 1, "benchmark": annotations.benchmark,
        "benchmark_revision": annotations.benchmark_revision, "ontology": annotations.ontology,
        "matching_policy": annotations.matching_policy, "matching_level": annotations.matching_level,
        "target_recall": float(target_recall), "target_met_on_development": achievable >= requested,
        "selected_detector_ids": list(selected),
        "selected_spec_hashes": {d: _hash(specs[d]) for d in selected},
        "development_case_ids": sorted({s.case_id for s in samples.values()}),
        "development_patient_ids": sorted({s.patient_id for s in samples.values() if s.patient_id}),
        "development_patient_identity_complete": all(bool(s.patient_id) for s in samples.values()),
        "development_image_hashes": sorted({s.image_sha256 for s in samples.values()}),
        "annotation_manifest_sha256": _hash(annotations), "prediction_manifest_sha256": _hash(predictions),
        "development_report": report, "selection_method": "exact_minimum_cardinality_set_cover",
        "selection_objective": "requested_coverage" if achievable >= requested else "maximum_achievable_coverage",
    }
    value["selection_sha256"] = _hash(value)
    return FrozenSelection.model_validate(value)


def evaluate_selection(selection: FrozenSelection, annotations: AnnotationManifest,
                       predictions: PredictionManifest) -> dict[str, Any]:
    """Evaluate frozen detector identities/operating points on disjoint cases."""
    # Revalidate even when callers mutate nested dictionaries on a frozen model.
    selection = FrozenSelection.model_validate(selection.model_dump(mode="json"))
    if annotations.split != "evaluation":
        raise ValueError("Held-out scoring requires evaluation annotations")
    for field in ("benchmark_revision", "ontology", "matching_policy", "matching_level"):
        if getattr(selection, field) != getattr(annotations, field):
            raise ValueError(f"Frozen selection and evaluation differ in {field}")
    cases = {s.case_id for s in annotations.samples}
    hashes = {s.image_sha256 for s in annotations.samples}
    patients = {s.patient_id for s in annotations.samples if s.patient_id}
    if (cases.intersection(selection.development_case_ids)
            or hashes.intersection(selection.development_image_hashes)
            or patients.intersection(selection.development_patient_ids)):
        raise ValueError("Development/evaluation case, image or known patient overlap")
    _, specs, _ = _validate_pair(annotations, predictions)
    for detector, spec_hash in selection.selected_spec_hashes.items():
        if detector not in specs or _hash(specs[detector]) != spec_hash:
            raise ValueError(f"Frozen detector version/operating point changed: {detector}")
    report = coverage_report(annotations, predictions, selection.selected_detector_ids)
    return {
        "selection_sha256": selection.selection_sha256,
        "annotation_manifest_sha256": _hash(annotations), "prediction_manifest_sha256": _hash(predictions),
        "split": "evaluation", "selection_changed": False,
        "patient_identity_complete": selection.development_patient_identity_complete
        and all(s.patient_id for s in annotations.samples),
        "report": report,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("select", "evaluate"):
        sub = commands.add_parser(command)
        sub.add_argument("--annotations", required=True)
        sub.add_argument("--predictions", required=True)
        sub.add_argument("--out", required=True)
        if command == "select":
            sub.add_argument("--target-recall", type=float, default=1.0)
        else:
            sub.add_argument("--selection", required=True)
    args = parser.parse_args(argv)
    annotations = AnnotationManifest.model_validate_json(Path(args.annotations).read_text(encoding="utf-8"))
    predictions = PredictionManifest.model_validate_json(Path(args.predictions).read_text(encoding="utf-8"))
    if args.command == "select":
        result = select_detectors(annotations, predictions, target_recall=args.target_recall).model_dump(mode="json")
    else:
        selection = FrozenSelection.model_validate_json(Path(args.selection).read_text(encoding="utf-8"))
        result = evaluate_selection(selection, annotations, predictions)
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"output": str(output), "command": args.command}))


if __name__ == "__main__":
    main()
