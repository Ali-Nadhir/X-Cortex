"""Coverage is about matched findings, not MCQ correctness or any anomaly flag."""
from __future__ import annotations

import hashlib
import json

import pytest
from pydantic import ValidationError

from xcortex.evaluation.detector_coverage import (
    AnnotationManifest, DetectorPrediction, FrozenSelection, PredictionManifest,
    Proposal, coverage_report, evaluate_selection, main, select_detectors,
    filtering_report,
)


def _sha(value):
    return hashlib.sha256(value.encode()).hexdigest()


def _sample(sample_id="dev", findings=("f1", "f2", "f3"), **extra):
    return {"sample_id": sample_id, "case_id": f"case-{sample_id}", "study_id": f"study-{sample_id}",
            "image_sha256": _sha(sample_id), "annotation_source": "independent_fixture_annotation",
            "reviewer": "fixture-reviewer", "findings": [{"finding_id": f, "label": f"label-{f}"} for f in findings],
            **extra}


def _annotations(samples=None, **extra):
    return AnnotationManifest.model_validate({
        "benchmark_revision": "fixture-revision", "cohort_id": "fixture-development",
        "split": "development", "ontology": "fixture-ontology-v1", "matching_policy": "fixture-matching-v1",
        "samples": samples if samples is not None else [_sample()], **extra,
    })


def _predictions(annotations, coverage, *, failure=None, extra_proposals=None, flags=None):
    detectors = [{"detector_id": detector, "model_revision": f"fixture-{detector}",
                  "checkpoint_sha256": _sha(detector), "scope": ["chest"],
                  "operating_point": {"threshold": 0.1, "proposal_rule": "fixture"}}
                 for detector in coverage]
    rows = []
    for sample in annotations.samples:
        for detector, covered in coverage.items():
            bad = failure and (sample.sample_id, detector) in failure
            matches = covered.get(sample.sample_id, ()) if isinstance(covered, dict) else covered
            proposals = [] if bad else [{"proposal_id": f"proposal-{f}", "kind": "box",
                                         "matched_finding_ids": [f]} for f in matches]
            if not bad and extra_proposals:
                proposals += extra_proposals.get((sample.sample_id, detector), [])
            rows.append({"sample_id": sample.sample_id, "image_sha256": sample.image_sha256,
                         "detector_id": detector, "status": "failed" if bad else "completed",
                         "matching_reviewer": "fixture-matcher", "proposals": proposals,
                         "abnormality_flag": None if bad or not flags else flags.get((sample.sample_id, detector))})
    return PredictionManifest.model_validate({"cohort_id": annotations.cohort_id,
        "matching_policy": annotations.matching_policy, "detectors": detectors, "predictions": rows})


def test_exact_selection_avoids_greedy_set_cover_trap():
    annotations = _annotations([_sample(findings=tuple(f"f{i}" for i in range(1, 7)))])
    predictions = _predictions(annotations, {"a": ("f1", "f2", "f3", "f4"),
                                           "b": ("f1", "f2", "f5"), "c": ("f3", "f4", "f6")})
    selection = select_detectors(annotations, predictions)
    assert selection.selected_detector_ids == ("b", "c")
    assert selection.target_met_on_development is True
    assert selection.development_report["finding_recall"] == 1
    assert selection.development_report["gold_findings"] == 6


def test_filtering_measures_true_findings_lost_and_new_independent_findings():
    annotations = _annotations([_sample(findings_exhaustive=True)])
    candidates = _predictions(annotations, {"detector": ("f1", "f2")},
        extra_proposals={("dev", "detector"): [{"proposal_id": "spurious", "kind": "finding_label", "label": "false finding"}]})
    final = _predictions(annotations, {"medgemma_final": ("f1", "f3")})
    report = filtering_report(annotations, candidates, ["detector"], final, reasoner_id="medgemma_final")
    assert report["true_finding_retention"] == 0.5
    assert report["lost_true_findings"] == [{"sample_id": "dev", "finding_id": "f2"}]
    assert report["additional_true_findings"] == [{"sample_id": "dev", "finding_id": "f3"}]
    assert report["candidate_union"]["false_positive_finding_proposals_on_exhaustive_samples"] == 1
    assert report["final_findings"]["false_positive_finding_proposals_on_exhaustive_samples"] == 0


def test_failed_predictions_stay_in_gold_denominator_and_unattainable_target_is_explicit():
    annotations = _annotations()
    predictions = _predictions(annotations, {"good": ("f1",), "failed": ("f2", "f3")},
                               failure={("dev", "failed")})
    report = coverage_report(annotations, predictions, ["good", "failed"])
    assert report["finding_recall"] == pytest.approx(1 / 3)
    assert report["prediction_status_counts"]["failed"] == 1
    selection = select_detectors(annotations, predictions)
    assert selection.target_met_on_development is False
    assert selection.selection_objective == "maximum_achievable_coverage"
    assert selection.selected_detector_ids == ("good",)
    assert len(selection.development_report["missed_findings"]) == 2


def test_partial_target_and_ties_are_deterministic():
    annotations = _annotations()
    predictions = _predictions(annotations, {"z": ("f1", "f2"), "a": ("f2", "f3")})
    selection = select_detectors(annotations, predictions, target_recall=0.6)
    assert selection.selected_detector_ids == ("a",)
    assert selection.development_report["covered_findings"] == 2


def test_unannotated_images_do_not_become_negative_findings_or_false_positive_labels():
    annotations = _annotations([_sample(), _sample("unknown", findings=(), status="unannotated")])
    extra = {("unknown", "detector"): [{"proposal_id": "unmatched", "kind": "box"}]}
    predictions = _predictions(annotations, {"detector": {"dev": ("f1", "f2", "f3")}}, extra_proposals=extra)
    report = coverage_report(annotations, predictions, ["detector"])
    assert report["gold_findings"] == 3
    assert report["finding_recall"] == 1
    assert report["unannotated_samples"] == 1
    assert report["unmatched_proposals"] == 1
    assert report["false_positive_finding_proposals_on_exhaustive_samples"] is None
    assert report["image_abnormality"]["exhaustive_negative_images"] == 0


def test_no_gold_means_recall_unavailable_and_no_fitting():
    annotations = _annotations([_sample(findings=(), status="unannotated")])
    predictions = _predictions(annotations, {"detector": ()})
    assert coverage_report(annotations, predictions, ["detector"])["finding_recall"] is None
    with pytest.raises(ValueError, match="no recall denominator"):
        select_detectors(annotations, predictions)


def test_false_positive_proposals_require_exhaustive_annotations_and_are_separate_from_duplicates():
    annotations = _annotations([_sample(findings_exhaustive=True)])
    extra = {("dev", "detector"): [{"proposal_id": "unmatched", "kind": "box"},
            {"proposal_id": "duplicate", "kind": "box", "matched_finding_ids": ["f1"]},
            {"proposal_id": "global", "kind": "image_score"}]}
    predictions = _predictions(annotations, {"detector": ("f1",)}, extra_proposals=extra)
    report = coverage_report(annotations, predictions, ["detector"])
    assert report["covered_findings"] == 1
    assert report["proposals"] == 4
    assert report["unmatched_proposals"] == 2
    assert report["false_positive_finding_proposals_on_exhaustive_samples"] == 1


def test_image_abnormality_is_distinct_from_finding_coverage_and_unknown_is_not_normal():
    annotations = _annotations([_sample(), _sample("normal", findings=(), findings_exhaustive=True)])
    predictions = _predictions(annotations, {"detector": ()},
                               flags={("dev", "detector"): True, ("normal", "detector"): True})
    report = coverage_report(annotations, predictions, ["detector"])
    assert report["finding_recall"] == 0
    assert report["image_abnormality"]["sensitivity"] == 1
    assert report["image_abnormality"]["false_positive_images"] == 1
    assert report["image_abnormality"]["exhaustive_negative_images"] == 1


def test_image_score_cannot_claim_finding_match_and_localized_metric_requires_spatial_proposal():
    with pytest.raises(ValidationError, match="image-level score"):
        Proposal(proposal_id="global", kind="image_score", matched_finding_ids=("f1",))
    annotations = _annotations(matching_level="localized_finding")
    predictions = _predictions(annotations, {"detector": ("f1",)})
    raw = predictions.model_dump(mode="json")
    raw["predictions"][0]["proposals"][0]["kind"] = "finding_label"
    with pytest.raises(ValueError, match="Localization coverage"):
        coverage_report(annotations, PredictionManifest.model_validate(raw), ["detector"])


def test_matrix_missing_duplicate_unknown_and_image_mismatch_are_rejected():
    annotations = _annotations()
    raw = _predictions(annotations, {"detector": ("f1",)}).model_dump(mode="json")
    with pytest.raises(ValueError, match="Prediction matrix incomplete"):
        coverage_report(annotations, PredictionManifest.model_validate({**raw, "predictions": []}), ["detector"])
    with pytest.raises(ValidationError, match="Duplicate detector/sample"):
        PredictionManifest.model_validate({**raw, "predictions": raw["predictions"] * 2})
    raw["predictions"][0]["image_sha256"] = _sha("wrong")
    with pytest.raises(ValueError, match="image hash differs"):
        coverage_report(annotations, PredictionManifest.model_validate(raw), ["detector"])
    raw["predictions"][0]["sample_id"] = "wrong"
    with pytest.raises(ValueError, match="unknown"):
        coverage_report(annotations, PredictionManifest.model_validate(raw), ["detector"])


def test_predictions_require_matching_review_and_failed_rows_cannot_carry_results():
    with pytest.raises(ValidationError, match="matching review"):
        DetectorPrediction(sample_id="dev", image_sha256=_sha("dev"), detector_id="d", status="completed")
    with pytest.raises(ValidationError, match="cannot provide predictions"):
        DetectorPrediction(sample_id="dev", image_sha256=_sha("dev"), detector_id="d",
                           status="failed", abnormality_flag=True)


def test_frozen_selection_evaluation_is_disjoint_and_cannot_reselect_or_change_operating_point():
    dev = _annotations()
    selection = select_detectors(dev, _predictions(dev, {"detector": ("f1", "f2", "f3")}))
    evaluation = _annotations([_sample("heldout")], split="evaluation", cohort_id="fixture-evaluation")
    predictions = _predictions(evaluation, {"detector": ("f1",)})
    result = evaluate_selection(selection, evaluation, predictions)
    assert result["report"]["finding_recall"] == pytest.approx(1 / 3)
    assert result["selection_changed"] is False
    assert result["patient_identity_complete"] is False
    with pytest.raises(ValueError, match="only on development"):
        select_detectors(evaluation, predictions)
    raw = predictions.model_dump(mode="json")
    raw["detectors"][0]["operating_point"]["threshold"] = 0.9
    with pytest.raises(ValueError, match="operating point changed"):
        evaluate_selection(selection, evaluation, PredictionManifest.model_validate(raw))
    overlap = _annotations(split="evaluation")
    with pytest.raises(ValueError, match="overlap"):
        evaluate_selection(selection, overlap, _predictions(overlap, {"detector": ()}))


def test_frozen_selection_hash_rejects_tampering_and_nested_mutation():
    dev = _annotations()
    selection = select_detectors(dev, _predictions(dev, {"detector": ("f1",)}))
    raw = selection.model_dump(mode="json")
    raw["target_recall"] = 0.5
    with pytest.raises(ValidationError, match="hash mismatch"):
        FrozenSelection.model_validate(raw)
    selection.selected_spec_hashes["detector"] = _sha("changed")
    evaluation = _annotations([_sample("eval")], split="evaluation")
    with pytest.raises(ValidationError, match="hash mismatch"):
        evaluate_selection(selection, evaluation, _predictions(evaluation, {"detector": ()}))


def test_cli_writes_selection_and_refuses_overwrite(tmp_path):
    dev = _annotations()
    predictions = _predictions(dev, {"detector": ("f1", "f2", "f3")})
    annotation_path, predictions_path, out = (tmp_path / name for name in ("a.json", "p.json", "selected.json"))
    annotation_path.write_text(dev.model_dump_json(), encoding="utf-8")
    predictions_path.write_text(predictions.model_dump_json(), encoding="utf-8")
    args = ["select", "--annotations", str(annotation_path), "--predictions", str(predictions_path), "--out", str(out)]
    main(args)
    assert json.loads(out.read_text())["selected_detector_ids"] == ["detector"]
    with pytest.raises(FileExistsError):
        main(args)
