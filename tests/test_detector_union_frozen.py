import pytest

from infra.detector_union_frozen import evaluate_frozen, validate_spec


def _spec():
    return {
        "schema_version": 1, "id": "test", "flag_rule": "score > cut",
        "detectors": {
            "yolo": {"role": "location", "cut": 0.25},
            "densenet": {"role": "coverage", "cut": 1.0},
        },
    }


def _records(box_scores, dense_scores):
    records = []
    for case, boxes in box_scores.items():
        records.append({"detector": "yolo", "case_id": case,
                        "score": max(boxes, default=0.0),
                        "details": {"boxes": [{"score": score} for score in boxes]}})
    records += [{"detector": "densenet", "case_id": case, "score": score}
                for case, score in dense_scores.items()]
    return records


def test_frozen_evaluation_uses_strict_cuts_and_counts_locations():
    truth = {"a": "abnormal", "b": "abnormal", "n": "normal"}
    records = _records({"a": [0.3], "b": [0.25], "n": []}, {"a": 0.0, "b": 2.0, "n": 2.0})
    result = evaluate_frozen(records, truth, _spec())
    assert result["individual"]["yolo"]["abnormal_flagged"] == 1
    assert result["coverage_union"]["abnormal_flagged"] == 1
    assert result["union"]["abnormal_flagged"] == 2
    assert result["union"]["normal_flagged"] == 1
    assert result["locations"]["abnormal_images_with_boxes"] == 1
    assert result["locations"]["normal_images_with_boxes"] == 0
    assert result["locations"]["boxes"] == 1
    assert result["threshold_search_performed"] is False


def test_frozen_evaluation_requires_complete_scores_and_location_details():
    truth = {"a": "abnormal", "n": "normal"}
    records = _records({"a": [0.3], "n": []}, {"a": 2.0, "n": 0.0})
    with pytest.raises(ValueError, match="exactly one"):
        evaluate_frozen(records[:-1], truth, _spec())
    for row in records:
        if row["detector"] == "yolo":
            row["details"] = {}
    with pytest.raises(ValueError, match="location details"):
        evaluate_frozen(records, truth, _spec())


def test_specification_requires_coverage_and_location_roles():
    spec = _spec()
    spec["detectors"]["yolo"]["role"] = "coverage"
    with pytest.raises(ValueError):
        validate_spec(spec)
