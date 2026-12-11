import pytest

from infra.detector_union_eval import DETECTORS, OPERATING_POINTS, evaluate_union


def test_union_requires_every_detector_and_image():
    truth = {"a": "abnormal", "n": "normal"}
    records = [{"detector": detector, "case_id": case, "score": 0.0}
               for detector in DETECTORS for case in truth]
    with pytest.raises(ValueError):
        evaluate_union(records[:-1], truth)


def test_union_finds_full_coverage_without_hiding_false_alarms():
    truth = {"a": "abnormal", "b": "abnormal", "n": "normal"}
    scores = {detector: {"a": -1.0, "b": -1.0, "n": -1.0} for detector in DETECTORS}
    scores["yolo"].update(a=0.3, b=0.0, n=0.0)
    scores["densenet"].update(a=0.0, b=1.2, n=0.0)
    scores["qfae"].update(a=1.0, b=1.0, n=1.0)
    records = [{"detector": detector, "case_id": case, "score": value}
               for detector, rows in scores.items() for case, value in rows.items()]
    result = evaluate_union(records, truth)
    assert result["always_on_detectors"] == ["qfae"]
    assert result["individual"]["yolo"]["recall"] == 0.5
    assert set(result["best_full_coverage"]["detectors"]) == {"densenet", "yolo"}
    assert result["best_full_coverage"]["normal_flagged"] == 0
    assert len(result["subsets"]) == 63
    assert all(row["normal_flagged"] == 1 for row in result["subsets"] if "qfae" in row["detectors"])


def test_best_recall_reports_misses_when_no_union_is_complete():
    truth = {"a": "abnormal", "n": "normal"}
    records = [{"detector": detector, "case_id": case,
                "score": OPERATING_POINTS[detector] - 1 if detector != "biovil" else -1}
               for detector in DETECTORS for case in truth]
    result = evaluate_union(records, truth)
    assert result["best_full_coverage"] is None
    assert result["best_recall"]["abnormal_flagged"] == 0
    assert result["best_recall"]["missed_abnormal"] == ["a"]
