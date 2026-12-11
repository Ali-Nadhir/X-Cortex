import numpy as np
import pytest

from infra.detector_union_eval import DETECTORS
from infra.detector_union_sweep import evaluate_policy, greedy_union, score_separation, thresholds


def _records(scores):
    return [{"detector": detector, "case_id": case, "score": value}
            for detector, rows in scores.items() for case, value in rows.items()]


def test_zero_normal_cuts_strictly_above_highest_normal_score():
    truth = {"a": "abnormal", "b": "abnormal", "n1": "normal", "n2": "normal"}
    scores = {detector: {"a": 0.2, "b": 0.0, "n1": 0.0, "n2": 0.0} for detector in DETECTORS}
    scores["densenet"].update(a=1.0, b=0.9, n1=0.3, n2=0.1)
    cuts = thresholds(_records(scores), truth, "zero_normal", {})
    assert cuts["densenet"] == pytest.approx(0.3)
    assert cuts["yolo"] == pytest.approx(0.0)


def test_policy_zero_normal_has_no_normal_flags_and_reports_perfect_separation():
    truth = {"a": "abnormal", "b": "abnormal", "n1": "normal", "n2": "normal"}
    scores = {detector: {"a": -1.0, "b": -1.0, "n1": -1.0, "n2": -1.0} for detector in DETECTORS}
    scores["densenet"].update(a=1.0, b=1.0, n1=0.0, n2=0.0)
    scores["qfae"].update(a=5.0, b=5.0, n1=1.0, n2=1.0)
    result = evaluate_policy(_records(scores), truth, "zero_normal", {})
    assert result["best_full_coverage"]["detectors"] == ["densenet"]
    assert result["best_full_coverage"]["normal_flagged"] == 0
    assert result["individual"]["qfae"]["normal_flagged"] == 0
    assert result["individual"]["qfae"]["abnormal_flagged"] == 2
    assert score_separation(_records(scores), truth)["qfae"]["auc"] == 1.0


def test_constant_detector_contributes_nothing_under_zero_normal_cut():
    truth = {"a": "abnormal", "b": "abnormal", "n1": "normal", "n2": "normal"}
    scores = {detector: {"a": 0.0, "b": 0.0, "n1": 0.0, "n2": 0.0} for detector in DETECTORS}
    scores["qfae"].update(a=2.0, b=2.0, n1=2.0, n2=2.0)
    result = evaluate_policy(_records(scores), truth, "zero_normal", {})
    assert result["individual"]["qfae"]["abnormal_flagged"] == 0
    assert result["individual"]["qfae"]["normal_flagged"] == 0
    assert score_separation(_records(scores), truth)["qfae"]["auc"] == 0.5


def test_normal_percentile_policy_flags_only_the_top_normal_scores():
    truth = {f"a{index}": "abnormal" for index in range(10)}
    truth.update({f"n{index}": "normal" for index in range(20)})
    scores = {detector: {**{f"a{i}": 0.0 for i in range(10)},
                         **{f"n{i}": float(i) for i in range(20)}} for detector in DETECTORS}
    cuts = thresholds(_records(scores), truth, "normal_95", {})
    assert cuts["yolo"] == pytest.approx(18.05)
    result = evaluate_policy(_records(scores), truth, "normal_95", {})
    assert result["individual"]["yolo"]["normal_flagged"] == 1


def test_fixed_policy_keeps_scores_equal_to_the_cut_unflagged():
    truth = {"a": "abnormal", "n": "normal"}
    scores = {detector: {"a": 0.0, "n": 0.0} for detector in DETECTORS}
    scores["yolo"]["a"] = 0.25
    result = evaluate_policy(_records(scores), truth, "fixed",
                             {detector: 0.25 for detector in DETECTORS})
    assert result["individual"]["yolo"]["abnormal_flagged"] == 0


def test_greedy_union_prefers_equal_gain_with_fewer_normal_flags():
    truth = {"a": "abnormal", "n": "normal"}
    scores = {detector: {"a": 0.0, "n": 0.0} for detector in DETECTORS}
    scores["yolo"].update(a=1.0, n=1.0)
    scores["densenet"].update(a=1.0, n=0.0)
    cuts = {detector: 0.5 for detector in DETECTORS}
    steps = greedy_union(_records(scores), truth, cuts)
    assert steps[0]["added"] == "densenet"
    assert steps[0]["new_abnormal"] == 1
    assert steps[0]["new_normal_flags"] == 0
    assert steps[-1]["abnormal_flagged"] == 1


def test_rank_separation_ignores_raw_score_scale():
    truth = {"a": "abnormal", "b": "abnormal", "n": "normal"}
    scores = {detector: {"a": 0.0, "b": 0.0, "n": 0.0} for detector in DETECTORS}
    scores["densenet"].update(a=1000.0, b=500.0, n=1.0)
    scores["qfae"].update(a=2.0, b=1.0, n=1.0)
    separation = score_separation(_records(scores), truth)
    assert separation["densenet"]["auc"] == 1.0
    assert separation["qfae"]["auc"] == pytest.approx(0.75)
    assert np.isfinite(list(separation.values())[0]["auc"])
