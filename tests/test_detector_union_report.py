from infra.detector_union_eval import DETECTORS
from infra.detector_union_report import build_summary, render_markdown


def _result():
    cases = [{"id": f"a{index}", "label": "abnormal"} for index in range(3)]
    cases += [{"id": f"n{index}", "label": "normal"} for index in range(3)]
    scores = {detector: {case["id"]: 0.0 for case in cases} for detector in DETECTORS}
    for case in cases[:3]:
        scores["densenet"][case["id"]] = 1.0
    scores["yolo"]["a0"] = 0.5
    records = [{"detector": detector, "case_id": case_id, "score": value}
               for detector, rows in scores.items() for case_id, value in rows.items()]
    return {
        "run_id": "test-run", "cohort_sha256": "abc", "detectors": list(DETECTORS),
        "detector_seconds": {detector: 1.5 for detector in DETECTORS}, "worker_seconds": 10.0,
        "medgemma_executed": False, "medsiglip_executed": False,
        "metrics": {"operating_points": {detector: -2.0 for detector in DETECTORS},
                    "always_on_detectors": []},
        "raw_predictions": records,
    }, {"cases": cases}


def test_summary_reports_zero_normal_full_coverage_union():
    result, manifest = _result()
    summary = build_summary(result, manifest)
    zero = summary["policies"]["zero_normal"]
    assert zero["best_full_coverage"]["detectors"] == ["densenet"]
    assert zero["best_full_coverage"]["abnormal_flagged"] == 3
    assert zero["best_full_coverage"]["normal_flagged"] == 0
    markdown = render_markdown(summary)
    assert "# Detector union: test-run" in markdown
    assert "| zero_normal |" in markdown
    assert "3 abnormal, 3 normal" in markdown
    assert "densenet" in markdown
