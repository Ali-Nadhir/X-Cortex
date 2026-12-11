"""Protect geometry and annotation handling in the spatial benchmark."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from infra.chestxdet_spatial_eval import build_messages, paired_results, parse_answer, score_regions, spatial_totals


def test_geometry_and_name_are_scored_separately():
    annotation = {"syms": ["Effusion"], "boxes": [[2, 2, 6, 6]],
                  "polygons": [[[2, 2], [5, 2], [5, 5], [2, 5]]]}
    box = SimpleNamespace(box_xyxy_norm=(.2, .2, .6, .6), label="Pleural effusion")
    mask = np.zeros((10, 10), dtype=bool)
    mask[2:6, 2:6] = True
    heatmap = np.zeros((10, 10))
    heatmap[3, 3] = 1
    score = score_regions("1.png", annotation, (10, 10), [box], [SimpleNamespace(mask=mask)], heatmap)
    result = spatial_totals([score])
    assert result["box_iou_at_least_half"] == result["named_box_iou_at_least_half"] == 1
    assert result["box_as_mask_iou_at_least_half"] == result["medsam_mask_iou_at_least_half"] == 1
    assert result["qfae_peak_inside_polygons"] == 1
    box.label = "Nodule/Mass"
    result = spatial_totals([score_regions("1.png", annotation, (10, 10), [box], [], np.zeros_like(heatmap))])
    assert result["box_iou_at_least_half"] == 1 and result["named_box_iou_at_least_half"] == 0
    assert result["qfae_peak_inside_polygons"] == 0


def test_prompt_keeps_query_first_and_refuses_more_than_one_answer():
    assert parse_answer('{"finding":"Effusion"}') == "Effusion"
    with pytest.raises(ValueError):
        parse_answer('{"finding":"Effusion","finding":"Mass"}')
    ledger = {"candidates": [{"proposals": [
        {"detector_id": "VinDr YOLO", "mark_text": "B01 Effusion", "score": .93,
         "box_xyxy_norm": [.1, .2, .3, .4]},
        {"detector_id": "MedSAM", "mark_id": "M01", "parent_mark_id": "B01", "label": "Effusion"},
        {"detector_id": "QFAE", "mark_text": "H01 Abnormal area"},
        {"detector_id": "DenseNet", "label": "Mass", "threshold": .71},
    ]}]}
    baseline_messages = build_messages(Path("Q0.png"))
    assisted_messages = build_messages(Path("Q0.png"), Path("Q1.png"), ledger)
    baseline = baseline_messages[1]["content"]
    assisted = assisted_messages[1]["content"]
    assert baseline_messages[0] == assisted_messages[0]
    assert "Form your own impression" in assisted_messages[0]["content"]
    assert baseline[-1] == assisted[-1]
    assert [p["path"] for p in baseline if p["type"] == "image"] == ["Q0.png"]
    assert [p["path"] for p in assisted if p["type"] == "image"] == ["Q0.png", "Q1.png"]
    assert assisted[-2]["text"] == (
        "Hints for a second look:\nVinDr YOLO: B01 Effusion\nMedSAM: M01 traces B01"
        "\nQFAE: H01 Abnormal area\nDenseNet: Mass"
    )


@pytest.fixture
def paired_cases():
    gold = {"1.png": ["Mass", "Effusion"], "2.png": ["Nodule"], "3.png": []}
    answers_by_condition = {
        "image_only": ["Nodule", "Nodule", "No abnormality identified"],
        "boxes_and_named": ["Mass", "Nodule", "Effusion"],
        "detector_evidence": ["Effusion", None, "No abnormality identified"],
    }
    rows = [{"case_id": case_id, "condition": condition, "answer": answer}
            for condition, answers in answers_by_condition.items()
            for case_id, answer in zip(gold, answers, strict=True)]
    return rows, gold


def test_paired_result_compares_all_arms_on_the_same_annotated_cases(paired_cases):
    rows, gold = paired_cases
    result = paired_results(rows, gold)
    assert result["unannotated_cases"] == ["3.png"]
    assert result["conditions"] == {
        "image_only": {"match": 1, "scorable": 2, "single_label_match": 1, "single_label_total": 1, "valid": 3},
        "boxes_and_named": {"match": 2, "scorable": 2, "single_label_match": 1, "single_label_total": 1, "valid": 3},
        "detector_evidence": {"match": 1, "scorable": 2, "single_label_match": 0, "single_label_total": 1, "valid": 2},
    }
    expected = {
        "boxes_and_named_vs_image_only": (["1.png"], []),
        "detector_evidence_vs_image_only": (["1.png"], ["2.png"]),
        "detector_evidence_vs_boxes_and_named": ([], ["2.png"]),
    }
    assert set(result["comparisons"]) == set(expected)
    for contrast, (gained, lost) in expected.items():
        assert result["comparisons"][contrast]["gained_cases"] == gained
        assert result["comparisons"][contrast]["lost_cases"] == lost
    assert result["gained_cases"] == ["1.png"] and result["lost_cases"] == ["2.png"]


@pytest.mark.parametrize("defect", ["missing_boxes_arm", "duplicate_answer"])
def test_paired_result_rejects_incomplete_or_duplicate_rows(paired_cases, defect):
    rows, gold = paired_cases
    if defect == "missing_boxes_arm":
        rows = [row for row in rows if row["condition"] != "boxes_and_named"]
    else:
        rows = [*rows, rows[0]]
    with pytest.raises(ValueError, match="exactly one result per condition"):
        paired_results(rows, gold)
