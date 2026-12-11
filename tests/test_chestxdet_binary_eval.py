from pathlib import Path

import pytest

from infra.chestxdet_binary_eval import CONDITIONS, build_messages, paired_results, parse_answer


def test_binary_prompt_keeps_the_question_and_first_image_fixed():
    original = Path("Q0.png")
    marked = Path("Q1.png")
    ledger = {"candidates": [{"proposals": [
        {"detector_id": "VinDr YOLO", "mark_text": "B01 Effusion", "score": .93},
    ]}]}
    messages = [build_messages(original), build_messages(original, original),
                build_messages(original, marked, ledger)]
    assert all(messages[0][0] == run[0] for run in messages)
    contents = [run[1]["content"] for run in messages]
    assert all(contents[0][-1] == items[-1] for items in contents)
    image_paths = [[part["path"] for part in items if part["type"] == "image"] for items in contents]
    assert image_paths == [["Q0.png"], ["Q0.png", "Q0.png"], ["Q0.png", "Q1.png"]]
    assert contents[1][2] == contents[2][2]
    assert contents[2][-2]["text"] == "Detector hints for a second look:\nVinDr YOLO: B01 Effusion"


@pytest.mark.parametrize("status", ["normal", "abnormal"])
def test_parse_answer_accepts_only_a_binary_status(status):
    assert parse_answer('{"status": "' + status + '"}') == status


@pytest.mark.parametrize("answer", [
    '{"status":"Normal"}', '{"status":"Effusion"}', '{"finding":"normal"}', '["normal"]',
    '{"status":"normal","status":"abnormal"}', '{"status":"normal","diagnosis":"Effusion"}',
])
def test_parse_answer_rejects_other_outputs(answer):
    with pytest.raises(ValueError):
        parse_answer(answer)


@pytest.fixture
def binary_records():
    gold = {"p1": "abnormal", "p2": "abnormal", "n1": "normal", "n2": "normal"}
    by_condition = [
        ("normal", "abnormal", "normal", "normal"),
        ("normal", "abnormal", "normal", None),
        ("abnormal", None, "abnormal", "normal"),
    ]
    records = [{"case_id": case, "condition": condition, "answer": answer}
               for condition, answers in zip(CONDITIONS, by_condition, strict=True)
               for case, answer in zip(gold, answers, strict=True)]
    return records, gold


def test_binary_scores_keep_invalids_out_of_correct_counts(binary_records):
    records, gold = binary_records
    results = paired_results(records, gold)
    image, duplicate, detector = (results["conditions"][condition] for condition in CONDITIONS)
    assert (image["true_positive"], image["true_negative"], image["false_negative"]) == (1, 2, 1)
    assert (duplicate["true_negative"], duplicate["invalid_normal"], duplicate["specificity"]) == (1, 1, .5)
    assert (detector["true_positive"], detector["false_negative"], detector["invalid_abnormal"]) == (1, 0, 1)
    assert (detector["true_negative"], detector["false_positive"], detector["invalid_normal"]) == (1, 1, 0)
    assert (detector["sensitivity"], detector["specificity"], detector["valid"]) == (.5, .5, 3)
    assert detector["invalid_cases"] == ["p2"] and detector["false_alarm_cases"] == ["n1"]
    assert results["comparisons"]["detector_evidence_vs_image_only"] == {
        "abnormal": {"gained_cases": ["p1"], "lost_cases": ["p2"]},
        "normal": {"gained_cases": [], "lost_cases": ["n1"]},
    }


@pytest.mark.parametrize("defect", ["missing", "duplicate", "unverified_gold"])
def test_binary_scores_require_paired_results_and_known_statuses(binary_records, defect):
    records, gold = binary_records
    if defect == "missing":
        records.pop()
    elif defect == "duplicate":
        records.append(records[0])
    else:
        gold["n1"] = ""
    with pytest.raises(ValueError):
        paired_results(records, gold)
