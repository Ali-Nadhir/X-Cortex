import json

import pytest

from xcortex.evaluation.chestxdet_pilot import ANSWER_SCHEMA, CONDITIONS, LABELS, build_messages, parse_answer, summarize


def test_conditions_have_same_image_and_allowed_output_vocabulary():
    candidates = [
        {"label": "Effusion", "detector_id": "dense", "score": 0.14, "score_type": "sigmoid", "threshold": 0.1,
         "gold_labels": ["Fracture"]},
        {"label": "Effusion", "detector_id": "biovil", "score": -0.03, "score_type": "cosine_margin", "threshold": -0.05},
    ]
    image_only = build_messages("Q0.png", "image_only")
    detectors = build_messages("Q0.png", "detectors", candidates)
    all_labels = build_messages("Q0.png", "all_labels")
    for arm in detectors, all_labels:
        assert arm[0] == image_only[0]
        assert arm[1]["content"][:-1] == image_only[1]["content"][:-1]
        assert arm[1]["content"][-1]["text"].splitlines()[0] == image_only[1]["content"][-1]["text"].splitlines()[0]
    ledger = json.loads(detectors[1]["content"][-1]["text"].splitlines()[1].split(": ", 1)[1])
    assert [row["label"] for row in ledger] == ["Effusion"]
    assert [source["score"] for source in ledger[0]["sources"]] == [-0.03, 0.14]
    assert "gold_labels" not in json.dumps(ledger)
    assert json.loads(all_labels[1]["content"][-1]["text"].splitlines()[1].split(": ", 1)[1]) == list(LABELS)
    with pytest.raises(ValueError):
        build_messages("Q0.png", "image_only", candidates)


@pytest.mark.parametrize("raw", [
    '{"Effusion": "present", "Effusion": "present"}',
    '{"Effusion": "present", "Effusion": "uncertain"}',
    '{"effusion": "present"}',
    '{"Effusion": "present", "reason": "extra field"}',
    '{"Effusion": "absent"}',
    '{"Effusion": []}',
    '{"Effusion": "present"} trailing text',
    '{"Effusion":',
    '["Effusion"]',
])
def test_parser_rejects_invalid_answers(raw):
    with pytest.raises(ValueError):
        parse_answer(raw)


def test_parser_accepts_empty_object_and_findings_independent_of_candidates():
    assert parse_answer('{}') == {"present": [], "uncertain": []}
    assert parse_answer('{"Nodule":"present","Mass":"uncertain"}') == {
        "present": ["Nodule"], "uncertain": ["Mass"],
    }
    assert set(ANSWER_SCHEMA["properties"]) == set(LABELS)
    assert not ANSWER_SCHEMA.get("required")
    assert ANSWER_SCHEMA["additionalProperties"] is False


def test_scoring_keeps_failed_and_missing_assignments_in_recall_denominator():
    def record(case_id, condition, present=(), uncertain=(), **extra):
        answer = {"present": list(present), "uncertain": list(uncertain)} if present is not None else None
        return {"case_id": case_id, "condition": condition, "answer": answer, **extra}

    cohort = {"a": ["Effusion", "Nodule"], "b": ["Mass"], "c": []}
    summary = summarize([
        record("a", "image_only", ["Effusion", "Fracture"]),
        record("a", "detectors", ["Nodule"], ["Effusion"], candidates=["Effusion", "Fracture"]),
        record("a", "all_labels", ["Effusion", "Nodule"]),
        record("b", "image_only", ["Mass"]),
        record("b", "detectors", None, candidates=["Mass"]),
        record("c", "image_only"),
        record("c", "detectors", ["Fibrosis"], candidates=["Fibrosis"]),
    ], cohort)
    assert set(summary["conditions"]) == set(CONDITIONS)
    assert summary["conditions"]["detectors"]["recall"] == pytest.approx(1 / 3)
    assert summary["conditions"]["detectors"]["precision"] == 0.5
    assert summary["conditions"]["detectors"]["failed"] == 1
    assert summary["conditions"]["all_labels"]["missing"] == 2
    assert summary["empty_annotation_cases"] == 1
    paired = summary["paired"]["detectors_vs_image_only"]
    assert paired["matched_finding_gains"] == 1
    assert paired["matched_finding_losses"] == 2
    assert paired["improved_cases"] == ["a"]
    assert paired["worsened_cases"] == ["c"]
    assert paired["validity_transitions"]["regressed"] == ["b"]
    filtering = summary["detector_candidate_filter"]
    assert filtering["annotated_candidates"] == 2
    assert filtering["uncertain"] == filtering["lost_on_failed_generation"] == 1
    assert filtering["recovered_without_proposal"] == 1
    assert filtering["unmatched_candidates"] == 2
    assert filtering["unmatched_candidates_retained"] == 1
