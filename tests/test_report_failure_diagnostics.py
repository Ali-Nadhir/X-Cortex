from __future__ import annotations

from xcortex.core.workflow import invalid_json_message
from xcortex.utils.jsonutil import describe_json_failure, extract_json


def test_empty_response_is_distinguished():
    assert describe_json_failure("") == "the reasoner returned an empty response"
    assert describe_json_failure(None) == "the reasoner returned an empty response"


def test_prose_without_json_is_distinguished():
    assert describe_json_failure("I cannot interpret this study.") == "the reasoner returned no JSON object"


def test_truncated_report_is_identified_as_truncation():
    raw = '{"findings": [{"label": "cardiomegaly", "detail": "enlarged'
    assert "truncated" in describe_json_failure(raw)
    assert "max_new_tokens" in describe_json_failure(raw)


def test_malformed_but_closed_object_is_not_called_truncated():
    assert describe_json_failure('{"findings": [1, 2, }') == "the reasoner JSON object is malformed"


def test_failure_message_keeps_contract_and_adds_evidence():
    raw = '{"findings": [{"label": "cardiomegaly"'
    message = invalid_json_message(raw)
    assert "single permitted generation" in message
    assert "no automatic retry was made" in message
    assert "truncated" in message
    assert "Response tail:" in message
    assert "cardiomegaly" in message


def test_excerpt_is_bounded():
    message = invalid_json_message('{"a": "' + "x" * 5000, excerpt_chars=64)
    assert len(message) < 400


def test_valid_report_still_parses():
    assert extract_json('{"findings": []}') == {"findings": []}
