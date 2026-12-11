from __future__ import annotations

import json

import pytest

from xcortex.core.backends.tool_calling import Tool, ToolCallingLoop


def lookup(case_id: str) -> dict:
    return {"case_id": case_id, "finding": "no acute abnormality"}


def tool(name: str = "lookup_case", handler=lookup) -> Tool:
    return Tool(
        name=name,
        description="Look up a reference case by identifier",
        parameters={
            "type": "object",
            "properties": {"case_id": {"type": "string"}},
            "required": ["case_id"],
        },
        handler=handler,
    )


def reply(content: str) -> dict:
    return {"choices": [{"message": {"role": "assistant", "content": content}}]}


def request_call(name: str = "lookup_case", arguments: str = '{"case_id": "123"}') -> dict:
    return {
        "choices": [{
            "message": {
                "role": "assistant",
                "content": None,
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": name, "arguments": arguments},
                }],
            }
        }]
    }


def test_schema_shape():
    schema = tool().schema()
    assert schema["type"] == "function"
    assert schema["function"]["name"] == "lookup_case"
    assert schema["function"]["parameters"]["required"] == ["case_id"]


def test_model_calls_function_then_answers():
    responses = iter([request_call(), reply("The reference case is normal.")])
    payloads = []

    def post(payload):
        payloads.append(payload)
        return next(responses)

    loop = ToolCallingLoop([tool()])
    result = loop.run(post, [{"role": "user", "content": "Review case 123"}])

    assert result["answer"] == "The reference case is normal."
    assert result["calls"] == [{
        "name": "lookup_case",
        "arguments": {"case_id": "123"},
        "result": {"case_id": "123", "finding": "no acute abnormality"},
    }]
    assert payloads[0]["tools"][0]["function"]["name"] == "lookup_case"
    tool_message = result["messages"][-1]
    assert tool_message["role"] == "tool"
    assert tool_message["tool_call_id"] == "call_1"
    assert json.loads(tool_message["content"])["case_id"] == "123"


def test_unknown_function_is_reported_to_the_model():
    responses = iter([request_call(name="not_registered"), reply("I cannot run that.")])
    loop = ToolCallingLoop([tool()])
    result = loop.run(lambda payload: next(responses), [{"role": "user", "content": "go"}])
    assert result["calls"][0]["result"]["error"] == "Unknown function: not_registered"
    assert result["answer"] == "I cannot run that."


def test_handler_exception_is_reported_not_raised():
    def broken(case_id: str):
        raise RuntimeError("index unavailable")

    responses = iter([request_call(), reply("The index is down.")])
    loop = ToolCallingLoop([tool(handler=broken)])
    result = loop.run(lambda payload: next(responses), [{"role": "user", "content": "go"}])
    assert result["calls"][0]["result"]["error"] == "lookup_case failed: index unavailable"
    assert result["answer"] == "The index is down."


def test_invalid_argument_json_is_reported():
    responses = iter([request_call(arguments="{not json"), reply("Bad arguments.")])
    loop = ToolCallingLoop([tool()])
    result = loop.run(lambda payload: next(responses), [{"role": "user", "content": "go"}])
    assert "Invalid JSON arguments" in result["calls"][0]["result"]["error"]


def test_round_limit_is_enforced():
    loop = ToolCallingLoop([tool()], max_rounds=2)
    with pytest.raises(RuntimeError, match="2 rounds"):
        loop.run(lambda payload: request_call(), [{"role": "user", "content": "go"}])


def test_duplicate_tool_names_are_rejected():
    with pytest.raises(ValueError, match="unique"):
        ToolCallingLoop([tool(), tool()])
