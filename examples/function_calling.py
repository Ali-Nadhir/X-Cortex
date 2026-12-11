"""Function calling with an external OpenAI-compatible LLM.

Run without arguments to see the full message flow against a deterministic stub
provider, so no API key is needed:

    python examples/function_calling.py

To use a real provider, set the endpoint, model and key:

    export XCORTEX_API_BASE=https://integrate.api.nvidia.com/v1
    export XCORTEX_API_MODEL=nvidia/nemotron-3.5-super-vl-120b-a12b
    export NVIDIA_API_KEY=...
    python examples/function_calling.py --live
"""
from __future__ import annotations

import argparse
import json
import os

from xcortex.core.backends.tool_calling import Tool, ToolCallingLoop, openai_post

TOOLS = [
    Tool(
        name="lookup_reference_case",
        description="Fetch a reference radiograph case and its report summary",
        parameters={
            "type": "object",
            "properties": {"case_id": {"type": "string", "description": "Case identifier"}},
            "required": ["case_id"],
        },
        handler=lambda case_id: {
            "case_id": case_id,
            "summary": "No acute cardiopulmonary abnormality.",
            "images": [f"references/{case_id}/figure_1.jpg"],
        },
    ),
    Tool(
        name="anomaly_score",
        description="Return the auxiliary anomaly score for an image",
        parameters={
            "type": "object",
            "properties": {"image_path": {"type": "string"}},
            "required": ["image_path"],
        },
        handler=lambda image_path: {"image_path": image_path, "score": 0.21, "calibrated": False},
    ),
]


def stub_provider(payload: dict) -> dict:
    """Deterministic provider used for the offline demonstration."""
    messages = payload["messages"]
    if messages[-1].get("role") == "tool":
        return {"choices": [{"message": {"role": "assistant", "content": (
            "Reference case 16674 shows no acute abnormality and the auxiliary score is low "
            "(0.21, uncalibrated). The query study should still be read on its own images."
        )}}]}
    return {
        "choices": [{
            "message": {
                "role": "assistant",
                "content": None,
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "lookup_reference_case",
                        "arguments": json.dumps({"case_id": "16674"}),
                    },
                }],
            }
        }]
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Use the configured real endpoint")
    args = parser.parse_args()

    if args.live:
        post = openai_post(
            os.environ["XCORTEX_API_BASE"],
            os.environ["NVIDIA_API_KEY"],
            os.environ["XCORTEX_API_MODEL"],
        )
    else:
        post = stub_provider

    loop = ToolCallingLoop(TOOLS, max_rounds=3)
    result = loop.run(post, [{
        "role": "user",
        "content": "Compare my chest radiograph with reference case 16674 before reporting.",
    }])

    print("Functions exposed to the model:", [tool.name for tool in TOOLS])
    for call in result["calls"]:
        print(f"\ncall: {call['name']}({json.dumps(call['arguments'])})")
        print(f"result: {json.dumps(call['result'])}")
    print("\nFinal answer:\n" + result["answer"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
