from __future__ import annotations

import json
import re


def describe_json_failure(text: str | None) -> str:
    """Explain why `extract_json` found no report, for user-facing diagnostics.

    Distinguishes a truncated generation from malformed or absent JSON so the
    caller can act on it instead of reporting a generic parse failure.
    """
    if not text or not text.strip():
        return "the reasoner returned an empty response"
    stripped = text.strip()
    if "{" not in stripped:
        return "the reasoner returned no JSON object"
    depth = 0
    in_string = False
    escaped = False
    for ch in stripped[stripped.find("{"):]:
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return "the reasoner JSON object is malformed"
    return "the reasoner JSON is truncated before its closing brace; increase models.max_new_tokens"


def extract_json(text: str | None) -> dict | None:
    if not text:
        return None
    t = text.strip()
    if t.startswith("```"):
        t = re.sub(r"^```[A-Za-z0-9_-]*\s*", "", t)
        t = re.sub(r"\s*```$", "", t.strip())
    start = t.find("{")
    if start < 0:
        return None
    depth = 0
    in_string = False
    escaped = False
    for i in range(start, len(t)):
        ch = t[i]
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(t[start : i + 1])
                except json.JSONDecodeError:
                    return None
    return None
