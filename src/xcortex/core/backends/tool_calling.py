"""Provider-agnostic function calling for OpenAI-compatible chat endpoints.

The clinical pipeline keeps its fixed workflow. This module is for integrations
that want the model itself to decide when to call a function: describe Python
callables as JSON-schema tools, let the provider request them, execute them
locally, and feed the results back until the model answers.

No provider SDK is required. Inject any callable that accepts a chat-completion
payload and returns the decoded JSON response; `openai_post` builds one for an
OpenAI-compatible endpoint.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from typing import Any, Callable

import httpx


@dataclass(frozen=True)
class Tool:
    """A Python callable exposed to the model as a function."""

    name: str
    description: str
    parameters: dict
    handler: Callable[..., Any]

    def schema(self) -> dict:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters or {"type": "object", "properties": {}},
            },
        }


def openai_post(base_url: str, api_key: str, model: str, *, timeout: float = 120.0) -> Callable[[dict], dict]:
    """Return a request callable for an OpenAI-compatible chat endpoint."""

    def post(payload: dict) -> dict:
        body = {"model": model, "stream": False, **payload}
        response = httpx.post(
            f"{base_url.rstrip('/')}/chat/completions",
            headers={"Authorization": f"Bearer {api_key}"},
            json=body,
            timeout=timeout,
        )
        response.raise_for_status()
        return response.json()

    return post


class ToolCallingLoop:
    """Bounded model-driven tool execution."""

    def __init__(self, tools: list[Tool], *, max_rounds: int = 4):
        if max_rounds < 1:
            raise ValueError("max_rounds must be positive")
        self._tools = {tool.name: tool for tool in tools}
        if len(self._tools) != len(tools):
            raise ValueError("Tool names must be unique")
        self.max_rounds = max_rounds

    @property
    def schemas(self) -> list[dict]:
        return [tool.schema() for tool in self._tools.values()]

    def run(self, post: Callable[[dict], dict], messages: list[dict]) -> dict:
        history = [dict(message) for message in messages]
        calls: list[dict] = []
        for _ in range(self.max_rounds):
            response = post({"messages": history, "tools": self.schemas, "tool_choice": "auto"})
            message = response["choices"][0]["message"]
            requested = message.get("tool_calls") or []
            if not requested:
                return {
                    "answer": message.get("content") or "",
                    "messages": history,
                    "calls": calls,
                    "rounds": len(calls),
                }
            history.append(message)
            for call in requested:
                name = call.get("function", {}).get("name", "")
                raw = call.get("function", {}).get("arguments") or "{}"
                try:
                    arguments = json.loads(raw)
                except json.JSONDecodeError:
                    arguments = {}
                    result: Any = {"error": f"Invalid JSON arguments: {raw[:200]}"}
                else:
                    result = self._execute(name, arguments)
                calls.append({"name": name, "arguments": arguments, "result": result})
                history.append({
                    "role": "tool",
                    "tool_call_id": call.get("id", ""),
                    "content": json.dumps(result, default=str),
                })
        raise RuntimeError(f"Function calling did not finish within {self.max_rounds} rounds")

    def _execute(self, name: str, arguments: dict) -> Any:
        tool = self._tools.get(name)
        if tool is None:
            return {"error": f"Unknown function: {name}"}
        if not isinstance(arguments, dict):
            return {"error": "Function arguments must be a JSON object"}
        try:
            return tool.handler(**arguments)
        except TypeError as exc:
            return {"error": f"Invalid arguments for {name}: {exc}"}
        except Exception as exc:  # a tool failure is reported to the model, never hidden
            return {"error": f"{name} failed: {exc}"}
