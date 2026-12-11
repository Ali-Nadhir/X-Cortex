"""Explicit research interventions; production defaults are unchanged."""
from __future__ import annotations

from copy import deepcopy

from ..config import Settings

CONDITIONS = ("baseline", "retrieval_only", "anomaly_only", "full_context")


def configure_condition(settings: Settings, condition: str) -> Settings:
    if condition not in CONDITIONS:
        raise ValueError(f"Unknown experiment condition {condition!r}; expected one of {CONDITIONS}")
    configured = deepcopy(settings)
    if condition in {"baseline", "retrieval_only"}:
        configured.models.detector_backends = []
        configured.models.triage_backend = "none"
        configured.models.segmentation_enabled = False
    if condition in {"baseline", "anomaly_only"}:
        configured.rag.enabled = False
    elif not configured.rag.enabled:
        raise ValueError(f"{condition} requires retrieval enabled in the experiment configuration")
    if condition in {"anomaly_only", "full_context"}:
        if not configured.models.detector_backends and configured.models.triage_backend == "none":
            raise ValueError(f"{condition} requires at least one configured detector")
    return configured


def check_context_condition(result: dict, condition: str) -> None:
    """Reject hidden image/text evidence in ablations, not medical observations."""
    forbidden_tools = {"rag", "retrieval"} if condition in {"baseline", "anomaly_only"} else set()
    for item in result.get("evidence", []):
        tool = item.get("tool", "")
        if tool in forbidden_tools or (condition in {"baseline", "retrieval_only"} and tool not in {"rag", "retrieval"}):
            raise ValueError(f"Unexpected evidence {tool!r} in {condition}")
    for image in result.get("context_manifest", []):
        role = image.get("role")
        if role == "reference" and condition in {"baseline", "anomaly_only"}:
            raise ValueError(f"Unexpected reference image in {condition}")
        if role == "auxiliary" and condition in {"baseline", "retrieval_only"}:
            raise ValueError(f"Unexpected auxiliary image in {condition}")
