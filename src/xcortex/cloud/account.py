"""Existing research credentials, isolated per child; no login or token creation."""
from __future__ import annotations

import os
import importlib
from pathlib import Path
from typing import Any, Mapping

RESEARCH_PROFILE = "action-experiment"
EXPECTED_WORKSPACE = "ali-nadhir1999"
RESEARCH_ENVIRONMENT = "xcortex-research"


def project_root() -> Path:
    return Path(__file__).resolve().parents[3]


def credential_copy(root: Path | None = None) -> Path:
    return (root or project_root()) / ".secrets" / "experimental_modal.toml"


def is_credential_override(key: str) -> bool:
    name = key.upper()
    return name in {"MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET"} or name.startswith("MODAL_OAUTH_")


def child_environment(parent: Mapping[str, str] | None = None, *, root: Path | None = None,
                      research_environment: bool = False) -> dict[str, str]:
    """Return a new mapping; never modify the process or global profile."""
    base = (root or project_root()).resolve()
    env = {key: value for key, value in (os.environ if parent is None else parent).items()
           if not is_credential_override(key) and key.upper() not in {
               "MODAL_PROFILE", "MODAL_CONFIG_PATH", "MODAL_ENVIRONMENT"}}
    config = credential_copy(base)
    if not config.is_file():
        raise FileNotFoundError("The ignored project research credential copy is missing")
    scratch = base / "temp" / "modal-auth"
    scratch.mkdir(parents=True, exist_ok=True)
    env.update(MODAL_CONFIG_PATH=str(config), MODAL_PROFILE=RESEARCH_PROFILE)
    if research_environment:
        env["MODAL_ENVIRONMENT"] = RESEARCH_ENVIRONMENT
    for key in ("TMP", "TEMP", "TMPDIR"):
        env[key] = str(scratch)
    source = str(base / "src")
    env["PYTHONPATH"] = source + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    return env


def require_account_environment(environ: Mapping[str, str] | None = None, *,
                                expected_config: Path | None = None) -> None:
    values = os.environ if environ is None else environ
    if values.get("MODAL_PROFILE") != RESEARCH_PROFILE:
        raise RuntimeError("The existing action-experiment research profile must be selected explicitly")
    if any(is_credential_override(key) for key in values):
        raise RuntimeError("Inherited token/OAuth overrides must be removed from the child environment")
    configured = values.get("MODAL_CONFIG_PATH")
    expected = (expected_config or credential_copy()).resolve()
    if not configured or not Path(configured).is_absolute() or Path(configured).resolve() != expected:
        raise RuntimeError("Use the explicit ignored project research credential copy")
    if not expected.is_file():
        raise FileNotFoundError("Project research credential copy is missing")


def verify_workspace(modal_module: Any = None) -> dict:
    """Read account identity before any command that could allocate resources."""
    # The client SDK lives in the user-selected Qwen environment, not necessarily
    # the backend/test interpreter. Import it only for actual account use.
    sdk: Any = modal_module if modal_module is not None else importlib.import_module("modal")
    workspace = sdk.Workspace.from_context()
    workspace.hydrate()
    if workspace.name != EXPECTED_WORKSPACE:
        raise RuntimeError("Modal workspace mismatch; refusing the research command")
    return {"authenticated": True, "profile": RESEARCH_PROFILE, "workspace": workspace.name}


def verified_modal_command(arguments: list[str], *, modal_module=None, runner=None) -> dict:
    """Run CLI code in the same verified child, without changing profile/config."""
    require_account_environment()
    if not arguments or arguments[0] not in {"run", "volume", "environment", "app", "secret", "deploy", "serve"}:
        raise ValueError("Use a research command; login/token/profile mutation commands are not supported")
    if any(arg in {"--profile", "--env", "-e"} or arg.startswith(("--profile=", "--env=")) for arg in arguments):
        raise ValueError("Account and environment overrides are not permitted in research commands")
    if os.environ.get("MODAL_ENVIRONMENT") != RESEARCH_ENVIRONMENT:
        raise RuntimeError("The research environment must be explicit for Modal commands")
    identity = verify_workspace(modal_module)
    if runner is None:
        import runpy
        import sys
        previous = sys.argv
        try:
            sys.argv = ["modal", *arguments]
            runpy.run_module("modal", run_name="__main__")
        finally:
            sys.argv = previous
    else:
        runner(arguments)
    return identity
