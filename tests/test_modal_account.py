"""Account isolation without reading real credentials or calling Modal."""
from __future__ import annotations

import os
from types import SimpleNamespace

import pytest

from xcortex.cloud import account


def _config(tmp_path):
    file = tmp_path / ".secrets" / "experimental_modal.toml"
    file.parent.mkdir()
    file.write_text("# noncredential fixture")
    return file


def _sdk(name="ali-nadhir1999"):
    class Workspace:
        def __init__(self):
            self.name = name
            self.hydrated = False
        def hydrate(self):
            self.hydrated = True
    instance = Workspace()
    sdk = SimpleNamespace(Workspace=SimpleNamespace(from_context=lambda: instance))
    return sdk, instance


def test_child_environment_removes_all_overrides_and_preserves_parent(tmp_path):
    config = _config(tmp_path)
    parent = {"MODAL_CONFIG_PATH": "production.toml", "MODAL_PROFILE": "mdark8878",
              "MODAL_TOKEN_ID": "fixture-override", "MODAL_TOKEN_SECRET": "fixture-override",
              "MODAL_OAUTH_ACCESS_TOKEN": "fixture-override", "modal_oauth_refresh_token": "fixture-override",
              "MODAL_ENVIRONMENT": "production", "OTHER_SETTING": "preserved"}
    before = parent.copy()
    process_before = dict(os.environ)
    child = account.child_environment(parent, root=tmp_path)
    assert parent == before and dict(os.environ) == process_before
    assert child["MODAL_CONFIG_PATH"] == str(config)
    assert child["MODAL_PROFILE"] == "action-experiment"
    assert child["OTHER_SETTING"] == "preserved"
    assert "MODAL_ENVIRONMENT" not in child
    assert not any(account.is_credential_override(key) for key in child)
    assert child["TEMP"] == str(tmp_path / "temp" / "modal-auth")


def test_research_namespace_is_explicit_and_separate_from_account(tmp_path):
    _config(tmp_path)
    env = account.child_environment({}, root=tmp_path, research_environment=True)
    assert env["MODAL_PROFILE"] == "action-experiment"
    assert env["MODAL_ENVIRONMENT"] == "xcortex-research"


def test_missing_private_config_does_not_fall_back_to_default(tmp_path):
    with pytest.raises(FileNotFoundError):
        account.child_environment({}, root=tmp_path)


@pytest.mark.parametrize("change", [
    {"MODAL_PROFILE": "mdark8878"}, {"MODAL_CONFIG_PATH": "production.toml"},
    {"MODAL_TOKEN_ID": ""}, {"MODAL_OAUTH_ANY_FUTURE_FIELD": "override"},
])
def test_guard_refuses_wrong_account_and_future_oauth_overrides(tmp_path, change):
    config = _config(tmp_path)
    env = account.child_environment({}, root=tmp_path)
    with pytest.raises((RuntimeError, FileNotFoundError)):
        account.require_account_environment({**env, **change}, expected_config=config)


def test_workspace_is_hydrated_and_verified_before_command(tmp_path, monkeypatch):
    config = _config(tmp_path)
    env = account.child_environment({}, root=tmp_path, research_environment=True)
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    for key in list(os.environ):
        if account.is_credential_override(key):
            monkeypatch.delenv(key)
    monkeypatch.setattr(account, "credential_copy", lambda: config)
    sdk, workspace = _sdk()
    calls = []
    def command(arguments):
        assert workspace.hydrated
        calls.append(arguments)
    result = account.verified_modal_command(["volume", "list"], modal_module=sdk, runner=command)
    assert result["workspace"] == "ali-nadhir1999"
    assert calls == [["volume", "list"]]
    wrong_sdk, _ = _sdk("mdark8878")
    with pytest.raises(RuntimeError, match="workspace mismatch"):
        account.verified_modal_command(["run", "fixture.py"], modal_module=wrong_sdk, runner=command)
    assert len(calls) == 1


@pytest.mark.parametrize("arguments", [["token", "new"], ["profile", "activate", "other"],
    ["volume", "list", "--profile", "mdark8878"], ["run", "--env=main", "fixture.py"]])
def test_launcher_cannot_regenerate_tokens_or_override_account(tmp_path, monkeypatch, arguments):
    config = _config(tmp_path)
    env = account.child_environment({}, root=tmp_path, research_environment=True)
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    for key in list(os.environ):
        if account.is_credential_override(key):
            monkeypatch.delenv(key)
    monkeypatch.setattr(account, "credential_copy", lambda: config)
    with pytest.raises(ValueError):
        account.verified_modal_command(arguments, runner=lambda args: pytest.fail("command ran"))
