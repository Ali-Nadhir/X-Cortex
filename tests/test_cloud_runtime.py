from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from xcortex.cloud.runtime import (
    BIOVIL_FILES, ExperimentRequest, MountPaths, cloud_settings, inspect_uploaded_models,
    load_request, portable_relative, require_research_context, request_inputs,
    volume_path,
)


def job(**updates):
    value = dict(experiment_id="dev-001", questions="cohort/questions.jsonl",
                 answers="private/answers.jsonl", audit="cohort/audit.jsonl",
                 figures_root="figures", condition="full_context")
    value.update(updates)
    return ExperimentRequest.model_validate(value)


def mounts(tmp_path):
    value = MountPaths(tmp_path / "weights", tmp_path / "data", tmp_path / "out")
    value.data.mkdir()
    return value


def test_cloud_requires_named_research_profile_and_environment_without_token_override(tmp_path):
    config = tmp_path / "fixture.toml"
    config.write_text("# test fixture; not a credential")
    configured = {"MODAL_PROFILE": "action-experiment", "MODAL_ENVIRONMENT": "xcortex-research", "MODAL_CONFIG_PATH": str(config)}
    require_research_context(configured, expected_config=config)
    for changed in ({}, {**configured, "MODAL_PROFILE": "personal"},
                    {**configured, "MODAL_ENVIRONMENT": "main"},
                    {**configured, "MODAL_TOKEN_SECRET": "unrelated-override"},
                    {**configured, "MODAL_OAUTH_ACCESS_TOKEN": "unrelated-override"}):
        with pytest.raises(RuntimeError):
            require_research_context(changed, expected_config=config)


@pytest.mark.parametrize("value", ["../private.env", "a/../../b", "/tmp/a", "D:/a", "a\\b",
                                        "a/./b", "~/.modal.toml", "a//b", " a", ""])
def test_volume_paths_reject_traversal_absolute_and_machine_paths(value):
    with pytest.raises(ValueError):
        portable_relative(value)


def test_volume_paths_check_real_uploaded_file_and_symlink_escape(tmp_path):
    storage = tmp_path / "storage"
    storage.mkdir()
    (storage / "input.json").write_text("{}")
    assert volume_path(storage, "input.json") == storage / "input.json"
    with pytest.raises(FileNotFoundError):
        volume_path(storage, "missing.json")
    outside = tmp_path / "outside.json"
    outside.write_text("{}")
    try:
        (storage / "link.json").symlink_to(outside)
    except OSError:
        pytest.skip("Creating symlinks is unavailable for this Windows account")
    with pytest.raises(ValueError, match="escapes"):
        volume_path(storage, "link.json")


@pytest.mark.parametrize("changes", [{"benchmark": "chexbench"}, {"limit": 0}, {"limit": 1001},
                                         {"limit": "2"}, {"condition": "whatever"},
                                         {"experiment_id": "../escape"}, {"unknown": True},
                                         {"detector_backends": ["anomalyclip", "anomalyclip"]}])
def test_job_is_bounded_single_benchmark_and_strict(changes):
    with pytest.raises(ValidationError):
        job(**changes)


def test_request_uses_only_data_volume_inputs_and_output_mount(tmp_path):
    locations = mounts(tmp_path)
    request = job()
    for relative in (request.questions, request.answers, request.audit):
        path = locations.data / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("")
    (locations.data / request.figures_root).mkdir()
    (locations.data / "request.json").write_text(request.model_dump_json())
    assert load_request("request.json", locations) == request
    paths = request_inputs(request, locations)
    assert paths["questions_path"].is_relative_to(locations.data)
    assert paths["answers_path"].is_relative_to(locations.data)
    assert paths["results_path"] == locations.output / "results/dev-001.jsonl"


def test_large_request_is_refused_before_json_loading(tmp_path):
    locations = mounts(tmp_path)
    (locations.data / "request.json").write_text(" " * (64 * 1024 + 1))
    with pytest.raises(ValueError, match="64 KiB"):
        load_request("request.json", locations)


def test_cloud_profile_rebases_persistent_paths_and_forbids_cpu(tmp_path):
    # Windows clients must publish POSIX mount keys to Linux workers.
    assert MountPaths().weights.as_posix() == "/xcortex/weights"
    locations = mounts(tmp_path)
    settings = cloud_settings("configs/modal-chestagentbench.yaml", locations)
    assert settings.paths.weights == str(locations.weights)
    assert settings.paths.db == str(locations.output / "reference-index")
    assert settings.models.anomalyclip_checkpoint == str(locations.weights / "anomalyclip/epoch_15.pth")
    assert settings.models.biovil_checkpoint_dir == str(locations.weights / "biovil_t")
    assert settings.models.local_files_only
    invalid = tmp_path / "cpu.yaml"
    invalid.write_text("models:\n  device: cpu\n")
    with pytest.raises(ValueError, match="CUDA"):
        cloud_settings(invalid, locations)


def test_uploaded_models_need_pinned_manifest_but_baseline_does_not_need_auxiliary(tmp_path, monkeypatch):
    locations = mounts(tmp_path)
    settings = cloud_settings("configs/modal-chestagentbench.yaml", locations)
    monkeypatch.setattr("xcortex.cloud.runtime.inspect_model", lambda path: {"installed": True})
    locations.weights.mkdir()
    manifest_path = locations.weights / "download_manifest.json"
    manifest_path.write_text(json.dumps({"medgemma": {
        "repo_id": "google/medgemma-1.5-4b-it", "revision": "wrong-revision"}}))
    with pytest.raises(FileNotFoundError, match="pinned"):
        inspect_uploaded_models(settings, retrieval=False, anomaly=False)
    manifest_path.write_text(json.dumps({"medgemma": {
        "repo_id": "google/medgemma-1.5-4b-it",
        "revision": "91850547d9f0b2fdd21aa7c5f4f3d1a8a52c243b"}}))
    checks = inspect_uploaded_models(settings, retrieval=False, anomaly=False)
    assert set(checks) == {"medgemma"}


def test_chest_classifier_preflight_does_not_require_anomalyclip(tmp_path, monkeypatch):
    locations = mounts(tmp_path)
    settings = cloud_settings("configs/modal-chestagentbench.yaml", locations)
    settings.models.detector_backends = ["chestxray"]
    monkeypatch.setattr("xcortex.cloud.runtime.inspect_checkpoint", lambda path: {"installed": True})
    checks = inspect_uploaded_models(settings, reasoner=False, retrieval=False, anomaly=True)
    assert set(checks) == {"chestxray"}


def test_three_distinct_detectors_include_biovil_without_changing_request_default():
    assert job().detector_backends == []
    assert job(detector_backends=["anomalyclip", "chestxray", "biovil"]).detector_backends == [
        "anomalyclip", "chestxray", "biovil"]
    with pytest.raises(ValidationError):
        job(detector_backends=["anomalyclip", "chestxray", "biovil", "unknown"])


def _biovil_bundle(settings):
    directory = Path(settings.models.biovil_checkpoint_dir)
    directory.mkdir(parents=True)
    for index, name in enumerate(BIOVIL_FILES):
        (directory / name).write_bytes(b"x" * (index + 1))
    return directory


def test_biovil_preflight_counts_offline_files_without_loading_models(tmp_path):
    locations = mounts(tmp_path)
    settings = cloud_settings("configs/modal-chestagentbench.yaml", locations)
    settings.models.detector_backends = ["biovil"]
    _biovil_bundle(settings)
    checks = inspect_uploaded_models(settings, reasoner=False, retrieval=False)
    assert set(checks) == {"biovil"}
    assert checks["biovil"]["installed"]
    assert checks["biovil"]["files"] == 6
    assert checks["biovil"]["total_bytes"] == sum(range(1, 7))
    assert set(checks["biovil"]["file_bytes"]) == set(BIOVIL_FILES)
    assert checks["biovil"]["missing_or_empty"] == []


@pytest.mark.parametrize("filename", BIOVIL_FILES)
def test_biovil_preflight_requires_every_local_bundle_file(tmp_path, filename):
    locations = mounts(tmp_path)
    settings = cloud_settings("configs/modal-chestagentbench.yaml", locations)
    settings.models.detector_backends = ["biovil"]
    directory = _biovil_bundle(settings)
    (directory / filename).unlink()
    with pytest.raises(FileNotFoundError, match=filename):
        inspect_uploaded_models(settings, reasoner=False, retrieval=False)
    # Disabled detector preflight remains independent of auxiliary files.
    assert inspect_uploaded_models(settings, reasoner=False, retrieval=False, anomaly=False) == {}


def test_biovil_preflight_rejects_empty_or_escaped_bundle_files(tmp_path):
    locations = mounts(tmp_path)
    settings = cloud_settings("configs/modal-chestagentbench.yaml", locations)
    settings.models.detector_backends = ["biovil"]
    directory = _biovil_bundle(settings)
    filename = BIOVIL_FILES[0]
    (directory / filename).write_bytes(b"")
    with pytest.raises(FileNotFoundError, match=filename):
        inspect_uploaded_models(settings, reasoner=False, retrieval=False)
    outside = tmp_path / "outside.pt"
    outside.write_bytes(b"x")
    (directory / filename).unlink()
    try:
        (directory / filename).symlink_to(outside)
    except OSError:
        pytest.skip("Creating symlinks is unavailable for this Windows account")
    with pytest.raises(FileNotFoundError, match=filename):
        inspect_uploaded_models(settings, reasoner=False, retrieval=False)
