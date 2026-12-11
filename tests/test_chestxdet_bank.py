from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import pytest


@pytest.fixture
def module():
    spec = importlib.util.spec_from_file_location("chestxdet_bank", Path("infra/chestxdet_bank.py"))
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def _data(module):
    annotations = [{"file_name": "1.png", "syms": ["Effusion"]},
                   {"file_name": "2.png", "syms": []},
                   {"file_name": "3.png", "syms": ["Mass"]}]
    files = [{"path": f"{module.REMOTE_ROOT}/train/{i}.png", "sha256": hashlib.sha256(str(i).encode()).hexdigest()}
             for i in (1, 2, 3)]
    files.append({"path": f"{module.REMOTE_ROOT}/test/4.png", "sha256": hashlib.sha256(b"test").hexdigest()})
    return annotations, {"revision": module.REVISION, "remote_root": module.REMOTE_ROOT, "files": files}


def test_known_names_are_reference_text_and_empty_annotations_stay_unknown(module):
    annotations, acquisition = _data(module)
    rows, audit = module.build_bank(annotations, acquisition)
    assert len(rows) == 3 and audit["role"] == "retrieval_only"
    assert "Effusion" in rows[0]["reference"]
    assert json.loads(rows[0]["findings_json"]) == ["Effusion"]
    assert rows[1]["label"] == "unspecified" and "not a confirmed normal" in rows[1]["reference"]
    assert all(row["patient_id"] == "" for row in rows)
    assert len({row["study_id"] for row in rows}) == 3
    assert all(row["identity_kind"] == "image_proxy_not_clinical_study" for row in rows)
    assert not audit["embedding_index_built"] and audit["status"] == "provisional_bank_plan"
    assert audit["annotated_positive_references"] == 2
    assert audit["unspecified_references"] == 1
    assert audit["reference_label_counts"]["Effusion"] == 1


def test_dev_and_test_file_duplicates_are_excluded(module):
    annotations, acquisition = _data(module)
    acquisition["files"][-1]["sha256"] = acquisition["files"][2]["sha256"]
    rows, audit = module.build_bank(annotations, acquisition, excluded_image_ids=["train/1.png"], exclusions_supplied=True)
    assert [row["image_id"] for row in rows] == ["2.png"]
    assert audit["excluded"]["development_or_same_file"] == 1
    assert audit["excluded"]["heldout_same_file"] == 1
    assert audit["status"] == "development_excluded_manifest"


def test_conflicting_duplicate_training_labels_are_not_merged_into_truth(module):
    annotations, acquisition = _data(module)
    acquisition["files"][2]["sha256"] = acquisition["files"][0]["sha256"]
    rows, audit = module.build_bank(annotations, acquisition)
    assert [row["image_id"] for row in rows] == ["2.png"]
    assert audit["excluded"]["conflicting_duplicate_labels"] == 2


def test_development_file_hash_also_excludes_duplicate_training_image(module):
    annotations, acquisition = _data(module)
    annotations[2]["syms"] = ["Effusion"]
    acquisition["files"][2]["sha256"] = acquisition["files"][0]["sha256"]
    rows, audit = module.build_bank(annotations, acquisition, excluded_image_ids=["1.png"], exclusions_supplied=True)
    assert [row["image_id"] for row in rows] == ["2.png"]
    assert audit["excluded"]["development_or_same_file"] == 2


def test_unknown_dev_id_and_wrong_release_are_rejected(module):
    annotations, acquisition = _data(module)
    with pytest.raises(ValueError, match="Unknown development"):
        module.build_bank(annotations, acquisition, excluded_image_ids=["999.png"])
    acquisition["revision"] = "wrong"
    with pytest.raises(ValueError, match="pinned"):
        module.build_bank(annotations, acquisition)
