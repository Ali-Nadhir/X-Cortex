import hashlib
import json

import pytest

from infra.detector_union_holdout import SEED, checked_holdout_manifest, choose_chestxdet


def test_chestxdet_selection_is_stratified_deterministic_and_disjoint():
    rows = ([{"file_name": f"single-{index}.png", "syms": ["Nodule"]} for index in range(40)]
            + [{"file_name": f"multi-{index}.png", "syms": ["Nodule", "Effusion"]}
               for index in range(40)])
    excluded = {"single-0.png", "multi-0.png"}
    first = choose_chestxdet(rows, excluded)
    second = choose_chestxdet(rows, excluded)
    assert [row["file_name"] for row in first] == [row["file_name"] for row in second]
    assert len(first) == 60
    assert sum(len(row["syms"]) == 1 for row in first) == 30
    assert sum(len(row["syms"]) == 2 for row in first) == 30
    assert not excluded & {row["file_name"] for row in first}


def _cohort(tmp_path):
    cases = []
    for index in range(60):
        cases.append({"id": f"cd-{index:012x}.png", "source": "chestxdet",
                      "original_id": f"new-{index}.png", "label": "abnormal",
                      "gold": ["Nodule"] if index < 30 else ["Nodule", "Effusion"]})
    for source, prefix in (("montgomery", "mg"), ("shenzhen", "sz")):
        for index in range(25):
            cases.append({"id": f"{prefix}-{index:012x}.png", "source": source,
                          "original_id": f"{source}-{index}.png", "label": "normal", "gold": []})
    images = tmp_path / "images"
    images.mkdir()
    for case in cases:
        data = f"pixels:{case['id']}".encode()
        (images / case["id"]).write_bytes(data)
        case["sha256"] = hashlib.sha256(data).hexdigest()
    manifest = {"state": "complete", "selection_seed": SEED, "cases": cases}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    development = {"cases": [{"source": "chestxdet", "original_id": "old.png", "sha256": "old-cd"},
                             {"source": "montgomery", "original_id": "old-mg.png", "sha256": "old-mg"}]}
    montgomery = {"cases": [{"source": "montgomery", "original_id": "binary-mg.png", "sha256": "binary-mg"}]}
    return manifest, development, montgomery


def test_holdout_manifest_checks_counts_images_and_disjointness(tmp_path):
    manifest, development, montgomery = _cohort(tmp_path)
    checked = checked_holdout_manifest(tmp_path, development, montgomery)
    assert len(checked["cases"]) == 110
    manifest["cases"][0]["original_id"] = "old.png"
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="overlap"):
        checked_holdout_manifest(tmp_path, development, montgomery)
