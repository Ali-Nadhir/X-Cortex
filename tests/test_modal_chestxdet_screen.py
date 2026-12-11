from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest


@pytest.fixture
def module():
    spec = importlib.util.spec_from_file_location("chestxdet_screen", Path("infra/modal_chestxdet_screen.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_development_is_seeded_covers_ontology_and_does_not_mutate_rows(module):
    rows = [{"file_name": f"{i}.png", "syms": [label]} for i, label in enumerate(module.LABELS)]
    rows.extend({"file_name": f"{i}.png", "syms": []} for i in range(13, 30))
    result = module.select_development(rows)
    assert result == module.select_development(rows)
    assert len(result) == len({row["image_id"] for row in result}) == 20
    assert set().union(*(set(row["gold_labels"]) for row in result)) == set(module.LABELS)
    assert all("gold_labels" not in row for row in rows)


@pytest.mark.parametrize("rows", [
    [{"file_name": "../1.png", "syms": ["Mass"]}],
    [{"file_name": "1.png", "syms": ["Invalid"]}],
    [{"file_name": "1.png", "syms": ["Mass"]}] * 2,
])
def test_invalid_training_rows_fail_before_selection(module, rows):
    with pytest.raises(ValueError, match="Invalid"):
        module.select_development(rows)


def test_development_coverage_cannot_be_silently_incomplete(module):
    with pytest.raises(ValueError, match="cover"):
        module.select_development([{"file_name": "1.png", "syms": ["Mass"]}])
    with pytest.raises(ValueError, match="limited"):
        module.select_development([], count=21)


def test_union_recall_counts_image_label_pairs_and_exposes_misses(module):
    samples = [{"image_id": "1.png", "gold_labels": ["Mass", "Nodule"]},
               {"image_id": "2.png", "gold_labels": ["Effusion"]},
               {"image_id": "3.png", "gold_labels": []}]
    predictions = {"a": {"1.png": ["Mass"], "2.png": [], "3.png": ["Mass"]},
                   "b": {"1.png": ["Nodule"], "2.png": ["Effusion", "Mass"], "3.png": []}}
    report = module.coverage_report(samples, predictions)
    union = report["groups"]["union"]
    assert union["known_positive_covered"] == union["known_positive_total"] == 3
    assert union["recall"] == 1 and union["target_met_on_development"]
    assert union["unmatched_annotation_candidates"] == 2
    assert union["mean_candidates_per_image"] == 5 / 3
    assert report["groups"]["a"]["misses"] == [
        {"image_id": "1.png", "missed_labels": ["Nodule"]},
        {"image_id": "2.png", "missed_labels": ["Effusion"]}]
    assert not report["heldout_result"]


def test_all_labels_on_every_image_cannot_establish_target(module):
    samples = [{"image_id": "1.png", "gold_labels": ["Mass"]}]
    result = module.coverage_report(samples, {"all": {"1.png": list(module.LABELS)}})["groups"]["union"]
    assert result["recall"] == 1
    assert result["degenerate_all_labels_on_every_image"]
    assert not result["target_met_on_development"]


@pytest.mark.parametrize("samples,predictions", [
    ([], {}),
    ([{"image_id": "1.png", "gold_labels": ["Mass"]}], {"a": {}}),
    ([{"image_id": "1.png", "gold_labels": ["Mass"]}], {"a": {"1.png": ["Pneumonia"]}}),
    ([{"image_id": "1.png", "gold_labels": ["Invalid"]}], {"a": {"1.png": []}}),
])
def test_invalid_coverage_inputs_are_rejected(module, samples, predictions):
    with pytest.raises(ValueError):
        module.coverage_report(samples, predictions)


def test_plan_is_bounded_detector_only_and_public_pinned(module):
    plan = module.acquisition_plan()
    assert plan["medsiglip_role"] == "retrieval_only" and not plan["reasoner_inference"]
    assert plan["development_count"] == 20
    assert all(value > 0 for value in plan["xrv_threshold_multipliers"])
    assert all(item["url"].startswith("https://") for item in plan["assets"])
    assert len(plan["source_sha256"]) == 64
    assert not any("medsiglip" in item["name"].lower() for item in plan["assets"])
