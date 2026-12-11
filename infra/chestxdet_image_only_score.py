"""Score the saved image-only classifier runs against pinned ChestX-Det labels.

Run from the repository with python -m infra.chestxdet_image_only_score.
This reads the completed screening cache and the existing acquisition ledger.
"""
from __future__ import annotations

import argparse
import hashlib
from itertools import product
import json
import math
from pathlib import Path

from .modal_chestxdet_screen import LABELS, coverage_report, select_development


DETECTORS = ("densenet121-res224-all", "resnet50-res512-all")
MULTIPLIERS = (1.0, 0.5, 0.25)


def file_hash(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def score(screen: dict, acquisition: dict, annotation_bytes: bytes) -> dict:
    dataset = acquisition["remote_root"]
    if screen["state"] != "complete" or dataset != screen["plan"]["dataset"]:
        raise ValueError("Expected the completed screen for the acquired dataset")
    reference = next(row for row in acquisition["source_metadata"] if row["name"] == "ChestX_Det_train.json")
    if len(annotation_bytes) != reference["bytes"] or file_hash(annotation_bytes) != reference["sha256"]:
        raise ValueError("Training annotations differ from the verified source")
    annotations = json.loads(annotation_bytes)
    samples = select_development(annotations)
    if samples != screen["development"]:
        raise ValueError("Saved detector results use a different cohort or annotation set")
    case_ids = {row["image_id"] for row in samples}
    full_gold = {row["file_name"]: row for row in annotations if row["file_name"] in case_ids}
    train_prefix = f"{dataset}/train/"
    hashes = {row["path"].removeprefix(train_prefix): row["sha256"] for row in acquisition["files"]
              if row["path"].startswith(train_prefix)}
    case_hashes = {name: hashes[name] for name in sorted(case_ids)}
    if len(set(case_hashes.values())) != len(case_ids):
        raise ValueError("Duplicate image bytes in the development cohort")

    rows = {name: {} for name in DETECTORS}
    for row in screen["raw_predictions"]:
        model, case = row["model_id"], row["image_id"]
        if model not in rows:
            continue
        if case not in case_hashes or case in rows[model] or case_hashes[case] != row["input_sha256"]:
            raise ValueError("Duplicate, unexpected or mismatched detector input")
        if row.get("score_type") != "raw_sigmoid_score":
            raise ValueError("Expected the image classifier's sigmoid scores")
        rows[model][case] = row["scores"]
    if any(set(model_rows) != case_ids for model_rows in rows.values()):
        raise ValueError("Each detector must have predictions for every image")

    proposals: dict[str, dict[str, list[str]]] = {}
    vocabularies = {}
    for detector, model_rows in rows.items():
        cutoffs = screen["operating_points"][f"{detector}:official_x1"]
        if not set(cutoffs) <= set(LABELS) or any(not math.isfinite(v) or not 0 < v <= 1 for v in cutoffs.values()):
            raise ValueError("Invalid detector cutoffs")
        vocabularies[detector] = sorted(cutoffs)
        for scores in model_rows.values():
            if set(scores) != set(cutoffs) or any(not math.isfinite(v) or not 0 <= v <= 1 for v in scores.values()):
                raise ValueError("Invalid classifier score or vocabulary")
        for multiplier in MULTIPLIERS:
            key = f"{detector}:official_x{multiplier:g}"
            proposals[key] = {case: sorted(label for label, value in scores.items() if value >= cutoffs[label] * multiplier)
                              for case, scores in model_rows.items()}

    individual = {key: coverage_report(samples, {key: guesses})["groups"][key] for key, guesses in proposals.items()}
    families = [[key for key in proposals if key.startswith(detector + ":")] for detector in DETECTORS]
    teams = {" | ".join(keys): coverage_report(samples, {key: proposals[key] for key in keys})["groups"]["union"]
             for keys in product(*families)}
    best_single = min(individual, key=lambda key: (-individual[key]["known_positive_covered"], individual[key]["mean_candidates_per_image"]))
    best_team = min(teams, key=lambda key: (-teams[key]["known_positive_covered"], teams[key]["mean_candidates_per_image"]))
    published_keys = [f"{detector}:official_x1" for detector in DETECTORS]
    published_team = " | ".join(published_keys)
    gold_pairs = {(sample["image_id"], label) for sample in samples for label in sample["gold_labels"]}
    dense_hits, resnet_hits = (
        {(case, label) for case, labels in proposals[key].items() for label in labels} & gold_pairs
        for key in published_keys
    )
    vocabulary_union = set().union(*map(set, vocabularies.values()))
    return {
        "dataset": dataset, "split": "development_train", "image_count": len(samples),
        "annotation_sha256": reference["sha256"], "image_sha256": case_hashes,
        "status_by_detector": dict.fromkeys(DETECTORS, "complete"),
        "gold_cases": samples, "gold_box_count": sum(len(row["boxes"]) for row in full_gold.values()),
        "image_level_supported_labels": vocabularies,
        "unsupported_labels": sorted(set(LABELS) - vocabulary_union),
        "vocabulary_ceiling": sum(len(set(row["gold_labels"]) & vocabulary_union) for row in samples),
        "proposal_labels_by_case_and_operating_point": proposals,
        "published_settings": {
            "individual": {key: individual[key] for key in published_keys},
            "team": {published_team: teams[published_team]},
            "resnet_additional_hits": [{"image_id": case, "label": label} for case, label in sorted(resnet_hits - dense_hits)],
        },
        "individual": individual, "teams": teams, "best_single": best_single, "best_team": best_team,
        "scoring": "Exact image/finding-name matches. Repeated same-name boxes count once here. Unmatched proposals are not confirmed false positives.",
        "localization_scored": False, "heldout_result": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--screen", type=Path, default=Path("temp/chestxdet-screen/screen.json"))
    parser.add_argument("--acquisition", type=Path, default=Path("temp/chestxdet-modal/acquisition.json"))
    parser.add_argument("--annotations", type=Path, default=Path("temp/chestxdet-bank/ChestX_Det_train.json"))
    parser.add_argument("--output", type=Path, default=Path("temp/chestxdet-screen/image-only-coverage-v2.json"))
    args = parser.parse_args()
    screen_bytes = args.screen.read_bytes()
    result = score(json.loads(screen_bytes), json.loads(args.acquisition.read_bytes()), args.annotations.read_bytes())
    result["source_screen_sha256"] = file_hash(screen_bytes)
    contents = json.dumps(result, indent=2) + "\n"
    if args.output.exists():
        if json.loads(args.output.read_text(encoding="utf-8")) != result:
            raise FileExistsError(f"Choose a new output path for changed results: {args.output}")
    else:
        args.output.write_text(contents, encoding="utf-8")
    published = result["published_settings"]
    fields = ("known_positive_covered", "known_positive_total", "mean_candidates_per_image")
    print(json.dumps({"images": result["image_count"], "annotated_boxes": result["gold_box_count"],
                      "published_settings": {
                          group: {key: {field: row[field] for field in fields} for key, row in published[group].items()}
                          for group in ("individual", "team")
                      },
                      "resnet_additional_hits": published["resnet_additional_hits"],
                      "unsupported_labels": result["unsupported_labels"],
                      "vocabulary_ceiling": result["vocabulary_ceiling"]}, indent=2))


if __name__ == "__main__":
    main()
