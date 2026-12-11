"""Pool the three inspected cohorts as development data; never call them holdout here."""
from __future__ import annotations

from itertools import combinations
import json
import math
from pathlib import Path

from infra.detector_union_frozen import evaluate_frozen, load_spec
from infra.glint_dev_eval import _auc, quantile

DETECTORS = ("yolo", "densenet", "resnet", "biovil", "anomalyclip", "glint")
PERCENTILES = (99, 95, 90, 85, 80, 75, 50, 25, 0)
ROOT = Path(__file__).resolve().parents[1]


def merge_cohort(name: str, manifest: dict, records: list[dict], truth: dict, info: dict, merged: list[dict]):
    ids = {row["id"] for row in manifest["cases"]}
    if len(ids) != len(manifest["cases"]):
        raise ValueError(f"Duplicate source case in {name}")
    for row in manifest["cases"]:
        key = f"{name}:{row['id']}"
        if key in truth:
            raise ValueError(f"Duplicate pooled key {key}")
        truth[key] = row["label"]
        info[key] = {"cohort": name, "source_id": row["id"], "source": row["source"], "gold": row.get("gold", [])}
    for row in records:
        if row["detector"] not in DETECTORS or row["case_id"] not in ids:
            continue
        merged.append({**row, "case_id": f"{name}:{row['case_id']}"})


def _counts(fired: set[str], truth: dict[str, str]) -> dict:
    abnormal = {case for case, label in truth.items() if label == "abnormal"}
    normal = {case for case, label in truth.items() if label == "normal"}
    return {
        "abnormal_flagged": len(fired & abnormal), "abnormal_total": len(abnormal),
        "normal_flagged": len(fired & normal), "normal_total": len(normal),
        "recall": len(fired & abnormal) / len(abnormal),
        "normal_flag_rate": len(fired & normal) / len(normal),
        "missed_abnormal": sorted(abnormal - fired), "flagged_normal": sorted(fired & normal),
    }


def _cells(records: list[dict], truth: dict[str, str]) -> dict:
    cells = {(row["detector"], row["case_id"]): float(row["score"]) for row in records}
    expected = {(detector, case) for detector in DETECTORS for case in truth}
    if len(cells) != len(records) or set(cells) != expected:
        raise ValueError("Every pooled detector needs exactly one score per image")
    if not all(math.isfinite(value) for value in cells.values()):
        raise ValueError("Pooled scores must be finite")
    return cells


def evaluate_pooled(records: list[dict], truth: dict[str, str], info: dict) -> dict:
    cells = _cells(records, truth)
    normal = [case for case, label in truth.items() if label == "normal"]
    cuts = {percentile: {detector: quantile([cells[detector, case] for case in normal], percentile / 100)
                         for detector in DETECTORS} for percentile in PERCENTILES}
    policies = {}
    full_candidates = []
    for percentile, detector_cuts in cuts.items():
        flags = {detector: {case for case in truth if cells[detector, case] > detector_cuts[detector]}
                 for detector in DETECTORS}
        rows = []
        for size in range(1, len(DETECTORS) + 1):
            for members in combinations(DETECTORS, size):
                fired = set().union(*(flags[member] for member in members))
                rows.append({"detectors": list(members), **_counts(fired, truth)})
        best = min(rows, key=lambda row: (-row["abnormal_flagged"], row["normal_flagged"],
                                          len(row["detectors"]), row["detectors"]))
        full = [row for row in rows if row["abnormal_flagged"] == row["abnormal_total"]]
        best_full = min(full, key=lambda row: (row["normal_flagged"], len(row["detectors"]),
                                               row["detectors"])) if full else None
        policies[str(percentile)] = {"cuts": detector_cuts,
                                     "individual": {detector: _counts(flags[detector], truth)
                                                    for detector in DETECTORS},
                                     "best": best, "best_full_coverage": best_full}
        if best_full:
            full_candidates.append((percentile, detector_cuts, best_full))
    best_full = min(full_candidates,
                    key=lambda item: (item[2]["normal_flagged"], len(item[2]["detectors"]),
                                      item[0], item[2]["detectors"])) if full_candidates else None
    best_policy, best_row = min(policies.items(),
                                key=lambda item: (-item[1]["best"]["abnormal_flagged"],
                                                  item[1]["best"]["normal_flagged"],
                                                  len(item[1]["best"]["detectors"]), item[0]))
    result = {
        "policies": policies,
        "best": {"normal_percentile": best_policy, **best_row},
        "best_full_coverage": None,
        "auc": {detector: _auc({case: cells[detector, case] for case in truth}, truth)
                for detector in DETECTORS},
        "development_only": True, "inspected_holdouts_are_not_validation": True,
    }
    if best_full:
        percentile, detector_cuts, row = best_full
        per_cohort = {}
        for cohort in sorted({value["cohort"] for value in info.values()}):
            subset_truth = {case: label for case, label in truth.items() if info[case]["cohort"] == cohort}
            subset_records = [record for record in records if info[record["case_id"]]["cohort"] == cohort]
            fired = {case for case in subset_truth
                     if any(cells[detector, case] > detector_cuts[detector] for detector in row["detectors"])}
            per_cohort[cohort] = _counts(fired, subset_truth)
        result["best_full_coverage"] = {"normal_percentile": percentile, "cuts": detector_cuts,
                                        **row, "per_cohort": per_cohort,
                                        "missed_gold": {case: info[case]["gold"] for case in row["missed_abnormal"]}}
    return result


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def build_and_evaluate() -> dict:
    development = _read(ROOT / "temp/hint-pilot/manifest.json")
    holdout1 = _read(ROOT / "temp/detector-union-holdout/manifest.json")
    holdout2 = _read(ROOT / "temp/detector-union-v2-holdout/manifest.json")
    dev_old = _read(ROOT / "temp/detector-union/detectors.json")["raw_predictions"]
    dev_glint = _read(ROOT / "temp/glint-dev/glint.json")["raw_predictions"]
    h1_old = _read(ROOT / "temp/detector-union-holdout/detectors.json")["raw_predictions"]
    h1_glint = _read(ROOT / "temp/detector-backfill/holdout1/result.json")["raw_predictions"]
    h2_new = _read(ROOT / "temp/detector-union-v2-holdout/detectors.json")["raw_predictions"]
    h2_old = _read(ROOT / "temp/detector-backfill/holdout2/result.json")["raw_predictions"]
    dev_records = dev_old + [{"detector": "glint", **row} for row in dev_glint]

    truth, info, records = {}, {}, []
    merge_cohort("development", development, dev_records, truth, info, records)
    merge_cohort("holdout1", holdout1, h1_old + h1_glint, truth, info, records)
    merge_cohort("holdout2", holdout2, h2_new + h2_old, truth, info, records)
    pooled = evaluate_pooled(records, truth, info)

    specs = {"v1": load_spec(ROOT / "configs/detector-union-candidate-v1.json"),
             "v2": load_spec(ROOT / "configs/detector-union-candidate-v2.json")}
    direct_records = {"development": dev_records, "holdout1": h1_old + h1_glint, "holdout2": h2_new + h2_old}
    manifests = {"development": development, "holdout1": holdout1, "holdout2": holdout2}
    comparisons = {}
    for version, spec in specs.items():
        comparisons[version] = {}
        for cohort, cohort_records in direct_records.items():
            cohort_truth = {row["id"]: row["label"] for row in manifests[cohort]["cases"]}
            metrics = evaluate_frozen(cohort_records, cohort_truth, spec)
            comparisons[version][cohort] = {"union": metrics["union"], "locations": metrics["locations"]}
    return {"pooled": pooled, "frozen_comparisons": comparisons,
            "note": "All three cohorts are development data now; cross-candidate comparisons are descriptive, not pristine validation."}


def main() -> int:
    result = build_and_evaluate()
    out = ROOT / "temp" / "pooled-dev"
    out.mkdir(parents=True, exist_ok=True)
    (out / "pooled.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"best": result["pooled"]["best"],
                      "best_full_coverage": result["pooled"]["best_full_coverage"],
                      "output": str(out / "pooled.json")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
