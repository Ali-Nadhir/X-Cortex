"""Render the six-detector union result as a compact development report."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from infra.detector_union_sweep import (
    POLICY_DESCRIPTIONS, evaluate_policies, greedy_union, score_separation, thresholds,
)


def build_summary(result: dict, manifest: dict) -> dict:
    truth = {row["id"]: row["label"] for row in manifest["cases"]}
    gold = {row["id"]: row.get("gold", []) for row in manifest["cases"]}
    records = result["raw_predictions"]
    policies = evaluate_policies(records, truth, result["metrics"]["operating_points"])
    for policy, report in policies["policies"].items():
        report["greedy"] = greedy_union(records, truth, report["cuts"])
        report["best"]["missed_gold"] = {case: gold.get(case, [])
                                         for case in report["best"]["missed_abnormal"]}
    reference = policies["policies"]["zero_normal"]["best"]
    return {
        "run_id": result["run_id"],
        "cohort_sha256": result["cohort_sha256"],
        "detectors": result["detectors"],
        "detector_seconds": result["detector_seconds"],
        "worker_seconds": result["worker_seconds"],
        "abnormal_total": reference["abnormal_total"],
        "normal_total": reference["normal_total"],
        "medgemma_executed": result["medgemma_executed"],
        "medsiglip_executed": result["medsiglip_executed"],
        "always_on_detectors_at_fixed_cuts": result["metrics"]["always_on_detectors"],
        "separation": score_separation(records, truth),
        "policies": policies["policies"],
        "limitations": [
            "Development data only: all 120 images have been inspected.",
            "Thresholds are set on the same 60 normal images used for evaluation.",
            "Coverage is measured on this fixed cohort, not guaranteed for future images.",
            "No MedGemma or MedSigLIP inference is part of this result.",
        ],
    }


def _union_label(row: dict | None) -> str:
    if row is None:
        return "none"
    return " + ".join(row["detectors"])


def _coverage(row: dict | None) -> str:
    if row is None:
        return "none"
    return f"{row['abnormal_flagged']}/{row['abnormal_total']}"


def _flags(row: dict | None) -> str:
    if row is None:
        return "none"
    return f"{row['normal_flagged']}/{row['normal_total']}"


def render_markdown(summary: dict) -> str:
    lines = [
        f"# Detector union: {summary['run_id']}",
        "",
        f"Six candidate generators ran on the fixed development cohort "
        f"({summary['abnormal_total']} abnormal, {summary['normal_total']} normal). "
        "No MedGemma or MedSigLIP inference ran.",
        "A detector flags an image when its score is strictly above its cut.",
        "",
        "## Rank separation",
        "",
        "| Detector | AUC | Abnormal median | Normal median | Normal max |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for detector, row in summary["separation"].items():
        lines.append(f"| {detector} | {row['auc']:.3f} | {row['abnormal_median']:.4g} | "
                     f"{row['normal_median']:.4g} | {row['normal_max']:.4g} |")
    lines += [
        "",
        "## Best union by threshold policy",
        "",
        "The best row maximizes abnormal coverage, then minimizes normal flags. "
        "The full-coverage row is the smallest-normal-flag union that reaches 60/60.",
        "",
        "| Policy | Best union | Abnormal | Normal flags | Full-coverage union | Abnormal | Normal flags |",
        "| --- | --- | ---: | ---: | --- | ---: | ---: |",
    ]
    for policy, report in summary["policies"].items():
        best = report["best"]
        full = report["best_full_coverage"]
        lines.append(
            f"| {policy} | {_union_label(best)} | {_coverage(best)} | {_flags(best)} | "
            f"{_union_label(full)} | {_coverage(full)} | {_flags(full)} |")
    lines += [
        "",
        "## Degenerate fixed-cut detectors",
        "",
        "At the published/prior cuts, these detectors flag every abnormal and every normal image, "
        "so their apparent recall is uninformative: "
        + (", ".join(summary["always_on_detectors_at_fixed_cuts"]) or "none") + ".",
        "",
        "## Missed abnormal images under the best union",
        "",
        "| Policy | Missed (case: recorded findings) |",
        "| --- | --- |",
    ]
    for policy, report in summary["policies"].items():
        missed = report["best"]["missed_gold"]
        value = "; ".join(f"{case}: {', '.join(labels) or 'unlabeled'}"
                          for case, labels in missed.items()) or "none"
        lines.append(f"| {policy} | {value} |")
    lines += [
        "",
        POLICY_DESCRIPTIONS["zero_normal"],
        "",
        "## Per-detector at the zero-normal cut",
        "",
        "| Detector | Cut | Abnormal flagged | Normal flagged |",
        "| --- | ---: | ---: | ---: |",
    ]
    zero = summary["policies"]["zero_normal"]
    for detector, row in zero["individual"].items():
        lines.append(f"| {detector} | {zero['cuts'][detector]:.4g} | {_coverage(row)} | {_flags(row)} |")
    lines += [
        "",
        "## Greedy order at the zero-normal cut",
        "",
        "| Step | Added | New abnormal | New normal flags | Abnormal total | Normal total |",
        "| ---: | --- | ---: | ---: | ---: | ---: |",
    ]
    for index, step in enumerate(zero["greedy"], start=1):
        lines.append(f"| {index} | {step['added']} | {step['new_abnormal']} | "
                     f"{step['new_normal_flags']} | {step['abnormal_flagged']}/{summary['abnormal_total']} | "
                     f"{step['normal_flagged']}/{summary['normal_total']} |")
    lines += ["", "## Limitations", ""]
    lines += [f"- {item}" for item in summary["limitations"]]
    lines += ["", "Detector seconds: " +
              ", ".join(f"{name} {seconds:.1f}s" for name, seconds in summary["detector_seconds"].items())]
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = json.loads(args.result.read_text(encoding="utf-8"))
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    summary = build_summary(result, manifest)
    out = args.out or args.result.with_name("summary.json")
    out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    markdown = out.with_suffix(".md")
    markdown.write_text(render_markdown(summary), encoding="utf-8")
    print(json.dumps({"summary": str(out), "markdown": str(markdown),
                      "full_coverage": {policy: report["best_full_coverage"] is not None
                                        for policy, report in summary["policies"].items()}}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
