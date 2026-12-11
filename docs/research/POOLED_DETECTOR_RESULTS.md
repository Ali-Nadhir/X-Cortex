# Pooled detector development and holdout-3 protocol

Run `pooled-development-340-v1`, 22 November 2026. Detector-only analysis; no MedGemma inference.

## Why the cohorts were pooled

The original six-detector candidate (v1) and simplified YOLO + GLINT candidate (v2) generalized differently. To stop treating inspected holdouts as development evidence while continuing to tune, missing detector scores were collected remotely on both inspected holdouts. All three cohorts—340 images, 180 abnormal and 160 normal—are now explicitly **development data** for the next candidate.

The score matrix contains YOLO, DenseNet, ResNet, BioViL-T, AnomalyCLIP, and GLINT on every image. QFAE remains excluded. No new weights were needed for the backfill.

## Descriptive comparison of the earlier frozen candidates

These are same-cohort comparisons after backfill, but they are **not pristine validation** because the cohorts had already been inspected. They explain the next development iteration rather than establish a final ranking.

| Candidate | Original development | Inspected holdout-1 | Inspected holdout-2 |
| --- | --- | --- | --- |
| v1: five-detector union | 60/60 abnormal, 17/60 normal | 59/60, 19/50 | 59/60, 23/50 |
| v2: YOLO + GLINT | 60/60 abnormal, 8/60 normal | 59/60, 6/50 | 56/60, 13/50 |

The broad v1 was more robust in abnormal coverage but flagged more normals. The simplified v2 had attractive development false alarms yet missed four holdout-2 positives. This motivated retaining high recall rather than minimizing the detector count prematurely.

## Common-percentile development search

For each policy, every detector's cut was its specified percentile over all 160 development normals. Every detector subset was compared at that policy. Selection maximized abnormal coverage, then minimized normal flags and detector count.

| Normal percentile | Best full-coverage subset | Abnormal | Normal |
| ---: | --- | ---: | ---: |
| 99 | None | — | — |
| 95 | None | — | — |
| 90 | YOLO + ResNet + BioViL + GLINT | 180/180 | 45/160 |
| **85** | **YOLO + GLINT** | **180/180** | **41/160** |
| 80 | YOLO + BioViL | 180/180 | 53/160 |
| 75 | YOLO + GLINT | 180/180 | 64/160 |
| 50 | YOLO + GLINT | 180/180 | 92/160 |
| 25 | GLINT alone | 180/180 | 120/160 |
| 0 | BioViL alone | 180/180 | 159/160 |

Pooled abnormal/normal AUCs were YOLO 0.9690, GLINT 0.9564, BioViL-T 0.9459, ResNet 0.9210, DenseNet 0.8942, and AnomalyCLIP 0.6135.

At the selected 85th-percentile policy, GLINT alone flags 171/180 abnormal and 24/160 normal images. YOLO alone flags 172/180 abnormal and 24/160 normal images. Their union covers all 180 abnormal images with 41/160 normal flags (25.6%). Per cohort this is 60/60 and 17/60 on original development, 60/60 and 9/50 on inspected holdout-1, and 60/60 and 15/50 on inspected holdout-2.

## Frozen v3 candidate

`configs/detector-union-candidate-v3.json`, canonical SHA256 `fda4d53fd94c9c67dfce5ab235e1ed18879e23ff7ae184cab8a3b5bb929787b0`.

- YOLO cut: **0.031895239837467684**.
- GLINT cut: **0.922021421790123**, with the same pinned model and 13-prompt bank as v2.
- Union: **180/180 abnormal, 41/160 normal** on pooled development.
- GLINT supplies the primary unnamed dense map when it fires.
- If GLINT is silent and YOLO fires, at most the three highest-confidence unnamed YOLO boxes are intended for display.

The low YOLO cut creates 4,221 raw boxes across the 340 images: mean 21.54 and maximum 92 per image with boxes. These will not all be shown to MedGemma. The three-box fallback limit is a display rule only and does not change the image-level union flag. Map/overlay rendering and any MedGemma comparison remain separate experiments.

## Holdout-3 protocol

Before holdout-3 scoring, the protocol froze another 60 new ChestX-Det test positives and 50 unused Shenzhen normals. The first acquisition attempt exposed that only 28 single-label positives remained, so the cohort was fixed **before any holdout-3 inference** at 28 single-label and 32 multi-label positives rather than the intended 30/30. Source/original IDs and normalized-image hashes must be disjoint from all three inspected cohorts and the earlier Montgomery binary cohort. No thresholds, prompts, detector members, or display rules may change using holdout-3 results.

The 180/180 pooled result is development evidence only. Holdout-3 is the first untouched evaluation of this exact v3 candidate.

Raw analysis: `temp/pooled-dev/pooled.json`. Backfill receipts: `temp/detector-backfill/`. Holdout-3 artifacts: `temp/detector-union-v3-holdout/`.

## Holdout-3 result

The one-shot `glint-yolo-holdout110-v3` run completed in 88.3 GPU-worker seconds with the exact frozen v3 hash. The cohort contained the predeclared 28 single-label and 32 multi-label positives plus 50 new Shenzhen normals.

| Frozen member / union | Abnormal flagged | Normal flagged |
| --- | ---: | ---: |
| YOLO | 59/60 | 6/50 |
| GLINT (= coverage-only union) | 59/60 | 10/50 |
| Full YOLO + GLINT union | **60/60 (100%)** | **12/50 (24.0%)** |

GLINT missed one Nodule case that YOLO caught. YOLO missed one Mass case that GLINT caught. Their union missed no abnormal image. Every abnormal image and every flagged normal image had at least one location candidate.

The frozen display rule uses GLINT's unnamed map for 59 abnormal and 10 normal images. The one GLINT-silent abnormal image and two GLINT-silent flagged normal images use at most three unnamed YOLO boxes. The 1,528 raw YOLO boxes are not all intended for display.

**This is the first frozen candidate in this project to reach measured 100% abnormal-image coverage on an untouched cohort.** It is a 60-positive/50-normal benchmark result, not a guarantee for all future images. No thresholds, prompts, detector members, or display rules were changed after seeing the holdout-3 output.

Raw result: `temp/detector-union-v3-holdout/detectors.json`; verified cohort: `temp/detector-union-v3-holdout/manifest.json`.
