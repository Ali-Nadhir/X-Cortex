# X-Cortex experiments

The detector and the reader answer different questions. A detector can flag an image and suggest a region without identifying the finding. The reader must inspect the original image, name the finding when present, and recognize normal cases.

## Paired location experiment

The [frozen v3 detector configuration](../../configs/detector-union-candidate-v3.json) combines YOLO and GLINT. On the third holdout it flagged 60 of 60 abnormal images and 12 of 50 normal images. Each flagged study had a location cue. The reader received no detector labels or scores.

| MedGemma input | Correct finding on abnormal images | Correct normal answers | Invalid answers |
| --- | ---: | ---: | ---: |
| Original image | 24/60 | 46/50 | 1/110 |
| Original plus a second copy with available location cues | 30/60 | 42/50 | 4/110 |

The second view improved naming on seven cases and lost one correct name. It also reduced the number of correct normal answers. The study did not include an unmarked duplicate control on this cohort, so it cannot isolate the effect of the markings. Retrieval was disabled. These results apply to the MedGemma experiment, independently of the [web demo](../../deployment/vercel/).

[Full paired results](LOCATION_V3_RESULTS.md) · [Cohort selection](POOLED_DETECTOR_RESULTS.md) · [Evaluation code](../../infra/modal_location_v3.py)

## Experiment records

| Question | Records |
| --- | --- |
| Which datasets support finding-level evaluation? | [Selection criteria](DATASET_SELECTION.md), [dataset review](DIAGNOSIS_DATASET_REVIEW_2026-11-16.md), [data access](OPEN_BENCHMARK_ACCESS_2026-11-17.md) |
| Which detector outputs can be compared? | [Matching rules](IMAGE_ONLY_DIAGNOSIS_EVALUATION.md), [compatibility](CHESTXDET_MODEL_COMPATIBILITY.md), [detector screen](CHESTXDET_DETECTOR_SCREEN.md) |
| How should the model see evidence? | [Evidence presentation](DETECTOR_EVIDENCE_PRESENTATION.md), [initial MedGemma pilot](CHESTXDET_MEDGEMMA_PILOT.md), [spatial and binary pilots](SPATIAL_PILOTS.md) |
| What changes when detectors are combined? | [First detector union](DETECTOR_UNION_RESULTS.md), [YOLO and GLINT](GLINT_UNION_RESULTS.md), [pooled development](POOLED_DETECTOR_RESULTS.md) |
| Do names and locations have different effects? | [Named hints](HINT_PILOT_RESULTS.md), [unnamed boxes](LOCATION_PILOT_RESULTS.md), [frozen locations](LOCATION_V3_RESULTS.md) |

## Reproduction

[Modal runbook](MODAL_RUNBOOK.md) · [ChestX-Det acquisition](CHESTXDET_STORAGE.md) · [Storage verification](STORAGE_TRANSFER.md) · [Study design and sources](PAPER_CONTEXT.md)

Run identifiers and paths under `temp/` in these notes refer to local experiment artifacts. Images, weights, and per-case outputs are excluded from the repository.
