# GLINT + YOLO: development result and holdout-2 protocol

Runs `glint-dev120-v1` and `glint-yolo-holdout110-v2`, 21 November 2026. Detector-only experiments; no MedGemma or MedSigLIP inference.

## Remote-only asset and environment

GLINT-CXR was downloaded into the `xcortex-research-weights` Modal volume and executed in a separate Modal image. No GLINT package, model weight, or numerical dependency was installed into a local Anaconda environment. Lightweight threshold checks used only the local `temp` environment's Python standard library.

- Model: `Deepnoid/GLINT-CXR`
- Pinned revision: `32e07d6db073f9a83449ad5518ae989739b52905`
- Weights: 1,814,192,788 bytes, SHA256 `7accd30f33da4e7880dbf39876e076c04355c579bec0af07776f5ac344cef296`
- Remote framework: `transformers==4.56.1`, PyTorch 2.6.0, one A100
- Prompt bank: the 13 public ChestX-Det finding names, frozen in `configs/detector-union-candidate-v2.json`
- Score: maximum sigmoid sentence probability across those 13 prompts
- Maps: all 13 dense 64×64 maps per image saved remotely; top-prompt map statistics retained in the JSON receipt

The pinned model modules were reviewed before enabling `trust_remote_code`. Their model forward paths contain no subprocess or network calls. Acquisition used the Hub; inference ran offline against hash-verified local volume files. GLINT-CXR weights are under the DINOv3 License and publisher code under CC BY-NC 4.0. The model is research-only, not a clinical device.

## Development-only result

The cohort was the original 60 ChestX-Det positives plus 60 NLM normals. The earlier 59/60 holdout was **not** used to select GLINT prompts, thresholds, or subsets. GLINT processed all 120 images in 75.9 worker seconds including loading/verification.

GLINT's abnormal/normal AUC was **0.9658**, higher than any of the six previously screened components. Its own threshold frontier was:

| GLINT cut policy | Abnormal flagged | Normal flagged |
| --- | ---: | ---: |
| Fixed 0.5 | 60/60 | 60/60 |
| Above highest development normal | 41/60 | 0/60 |
| 99th normal percentile | 41/60 | 1/60 |
| 95th normal percentile | 49/60 | 3/60 |
| **90th normal percentile** | **57/60** | **6/60** |
| 85th normal percentile | 57/60 | 9/60 |
| 80th normal percentile | 57/60 | 12/60 |
| 75th normal percentile | 57/60 | 15/60 |
| 50th normal percentile | 60/60 | 30/60 |
| 25th normal percentile | 60/60 | 45/60 |

Thus GLINT alone did not provide full coverage with few false alarms. Its value was complementary localization.

## Subset comparison

Every old detector retained its candidate-v1 cut. Only GLINT's cut varied, and every evaluated subset contained GLINT. This was development-only selection, not holdout tuning.

| GLINT policy | Best full-coverage subset containing GLINT | Abnormal | Normal |
| --- | --- | ---: | ---: |
| Above highest normal | DenseNet + ResNet + BioViL + GLINT | 60/60 | 13/60 |
| 99th normal percentile | DenseNet + ResNet + BioViL + GLINT | 60/60 | 14/60 |
| 95th normal percentile | DenseNet + ResNet + BioViL + GLINT | 60/60 | 14/60 |
| **90th normal percentile** | **YOLO + GLINT** | **60/60** | **8/60** |
| 85th normal percentile | YOLO + GLINT | 60/60 | 11/60 |
| 80th normal percentile | YOLO + GLINT | 60/60 | 14/60 |
| 75th normal percentile | YOLO + GLINT | 60/60 | 16/60 |
| 50th normal percentile | GLINT alone | 60/60 | 30/60 |

The selected development candidate is therefore only two detectors:

- YOLO at 0.25: 45/60 abnormal and 2/60 normal, with boxes.
- GLINT at 0.9234799981117249: 57/60 abnormal and 6/60 normal, with dense maps.
- Union: **60/60 abnormal and 8/60 normal flagged**.
- Location available for all 60 abnormal and all 8 flagged normal images.

This reduces development normal false alarms from 17/60 for the previous five-detector candidate to 8/60, while retaining measured 60/60 development coverage. DenseNet, ResNet, BioViL-T, AnomalyCLIP, and QFAE are not in the new candidate.

## Frozen candidate and second holdout

`configs/detector-union-candidate-v2.json`, canonical SHA256 `08fea017c77aaf071ec3bc273e05fb7fef9c6c2aa64e32d07b77ad7225a1908b`, reproduces the development result exactly.

Before any holdout-2 scoring, the protocol froze 60 new ChestX-Det test positives (30 single-label, 30 multi-label) and 50 unused Shenzhen normals. Development, holdout-1, and earlier Montgomery images are excluded by original source IDs and normalized-image hashes. The previous holdout-1 was not reused as a clean validation set for this new candidate. No threshold or subset search is permitted on holdout-2.

## Limitations

- The 60/60 development result and threshold choice remain optimistic until the second disjoint run.
- GLINT prompts contain finding names internally, but detector disease names, probabilities, and prompt identities are not to be shown to MedGemma. Only locations may be supplied.
- Dense-map presence is not validated lesion-localization accuracy. A later MedGemma intervention must use a frozen map-to-location rendering rule.
- ChestX-Det positives and NLM normals come from different sources, so source/domain shift can affect false alarms.
- This is image-level candidate coverage, not diagnosis accuracy or a guarantee of future 100% recall.

Raw development result: `temp/glint-dev/glint.json`. Subset analysis: `temp/glint-dev/subsets.json`. Holdout-2 artifacts: `temp/detector-union-v2-holdout/`.

## Holdout-2 result

The one-shot run completed in 73.5 GPU-worker seconds with the exact frozen v2 hash. It did **not** reproduce the development result.

| Frozen member / union | Abnormal flagged | Normal flagged |
| --- | ---: | ---: |
| YOLO | 47/60 | 3/50 |
| GLINT (= coverage-only union) | 56/60 (93.3%) | 11/50 (22.0%) |
| Full YOLO + GLINT union | **56/60 (93.3%)** | **13/50 (26.0%)** |

YOLO produced 153 boxes on 47/60 abnormal and 3/50 normal images. GLINT supplied maps for its 56 abnormal and 11 normal flags. Every flagged image had a box or map. YOLO caught none of GLINT's four misses, so it added two normal flags without adding abnormal coverage on this cohort.

The four missed cases were Cardiomegaly + Fibrosis, Calcification, Atelectasis + Effusion, and Consolidation. No threshold or detector was changed after seeing these results. Therefore **v2 is not a validated high-recall candidate**, and its 60/60 development result must not be presented as generalization.

Holdout-2 has now been inspected and joins the data available for a future development iteration. Any new team requires another disjoint evaluation. The v1 and v2 numerical results came from different cohorts and are not a paired same-cohort comparison.

Raw result: `temp/detector-union-v2-holdout/detectors.json`; verified cohort: `temp/detector-union-v2-holdout/manifest.json`.
