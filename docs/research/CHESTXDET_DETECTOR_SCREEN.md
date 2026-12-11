# ChestX-Det detector development screen

Executed **17 November 2026** in the isolated Modal research workspace. This is a component screen, not a held-out benchmark or a MedGemma result.

Twenty training images were selected with a fixed seed and category-coverage rule, before inference. They contain **39 known-positive image/finding pairs spanning all 13 labels**, plus four empty-annotation images. Empty annotations are not confirmed normal labels. None of the 553 test images was used for selection or threshold comparison.

## Measured result

| Operating point | Covered / 39 | Recall | Mean proposed labels / image |
| --- | --- | --- | --- |
| DenseNet, published thresholds | 28 | 71.8% | 5.90 |
| DenseNet, thresholds multiplied by 0.5 | 33 | 84.6% | 7.85 |
| DenseNet, thresholds multiplied by 0.25 | 35 | 89.7% | 9.50 |
| ResNet512, thresholds multiplied by 0.25 | 14 | 35.9% | 1.70 |
| BioViL-T, positive-minus-negative margin >= 0 | 29 | 74.4% | 8.05 |
| Best tested union: DenseNet x0.5 + BioViL-T margin >= 0 | **37** | **94.9%** | **10.05** |

Every prespecified one-, two- and three-model combination was evaluated. No combination reached 39/39. The best coverage was shared by several settings; the displayed combination has the lowest candidate burden among them. Adding ResNet did not improve the maximum observed coverage.

Remaining missed image/finding pairs: **61717.png / Effusion** and **67563.png / Consolidation**. The selected union proposed 201 unique image/label candidates: 37 matched known-positive annotations and 164 did not. Eight of 20 images received all 13 labels. These unmatched candidates are annotation disagreements, not established clinical false positives. The high burden motivates comparison with a simple fixed-label candidate-list baseline before attributing an improvement to detector evidence.

These are named image-level classifier outputs; **this screen did not produce lesion boxes or masks**. BioViL-T is a separate vision-language encoder used here with frozen diagnostic prompts. **MedSigLIP remains retrieval-only and was not used in this screen.** AnomalyCLIP generic maps cannot count as named disease detections.

## Separate post-screen development tuning

Reusing the raw development scores, a wider DenseNet multiplier grid reaches **39/39** with multiplier **0.0625** plus BioViL-T margin >= 0, at **12.05 labels/image**. Searching the observed score breakpoints gives a least-burden full-coverage multiplier of **0.07551039864547249**, at **12 labels/image**, with 10/20 images assigned all 13 labels. This removes only 7.69% of the possible candidates compared with listing all labels. This threshold search was performed **after inspecting the development results**, not prespecified and not evaluated on held-out images. It does not replace the original 37/39 screen result or establish a useful selective detector group. Its separate local audit is `temp/chestxdet-screen/development_calibration.json`. The full-label-list control is required to distinguish a benefit from generic diagnostic prompting.

## Execution and provenance

The three checkpoints loaded successfully and ran on **one NVIDIA L40S** with Torch 2.6.0/CUDA 12.4. Worker time was **13.10 seconds**, excluding dependency-image build and checkpoint preparation; peak Torch allocation was about **916 MB**. No MedGemma generation occurred. Each cloud function had a 900-second limit, no retries, one container maximum, and automatic shutdown.

- Source: `infra/modal_chestxdet_screen.py`.
- Machine-readable provenance, image IDs, checkpoints and per-class coverage: [result summary](results/chestxdet-dev20-screen-v1.summary.json).
- Full raw scores: `xcortex-research-output:/detector-screen/chestxdet-dev20-screen-v1/screen.json`; local copy `temp/chestxdet-screen/screen.json`.
- Raw-result SHA256: `9813e2c6a4939415a5b80ad43060d922eb7f0515b96da887ed630ea6efb43584`.
- Retrieval manifest: `temp/chestxdet-bank/references.csv`, **3,005** training images after development-query exclusions. Manifest and audit preparation are complete; MedSigLIP embeddings are not built yet.

The 20-image sample was intentionally chosen for category coverage and is not prevalence-representative. NIH-derived image overlap with XRV pretraining remains unresolved; patient/study IDs are unavailable. No final detector ensemble is frozen. Further development and subsequent held-out assessment are required before any 100% coverage or diagnostic-improvement claim.
