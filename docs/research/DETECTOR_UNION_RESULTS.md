# Six-detector union: development result and frozen candidate

Runs `union120-v1` and `union-holdout110-v1`, 21 November 2026. Detector-only experiments; no MedGemma or MedSigLIP inference and no new model weights.

## Question

Can the candidate generators already stored on the Modal weight volume, normalized to one abnormal/normal score per image, cover every abnormal development image without simply calling every image abnormal?

The six evaluated components were VinDr YOLOv8s, TorchXRayVision DenseNet, TorchXRayVision ResNet50, BioViL-T, AnomalyCLIP, and QFAE. MedSAM is a prompted segmenter, not an autonomous candidate generator; MedSigLIP remained retrieval-only.

## Development data and score normalization

The fixed `hint120-v1` cohort contains 60 ChestX-Det test positives (30 single-label, 30 multi-label) and 60 NLM normals (30 Montgomery, 30 Shenzhen). These images and their labels were already inspected, so all subset and threshold choices below are **development tuning**.

- YOLO: maximum box confidence; candidates collected down to 0.01.
- DenseNet/ResNet: maximum raw sigmoid score divided by the publisher's per-class operating point, over classes with finite operating points.
- BioViL-T: maximum positive-minus-negative finding margin.
- AnomalyCLIP: image-level anomaly softmax score.
- QFAE: image-level maximum feature-mean reconstruction response.
- A detector flags an image when its scalar score is strictly above its cut. The union flags an image when any member flags it.

The complete six-detector run took 95.5 worker seconds on one A100. Individual collection times were YOLO 11.4 s, DenseNet 7.6 s, ResNet 6.6 s, BioViL-T 9.1 s, AnomalyCLIP 26.4 s, and QFAE 22.4 s. Raw continuous scores for every detector/image pair were saved before threshold analysis.

## Why the original cuts are not a useful ensemble result

| Detector | Abnormal/normal AUC | Abnormal flagged at original cut | Normal flagged at original cut |
| --- | ---: | ---: | ---: |
| YOLO, 0.25 | 0.950 | 45/60 | 2/60 |
| DenseNet, ratio 1.0 | 0.859 | 59/60 | 44/60 |
| ResNet, ratio 1.0 | 0.893 | 17/60 | 0/60 |
| BioViL-T, margin 0.0 | 0.944 | 57/60 | 16/60 |
| AnomalyCLIP, 0.5 | 0.651 | 60/60 | 60/60 |
| QFAE, response 0.0 | 0.389 | 60/60 | 60/60 |

AnomalyCLIP and QFAE were always-on at these uncalibrated cuts. Thus a naive six-detector union trivially reaches 100% abnormal coverage and 100% normal false alarms. The best non-degenerate original-cut subset was DenseNet + BioViL-T: 60/60 abnormal but 50/60 normal flagged.

QFAE's AUC below 0.5 means its score ranked this cohort's normals above abnormals on average. It contributed no marginal coverage to the selected union and is excluded from the frozen candidate. This is a measured cohort result, not a general claim that QFAE can never work.

## Development threshold frontier

For a common policy, each detector's cut was estimated from the 60 development normals; the best subset was then selected by abnormal coverage and normal flags. For the mixed grid, each detector could independently use its original cut or the 99th/95th/90th/85th/80th/75th normal percentile. The grid contained 117,649 combinations.

| Policy | Best abnormal coverage | Normal flags |
| --- | ---: | ---: |
| Original cuts | 60/60 | 50/60 |
| Every detector above its highest normal score | 44/60 | 0/60 |
| Common 99th normal percentile | 50/60 | 3/60 |
| Common 95th normal percentile | 56/60 | 8/60 |
| Common 90th normal percentile | 58/60 | 14/60 |
| Common 80th normal percentile | 60/60 | 27/60 |
| Mixed grid, 50 abnormal covered | 50/60 | 5/60 |
| Mixed grid, 54 abnormal covered | 54/60 | 6/60 |
| Mixed grid, 55 abnormal covered | 55/60 | 8/60 |
| Mixed grid, 56 abnormal covered | 56/60 | 9/60 |
| Mixed grid, 58 abnormal covered | 58/60 | 12/60 |
| Mixed grid, 59 abnormal covered | 59/60 | 14/60 |
| Mixed grid, all 60 abnormal covered | 60/60 | 16/60 |

This frontier is optimistic because the same development images were used to choose and evaluate it. In particular, zero false alarms on 60 development normals did **not** provide full coverage: only 44/60 abnormal images were caught.

## Frozen development candidate

`configs/detector-union-candidate-v1.json`, canonical SHA256 `7b0c3c07c249af7a3a6a75b65f80e31c5016830b59d768fe774e02192ca0628b`.

| Detector | Frozen cut | Role | Individual development result |
| --- | ---: | --- | ---: |
| YOLO | 0.25 | Location proposals and union member | 45/60 abnormal, 2/60 normal |
| DenseNet | 5.150555849075317 | Coverage | 39/60 abnormal, 6/60 normal |
| ResNet | 0.26039702594280234 | Coverage | 53/60 abnormal, 9/60 normal |
| BioViL-T | 0.24735982656478872 | Coverage | 42/60 abnormal, 1/60 normal |
| AnomalyCLIP | 0.9733866482973099 | Coverage | 23/60 abnormal, 3/60 normal |

The four coverage members alone reproduce **60/60 abnormal and 16/60 normal flagged**. Including YOLO at 0.25 gives **60/60 abnormal and 17/60 normal flagged**, and supplies 158 boxes: at least one box on 45/60 abnormal images and 2/60 normal images.

YOLO adds no abnormal coverage to the four-member coverage union; it is retained for locations. ResNet uniquely covers five development positives in the selected union, DenseNet two, BioViL-T one, and AnomalyCLIP one. These marginal assignments describe only this frozen operating point, not general detector importance.

The frozen file was checked locally against the raw development predictions before holdout acquisition. The holdout runner accepts only this specification hash, performs no subset search, and cannot refit cuts.

## Untouched validation design

The predeclared holdout is 60 new ChestX-Det test positives (30 single-label, 30 multi-label) plus 50 unused normals (25 Montgomery, 25 Shenzhen). It excludes development originals and the earlier Montgomery `binary50-v1` images. Selection uses source labels and deterministic hashes only, never detector scores. Original IDs and normalized-image SHA256 values are checked for disjointness.

The holdout result is recorded below after the one-shot run. A holdout miss cannot be repaired by changing thresholds on that holdout; any such change creates a new development iteration and requires another untouched evaluation.

## Interpretation and limitations

- The development team meets the requested **measured image-level abnormal coverage**, at a substantial false-alarm cost. It does not establish finding-level or lesion-localization recall.
- Detector scores are not shown to MedGemma as disease names or calibrated probabilities. YOLO boxes are location candidates only.
- Detector silence is not a clinical normal decision; MedGemma must still inspect the original image.
- ChestX-Det positives and NLM normals come from different sources, so domain shift can contribute to false alarms. This benchmark does not estimate performance on a single-source clinical population.
- AnomalyCLIP is a generic anomaly model, not a clinically validated chest detector. Its development contribution does not validate disease detection.
- The 60/60 development number is not a guarantee for unseen images. Only the untouched result below tests generalization of this exact frozen candidate.

Raw development result: `temp/detector-union/detectors.json`. Threshold analysis: `temp/detector-union/summary.json` and `.md`. Holdout artifacts: `temp/detector-union-holdout/`.

## Untouched result

The one-shot `union-holdout110-v1` run completed in 85.9 GPU-worker seconds with the exact frozen specification hash above. No thresholds, subsets, or detectors were changed after seeing the holdout answers.

| Frozen configuration | Abnormal flagged | Normal flagged |
| --- | ---: | ---: |
| Four coverage members only | 58/60 (96.7%) | 18/50 (36.0%) |
| Full candidate, including YOLO locations | **59/60 (98.3%)** | **19/50 (38.0%)** |

Individual frozen-member results were YOLO 52/60 abnormal and 2/50 normal, DenseNet 43/60 and 2/50, ResNet 47/60 and 10/50, BioViL-T 46/60 and 0/50, and AnomalyCLIP 17/60 and 6/50. YOLO produced 177 boxes, with at least one box on 52/60 abnormal images and 2/50 normal images.

The coverage union missed one Atelectasis + Effusion case and one Fracture case. YOLO caught the Atelectasis + Effusion case, leaving **one Fracture image missed by the full candidate**. Thus the exact frozen team did **not** reproduce the development 60/60 result: measured untouched coverage is 59/60, not 100%.

The holdout images have now been inspected. They cannot be used to tune a replacement threshold and still count as untouched validation. Any detector or threshold change starts a new development iteration and requires another disjoint evaluation. The next coverage addition should target the measured localization gap—especially fractures—using development data, with ChEX and GLINT-CXR as the previously shortlisted candidates. Their new weights and isolated integration environment require separate approval before download or installation.

Raw holdout result: `temp/detector-union-holdout/detectors.json`; verified cohort manifest: `temp/detector-union-holdout/manifest.json`.
