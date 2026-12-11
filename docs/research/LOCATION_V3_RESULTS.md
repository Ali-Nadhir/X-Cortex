# Frozen v3 locations: MedGemma two-arm result

Run `location110-v3`, 22 November 2026. One A100-40GB worker, 123.8 seconds, 220/220 answers.

## Detector input

The detector stage was frozen before this experiment. On the same untouched 60-positive/50-normal cohort it flagged **60/60 abnormal images** and **12/50 normals**, with a location for every flagged image.

- Frozen detector specification: `configs/detector-union-candidate-v3.json`, SHA256 `fda4d53fd94c9c67dfce5ab235e1ed18879e23ff7ae184cab8a3b5bb929787b0`.
- GLINT map when GLINT fires; otherwise at most three highest-confidence unnamed YOLO boxes.
- Detector result: `temp/detector-union-v3-holdout/detectors.json`.
- **GLINT is text-conditioned internally.** The v3 scorer tokenizes 13 fixed finding sentences and compares them with image patches using GLINT-CXR's fine-tuned MPNet text encoder and vision encoder. It keeps the highest-scoring sentence's location map. This is similarity scoring with an encoder, without text generation. An image-only requirement for the detector stage would exclude GLINT. [Publisher model card](https://huggingface.co/Deepnoid/GLINT-CXR)
- No detector disease names, confidence scores, prompt identities, or box IDs were shown to MedGemma.
- Detector silence did not suppress the original image or instruct MedGemma to answer normal.

## MedGemma design

- **Image only:** original X-ray Q0.
- **Location only:** Q0 plus Q1, the same image with unnamed visual markers.
- Q1 used a GLINT heat map on 69 images, YOLO boxes on 3 images, and no markers on 38 images where neither detector fired. Only 7 fallback boxes were displayed in total.
- Shared system instruction and fixed 13-finding answer vocabulary, greedy schema-constrained decoding, batch 8, no retrieval and no answer-aware retries. The second arm adds Q1 and a generic caption. The allowed names are identical across arms and independent of per-image detector outputs.
- The duplicate-image control was deliberately omitted, as in the prior location pilot. Therefore this measures the complete second-look condition, not markers independently of a duplicate image.
- There were no timeouts or constraint errors. All invalid answers were syntactically valid JSON with `abnormal` + `None`. There was one invalid answer with the original alone and four with the second look. Each stayed in the denominator.

Three Q1 files were downloaded and visually checked: a heat map, three cyan boxes, and an unmarked copy. They contained no detector labels or scores.

## Main result

| Metric | Image only | Location only |
| --- | ---: | ---: |
| Exact recorded finding, 60 positives | 24 (40.0%) | **30 (50.0%)** |
| Correct-name gains / losses | — | 7 / 1 |
| Other valid abnormal name | 30 | 26 |
| Valid abnormal call, exact or other name | 54/60 | 56/60 |
| Abnormal intent including invalid unnamed answers | 55/60 | **58/60** |
| Called normal on a positive | 5 | 2 |
| Name precision, exact among named positives | 44.4% | 53.6% |
| Correct normal, 50 normals | 46 (92.0%) | **42 (84.0%)** |
| False-alarm answers on normals | 4 | 6 |
| Invalid answers on positives | 1 | 2 |
| Invalid answers on normals | 0 | 2 |
| Valid answers, all 110 | 109 | 106 |

Exact-name McNemar: 7 gains and 1 loss, **p = 0.0703**. This is promising but not statistically reliable at 0.05. Correct-normal McNemar: 1 gain and 5 losses, **p = 0.2188**.

Single-finding positives: 5/28 → 7/28 exact. Multi-finding positives: 19/32 → 23/32 exact.

## Display subgroups

| Display | Outcome | Image only | Location only |
| --- | --- | ---: | ---: |
| GLINT map, 59 positives | Exact names | 24 | 29 |
| YOLO fallback, 1 positive | Exact names | 0 | 1 |
| GLINT map, 10 normals | Correct normals | 8 | 3 |
| YOLO fallback, 2 normals | Correct normals | 2 | 2 |
| No markers, 38 normals | Correct normals | 36 | 37 |

The fallback YOLO case was the GLINT-silent Nodule rescued by the detector union; MedGemma also gained its exact name. Most normal degradation occurred in the GLINT-map group. One unmarked normal changed to a correct answer, which directly illustrates why the second image cannot be separated from the marker effect in this design.

Of the 12 normals the detectors marked, MedGemma with the second look correctly cleared five, gave five valid abnormal answers and gave two invalid answers. Another false alarm came from the 38 unmarked normals. That makes six final false alarms among 50 normals. A detector mark on a normal image counts as a false hint even when MedGemma correctly clears it.

## Conclusion

The detector objective was achieved on this benchmark: a frozen two-detector union supplied a location for every abnormal image. The location intervention then improved MedGemma's exact recorded-name rate from 40% to 50% and abnormal intent from 55/60 to 58/60.

However, the complete second-look condition also reduced correct normals from 46/50 to 42/50 and increased invalid answers. The naming improvement is not yet statistically conclusive, and the design does not isolate heat maps/boxes from the duplicate second look. The next clean step is to repeat this unchanged two-arm comparison on a larger, new cohort before changing the model, prompt, detectors, or display policy.

## Follow-up audit

The candidate stage is measured by abnormal images flagged, normal images flagged and the presence of a location hint. MedGemma reads every original and owns both end-to-end decisions. The 60/60 result measures how many abnormal images received a hint. It does not determine whether each hint overlapped a labeled lesion. Report exact names, correct normals, false alarms and invalid replies at the reader stage.

The 110 images showed no source-image ID or normalized-image SHA-256 overlap with the four prior cohort manifests. Patient overlap and model-training overlap remain unverified. All 60 positives came from ChestX-Det and all 50 normals came from Shenzhen, so class and source coincide. Keeping the frozen model, thresholds, map policy and prompts while using a source-matched labeled cohort would help test generalization.

An inventory check found 249 previously unused annotated ChestX-Det test positives and 171 unused released Shenzhen normals. All 249 positives have multiple recorded findings. A larger follow-up from the same sources is feasible, with a different finding mix from the 110-image run and the same source/class confound. If detectors must consume pixels only, preserve v3 as the text-conditioned comparator and give any vision-only replacement its own development and untouched evaluation. [ChestX-Det annotations](https://github.com/Deepwise-AILab/ChestX-Det-Dataset/blob/d82eb07e66aae1423ba2502522bafaf10cdceb0d/ChestX_Det_test.json) · [Shenzhen index](https://data.lhncbc.nlm.nih.gov/public/Tuberculosis-Chest-X-ray-Datasets/Shenzhen-Hospital-CXR-Set/CXR_png/index.html)

## Proposed next experiment

1. For a new detector team, use development data to find candidates that supply a hint on every annotated abnormal image. Among those, prefer the fewest normal images marked. Freeze the team, thresholds, and display rule before opening the fresh evaluation cohort. For a v3 replication, use the already frozen settings.
2. Aim for an initial 150 abnormal and 150 normal images, with both classes represented in the same source or at each site. Exclude prior cases and use unique patients where identifiers allow. Report single- and multi-finding cases separately. Treat this size as a larger replication. For a confirmatory claim, size the study to the smallest meaningful paired change, especially in false alarms.
3. Give the same fixed MedGemma every original X-ray. Compare the original alone with the original plus unnamed locations. Add an unmarked duplicate with the same caption as the location version to measure the effect of a second image. Keep the original two conditions unchanged so their contrast replicates the previous experiment.
4. Score detector coverage and false hints separately from the reader. To claim that the reader improved in both directions, require more valid abnormal calls, more exact finding matches, and fewer final false alarms alongside at least as many correct normal answers. Count invalids separately and as failed answers so that invalid output cannot make a drop in false alarms look beneficial. Report paired gains, losses, and confidence intervals. Make any tuning decision on development data and test it on a new cohort.

Raw result: `temp/location-v3/reasoner.json`. Additional subgroup analysis: `temp/location-v3/analysis.json`. Detector protocol and result: `docs/research/POOLED_DETECTOR_RESULTS.md`.
