# ChestX-Det paired MedGemma development pilot

The [corrected experiment](IMAGE_ONLY_DIAGNOSIS_EVALUATION.md) uses image-only detectors as optional hints and scores one best finding per case. This page records the earlier multi-finding test, including BioViL-T's phrase-based scores.

The pilot measures whether MedGemma retains annotated findings while filtering proposals from the high-recall detector union. It uses the same 20 ChestX-Det training images screened on 17 November. The 553 test images are reserved.

| Condition | MedGemma input |
| --- | --- |
| Image only | Unmarked radiograph and the shared 13-label answer vocabulary |
| Detector evidence | Same inputs plus per-image candidates grouped by finding, with each detector's score and cutoff |
| All-label control | Same inputs plus the full unscored label list presented as possible findings |

Retrieval is disabled in every condition. The detector evidence comes from the verified DenseNet and BioViL-T cache. DenseNet uses 0.0625 times its published cutoffs and BioViL-T uses a signed margin cutoff of zero. This development setting supplies all 39 annotated image–finding pairs and averages 12.05 candidate labels per image. These models supplied image-level scores, so every condition uses the single unmarked radiograph.

Each case has one independent generation per condition. The final response maps each named finding to `present` or `uncertain`, with unsupported findings omitted. Scoring counts only `present` as a positive prediction. It preserves failures and missing results in the recall denominator and tracks unmatched predictions separately. Four cases lack annotations. Unmatched labels describe disagreement with available annotations, with clinical status unknown.

Preliminary smoke tests exposed output-format failures. The initial six generations exhausted the 512-token budget inside reasoning blocks. A common JSON prefix produced two valid answers and four malformed answers with nested arrays or appended prose. Constraining the two-array schema gave five valid answers, with the sixth repeating the same label thirteen times. The final protocol uses an object with one property per finding name so a finding can appear only once. It applies the same schema to all three conditions and validates each output independently. The smoke gate requires at least five of six valid outputs with at least one valid output per condition. Smoke receipts from prior attempts are retained separately on the research output volume.

## Results, 18 November 2026

The final smoke test validated all six answers. The completed pilot validated all 60 answers and contained exactly one result per image and condition. The measured recall denominator was 39 annotated findings. Independent recomputation from the 60 answers reproduced the reported counts.

| Condition | Annotated findings detected | Recall | Unmatched predictions | Annotation-based precision | F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Image only | 16 | 41.0% | 13 | 55.2% | 47.1% |
| Detector evidence | 22 | 56.4% | 89 | 19.8% | 29.3% |
| All-label control | 16 | 41.0% | 24 | 40.0% | 40.5% |

Adding detector evidence recovered eight annotated findings that the image-only arm missed and lost two it had found. MedGemma marked 22 of the 39 annotated detector candidates present, marked 10 uncertain and omitted seven. It marked 86 of 202 unmatched detector proposals present, plus three additional unmatched labels it produced on its own. Two images received all 13 final labels. Compared with image only, 15 cases worsened on the paired count comparison, four traded more matched findings for more unmatched ones, and one tied. None improved without a tradeoff.

The pilot shows a recall benefit on this development cohort alongside a substantial increase in unmatched predictions and lower F1 than both controls. Near-complete detector coverage did not persist through the final MedGemma answer. Repeating the same evidence presentation on a larger sample would leave the observed filtering problem unresolved. A controlled follow-up should test whether selective evidence or reliable localization improves the tradeoff before the 50-image expansion. The detector cutoffs were fitted on these cases and the answer format was developed using the smoke cases. All 553 test images remain reserved.

The final worker ran for **111.3 seconds** on one NVIDIA L40S in BF16, including model loading, smoke and checkpointing. It reused cached detector scores and loaded MedGemma once. It issued 18 generation calls with one to four independent rows per call, totaling 81.0 seconds in generation. Peak Torch allocation was 9.79 GiB. The reported worker time excludes Modal scheduling and image build.

Run ID `dev20-20261117T220350269258Z` · [Modal run](https://modal.com/apps/ali-nadhir1999/xcortex-research/ap-LN4XugrjIUmtN5utotk0Ku).

- Local report at `temp/chestxdet-pilot/dev20-20261117T220350269258Z/report.json`.
- Volume report at `xcortex-research-output:/chestxdet-pilot/dev20-20261117T220350269258Z/report.json`.
- Local report SHA256 `16aee05006e217e78fc3a294fa3f19a2f605882efedd66e65498c7f8898386fe`.
- The run manifest records source hashes, detector cache hash, image hashes, schema hash and model revision. The local source hashes matched the run manifest.
