# Image-to-diagnosis dataset review

Reviewed: **16 November 2026**. Status: sourced recommendations, not an adopted protocol or experimental result. Public documentation was inspected; restricted annotation/image files were not acquired, access applications were not submitted, and no compute was allocated.

**17 November decision:** with the user's added no-special-permission preference, ChestX-Det was adopted as the first experiment. See [the access and detector-fit review](OPEN_BENCHMARK_ACCESS_2026-11-17.md) and [completed direct Modal acquisition](CHESTXDET_STORAGE.md). The recommendations below describe the preceding review; current adoption and execution status are recorded in those newer files.

## User's clarified task

One combined experiment: original radiograph plus a high-sensitivity detector union and optional labelled image references -> MedGemma assesses the evidence and names the correct disease/abnormality. The gold name may originate from a hard label or an eligible diagnostic MCQ. Multiple-choice options and answer explanations are withheld from the reasoner. An overlay remains separate from the untouched original.

Measure whether the target abnormality is covered by the candidate evidence and whether the final diagnostic name is correct. Keep constructed full-coverage inputs, measured real-detector coverage and final output performance distinct. Explicit negatives are useful for additional finding-precision analyses, but are **not mandatory for gold-positive coverage or diagnosis accuracy**. Unmentioned labels and MCQ distractors do not become confirmed clinical negatives.

The method remains fixed. Dataset research is reopened by the user's latest clarification; earlier ChestAgentBench-only acquisition decisions are historical. This review does not adopt an additional benchmark.

## Shortlist

| Option | Verified fit | Access / unresolved work | Recommendation |
| --- | --- | --- | --- |
| VinDr-CXR | 18,000 adult PA images; 15,000 training / 3,000 test. Twenty-two local finding categories and six global impression categories. Image labels encode positive=1 and negative=0; test annotations use five-reader consensus. | PhysioNet credentials, CITI and DUA. Per-image DICOM paths documented; selective authenticated downloading not tested. Full size and access turnaround unverified. Patient identifiers removed. | Strongest structured-label primary candidate. |
| CheXbench Disease Identification | Single Disease Identification: 864 question instances; Multi-Disease Identification: 1,387. Includes expert-labelled CheXpert material and other sources. The official runner exposes image paths, answer index and option text. | Gated metadata requires CITI evidence; owner approval is manual with unknown latency. Source images require separate acquisition. Exact eligible expert-labelled subset count unverified. | Strong alternative with published VLM comparisons; evaluate as an adapted open-answer task. |
| ChestAgentBench diagnosis subset | Already stored in this project. Correct diagnostic-option text can supply a hidden target. Cases originate in Eurorad; GPT-4o generated and automatically checked the questions. | Audit CXR visibility, image/context sufficiency, target specificity and synonyms. MCQs are not individually established as expert-validated. Dataset-card licence is unspecified; source-image terms need review. | Fastest existing-data fallback, with a declared custom subset. |
| PadChest-GR | 4,555 frontal studies; reviewed grounded positive/negative finding sentences and boxes. Official download size: 46 GB. | Formal owner request; response time and selective delivery unverified. Research-use restrictions prohibit unapproved redistribution. Canonical diagnosis targets need mapping. | Reserve for richer grounding/filtering analysis; not the lowest-friction first choice. |

Sources: [VinDr official record](https://physionet.org/content/vindr-cxr/1.0.0/), [CheXbench methods](https://arxiv.org/html/2401.12208), [CheXbench access card](https://huggingface.co/datasets/StanfordAIMI/chexbench/blob/main/README.md), [Hub access metadata](https://huggingface.co/api/datasets/StanfordAIMI/chexbench), [official disease-identification runner](https://raw.githubusercontent.com/Stanford-AIMI/CheXagent/main/evaluation_chexbench/axis_1_image_perception/run_generation.py), [MedRAX/ChestAgentBench methods](https://arxiv.org/html/2502.02673v2), [ChestAgentBench card](https://huggingface.co/datasets/wanglab/chest-agent-bench), [PadChest-GR owner page](https://bimcv.cipf.es/bimcv-projects/padchest-gr/).

## Important target distinctions

VinDr's global categories are lung tumor, pneumonia, tuberculosis, COPD, other diseases and no finding. These are radiological impressions, not necessarily one ranked primary diagnosis per image. Preserve multi-label targets where present; do not invent a primary ranking. Its 28 categories must not be described as 28 diseases. See the [original dataset paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC9300612/).

An MCQ's correct option can be a valid positive target without being the only true finding in the image. Before removing options, ensure the remaining question specifies the target adequately or use the underlying accepted label set. Otherwise, a different correct coexisting finding could be unfairly scored wrong. Free-response adaptation also changes the task: published MCQ scores cannot be treated as matched open-answer baselines. Canonical-name/synonym scoring must be fixed before model evaluation.

## Detector compatibility

The existing XRV DenseNet has common finding heads and a pneumonia head, but no exact tuberculosis, COPD or lung-tumor heads. Related findings remain useful evidence; emphysema is not an automatic synonym for COPD, nor mass for tumor. Disease-name candidate recall requires an explicit label mapping; spatial abnormality coverage requires an independently supported region match.

CheXzero and the already available MedSigLIP support text-conditioned class scoring and could propose additional named candidates with frozen prompts. Their performance on these targets is unmeasured. BioViL-T offers phrase-conditioned spatial evidence. AnomalyCLIP remains generic anomaly evidence and cannot establish named-disease coverage by itself. These are candidate roles, not a selected ensemble or a 100% result. [XRV heads and training metadata](https://raw.githubusercontent.com/mlmed/torchxrayvision/main/torchxrayvision/models.py), [CheXzero](https://github.com/rajpurkarlab/CheXzero), [MedSigLIP](https://huggingface.co/google/medsiglip-448), [BioViL-T](https://huggingface.co/microsoft/BiomedVLP-BioViL-T).

XRV ResNet512 lists VinDr among its training sources; DenseNet-all lists PadChest, CheXpert, MIMIC and others. Exact split overlap must be checked before claiming external evaluation. MedGemma's card also declares MIMIC-CXR training. Missing mention of another dataset is not proof of no pretraining overlap. [MedGemma data card](https://huggingface.co/google/medgemma-1.5-4b-it).

## Bounded next work, if this recommendation is adopted

1. Check existing access to VinDr; acquire annotation CSVs first, then only selected images. No new authentication has been attempted in this review.
2. Declare the target vocabulary, multi-label handling and coverage matching before running detectors. Do not select evaluation cases because particular detectors succeed on them.
3. Use the official test partition for evaluation; reserve separate training-partition inputs for development and labelled retrieval. Check duplicates and available identity information; do not claim verified patient-disjointness from anonymized image IDs alone.
4. Proposed starting budget: six development smoke cases, about 20 development cases overall, and 100-200 final evaluation images. These are resource proposals, not a sample-size justification. A labelled reference bank is separate from the agent-evaluation count.
5. Freeze prompts/thresholds on development, cache detector evidence, and compare original-only versus the same MedGemma with detector/retrieval evidence. Preserve failures and all raw artifacts. If real union recall falls short of the target, report the misses; any constructed coverage condition stays separately identified.

## Newer resources also checked

REVEAL-CXR describes 100 released and 100 private studies with 12 labels. Its small expert-reviewed design is relevant, but the platform's actual download terms and executable access path were not verified; it also lacks a verified separate reference-bank pool in this review. It is not a ready-to-acquire recommendation. [2026 paper](https://arxiv.org/html/2601.15129v1).

CXReasonBench has 1,200 sampled cases across 12 structured tasks, including acquisition-quality and anatomical measurement tasks. Its multi-stage reasoning evaluation is a different endpoint from the proposed unrestricted diagnosis-name task; credentialed access is required. [Official record](https://physionet.org/content/chexstruct-cxreasonbench/1.0.1/).

No dataset age, benchmark name or published leaderboard score establishes suitability or guarantees improvement. No final dataset or detector group is selected by this review.
