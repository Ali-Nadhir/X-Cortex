# X-Cortex research and paper context

**19 November 2026 spatial pilot.** QFAE, VinDr YOLOv8s and MedSAM ViT-B were fetched directly onto Modal with verified hashes. The detector run completed on the same 20 development images. YOLO matched 17/62 annotated boxes by location and 4/62 by location plus name. MedSAM matched 6/62 against annotated polygons, compared with 11/62 using the original rectangles as masks. QFAE's strongest point fell inside none of the annotated polygons. The combined overlays and source evidence were retained. [Exact results and benchmark handoff](DEEPSEEK_SPATIAL_BENCHMARK_HANDOFF.md).

**18 November 2026 correction.** Test the detectors first on the same X-rays, with the annotations used only for scoring. Use each model's published settings for the baseline. DenseNet covers 28/39 named findings and ResNet512 adds zero matches at its published settings. Accept boxes or masks as direct location hints. A whole-image abnormality flag is useful for screening. Once detector coverage is established, compare MedGemma's one best finding with and without the detector hints. [Detector-first design and results](IMAGE_ONLY_DIAGNOSIS_EVALUATION.md).

**18 November 2026 MedGemma development pilot.** The three matched conditions completed with 60 valid answers on the same 20 training images. Detector evidence improved recall from 16/39 to 22/39 versus image only and increased unmatched predictions from 13 to 89. Annotation-based F1 declined from 47.1% to 29.3%; the all-label control scored 40.5%. The filtering result argues for changing the evidence presentation before expanding the cohort. See [pilot design, runtime and results](CHESTXDET_MEDGEMMA_PILOT.md).

**17 November 2026 current experiment:** ChestX-Det is the first experiment; ChestAgentBench is deferred. Its **3,025 training and 553 test images** are stored and verified on the isolated research Modal account. See [storage proof](CHESTXDET_STORAGE.md). **MedSigLIP is exclusively the retrieval encoder, never a detector.** Its labelled reference bank contains **3,005 training images**, excluding the 20 development queries and exact-file overlap; patient identifiers remain unknown. Empty annotations are unspecified, not confirmed normal. The CSV and audit are under `temp/chestxdet-bank/`; embeddings are not yet built.

The detector development screen uses XRV DenseNet, XRV ResNet512 and BioViL-T on **20 training images with 39 known-positive image-label pairs spanning 13 finding labels**. Prespecified operating points compare every one-, two- and three-model subset, measuring recall, exact missed labels and proposal burden. No MedGemma or MedSigLIP inference is part of that detector screen. A universal all-label output does not qualify as a successful selection. This is development selection, not a held-out result or evidence of general 100% recall. The 553 test images remain outside selection.

**Observed execution:** all three models loaded and ran on L40S in 13.10 worker seconds. The best tested union covered **37/39 positives (94.9%)**, with **10.05 proposed labels/image**; it missed effusion in 61717.png and consolidation in 67563.png. No tested setting achieved 100%. These are classifier outputs, not lesion localization or final diagnosis accuracy. See [measured screen and provenance](CHESTXDET_DETECTOR_SCREEN.md). The reference bank manifest has been prepared; its embeddings and a full-context MedGemma run remain pending.

The implemented evidence interface normalizes classifier proposals, native boxes, masks and generic maps into typed candidates. It preserves all source proposals without averaging scores or inventing classifier locations. The fixed graph supplies **Q0 + at most one combined detector overlay + retrieved references**, with one compact text ledger and exactly one interpretation call. Unknown outputs retain their legacy attachments; full raw source artifacts remain available for audit. [Implementation and limits](DETECTOR_EVIDENCE_PRESENTATION.md). The canonical final-answer scoring contract and full held-out MedGemma comparison remain unfinished. Earlier ChestAgentBench-only instructions below are historical where superseded.

The main tool registry now supports the screened **BioViL-T** image-level candidate adapter alongside DenseNet. `configs/modal-chestxdet-development.yaml` reproduces the initial screen's DenseNet x0.5/BioViL margin-0 candidate settings and gives the reference index its own namespace; it is not the older hardwired ChestAgentBench Modal entrypoint or a completed full-context run. The schema/renderer also support native boxes and masks, but no lesion-localization model is selected yet. Separate post-screen threshold fitting reaches 39/39 only at about 12 of 13 labels/image; this is development fitting and requires the fixed-label-list control. The research GPU jobs have stopped.

**16 November 2026 clarification:** the user specifies one combined image-to-disease/abnormality-name task using detector-union evidence and optional labelled image retrieval. Hard labels and eligible diagnostic-MCQ answers are both acceptable gold sources; exhaustive negatives are not prerequisites for target coverage or diagnosis accuracy. Dataset selection is reopened for research, without adopting or acquiring another benchmark. See [the current sourced dataset review](DIAGNOSIS_DATASET_REVIEW_2026-11-16.md). The 3 November implementation/status record below is historical where it conflicts with this clarification; it does not establish current execution results.

Updated: **3 November 2026**. Base source commit: `a8004ac2dff296e490344763110ba9b0100ca5e7`, followed by the current uncommitted Modal/experiment implementation. Preserve the working-source digest with each run.

This is the current paper-planning record, not a results manuscript or a frozen protocol. It separates user decisions, implemented software, observed executions, and recommendations. Preserve raw historical artifacts; later corrections change their interpretation, not their contents. Update this file after each adopted decision or completed experiment.

## 1. Current conclusion

X-Cortex has a software-tested research implementation and real component execution, but **no demonstrated improvement in medical answer accuracy or report quality**. A valid, useful native full-context answer with the corrected decoder is still unverified. We can prepare the evaluation and infrastructure now; the final paper benchmark is not ready to launch.

The user selected **Modal GPU infrastructure** for research experiments on 2 November 2026. The app definition, GPU configuration, named-account guard, persistent-volume paths and batch functions are implemented and tested offline. On 3 November the supplied existing research credentials verified profile `action-experiment` / workspace `ali-nadhir1999` using Qwen Python. The `xcortex-research` environment and three VolumeFS v2 volumes were created through the SDK. Storage population is complete: **1,383 files / 13,299,733,288 bytes**, including all 1,346 metadata-referenced benchmark figures, matched local SHA256/size values in a bounded CPU verifier with read-only mounts. The client also read back the remote receipt successfully. Three public detector artifacts were fetched directly inside Modal. Research model-container build and GPU inference remain pending. See [STORAGE_TRANSFER.md](STORAGE_TRANSFER.md) for the manifest and proof. The public demo is separate; its responses are not evidence for the MedGemma research pipeline.

**Historical 3 November decision: ChestAgentBench only.** Superseded on 17 November by ChestX-Det first. The older MCQ setup remains available for a separately adapted later experiment.

The clarified contribution is **high-sensitivity candidate collection followed by MedGemma reasoning/filtering**. Compare a declared detector pool, select a smaller benchmark-specific group on development data, freeze it, and measure held-out coverage plus final-answer quality. False positives are permitted as candidate evidence, but their burden and the reasoner's loss of true positives must be measured. No detector group or 100% recall result has been established.

## 2. Research question and claim boundaries

Working question: **Does high-sensitivity collection from a development-selected detector group, combined with whole-image references and one MedGemma filtering/reasoning step, improve chest-radiograph answers over the same model using the original permitted inputs alone?**

The main intervention is evidence supplied before reasoning. The current graph does not learn a policy for tool selection, plan tools dynamically, or perform an iterative diagnostic loop. Describe it as a fixed evidence-augmented multimodal workflow, explaining these control boundaries if using the term agent.

| Possible finding | What it would support |
| --- | --- |
| Higher paired MCQ accuracy with suitable uncertainty estimates | Better final-answer performance on the stated eligible question population |
| Better findings-generation scores and blinded error review | Better report findings under that report evaluation protocol |
| Retrieval-only / anomaly-only comparisons | The contribution of each aid under the tested configuration |
| Lower total latency or cost under matched conditions | The stated efficiency benefit on the measured hardware |
| Correct rejection of misleading aids in a declared challenge panel | Robustness to that panel's construction, not universal independence from aids |

MCQ improvements do not establish free-text report quality, clinical deployment benefit, autonomous planning, universal abnormality detection, or guaranteed sensitivity. A correct choice can coexist with a poor explanation. A difficult benchmark alone does not establish that a small score change is meaningful. Do not promise a positive result before observing it.

## 3. Established architecture

The agreed initial sequence is `collect -> assemble -> reason -> format`, implemented with LangGraph. There is one MedGemma generation per initial task. A follow-up question is another conversational turn, outside the initial-generation count.

1. Preserve the original radiograph and the permitted question/clinical context.
2. Encode the whole image with MedSigLIP and retrieve up to five eligible reference images.
3. Run the predetermined benchmark-specific detector group. AnomalyCLIP and TorchXRayVision DenseNet adapters are integrated; broader candidate adapters require verification. Each output keeps its model identity and output type.
4. Assemble actual image inputs: unannotated `Q0`, separately rendered overlay `Q1`, and every returned reference `R1..Rk`, with `k <= 5`. Include an explicit evidence ledger and distinguish other patients' references from the query.
5. MedGemma interprets `Q0` independently, can reject aids or find abnormalities outside highlighted regions, and returns the task-specific structured answer.
6. Validate the complete object and format the same answer. No automatic medical-model repair or retry is part of the initial path.

The overlay is a separately rendered raster image; it does not replace the original. Coordinates/transforms and raw maps support traceability. The current detector does not provide validated disease-specific bounding boxes or lesion segmentation masks.

Current scope is **one original query image**, not one total attached image. Multiple reference/derived images are supported. Multi-view, longitudinal, or multi-figure query tasks currently require an extension or an explicitly disclosed exclusion.

Main implementation: [workflow](../../src/xcortex/core/workflow.py), [agent](../../src/xcortex/core/agent.py), [pipeline](../../src/xcortex/core/pipeline.py), [MedGemma backend](../../src/xcortex/core/backends/medgemma.py), [report contract](../../src/xcortex/report/schema.py), [constraints](../../src/xcortex/report/constraints.py).

## 4. What is implemented and verified

| Area | Observed status | Remaining scientific question |
| --- | --- | --- |
| Orchestration and context | Fixed LangGraph, actual image attachments and provenance, one generation | Whether that context improves answers |
| MedGemma | Official weights downloaded and checked; real short CPU generation; corrected answer-first MCQ decoding and whole-object validation | Useful complete full-context output with the current decoder; accuracy |
| MedSigLIP / retrieval | Real encoding, Chroma indexing/querying, exclusions and persisted-store reopening | Clinical relevance and benefit of the retrieved references |
| AnomalyCLIP | Real CPU map/score/overlay generation and upstream-equation checks | Chest localization, disease coverage and useful visual guidance |
| Evaluation | ChestAgentBench preparation, private answer keys, eligibility checks, scoring and durable per-attempt records | Final cohort and validated comparison conditions |
| Experiment provenance | Source/config/input/index hashes and isolated artifacts | Cloud environment lock, GPU measurements and safe continuation |

Fresh software checks on **2 November 2026**, using `D:\software\cond\envs\xcortex\python.exe`:

- After the Modal/experiment changes, `python -m pytest -q --tb=short`: **343 passed**, one existing PyTorch quantized-tensor deprecation warning, **26.96 seconds**. The earlier audit before these changes passed 287 tests in 96.67 seconds.
- Pyright: **0 errors, 0 warnings, 0 informations**; precise runtime was not recorded.
- No native MedGemma inference was launched during this audit.

The earlier six-file source comparison and 287-test summary are retained in `data/diagnostics/research-status-20261102.json`; they describe the pre-Modal snapshot. Current source changes include actual research conditions, detector grouping/collection, continuation and GPU telemetry. Tests establish software behavior, not clinical efficacy. The real Modal SDK 1.6.3 imported the app definition offline, without invoking remote functions. Current software-check/source-digest summary: `data/diagnostics/modal-preparation-20261102.json`.

Storage-specific checks on **3 November 2026**: **31 focused transfer/hash/public-fetch tests passed**, with **Pyright 0 errors** for the storage code. Actual storage verification used three temporary CPU calls (single-shard probe, public fetch and final all-file hashing), zero GPU calls and no medical-model inference. The initial 4,961,251,752-byte probe took 47.594 seconds including startup; this is a storage measurement, not model latency.

### Model identity

| Role | Current artifact / revision | Interpretation |
| --- | --- | --- |
| Final reasoner | `google/medgemma-1.5-4b-it` / `91850547d9f0b2fdd21aa7c5f4f3d1a8a52c243b` | Checkpoint selected for research; GPU BF16 is the proposed cloud starting precision |
| Retrieval | `google/medsiglip-448` / `9cea28a1a1195f665105faa6e8544c112fd960a4` | Whole-image retrieval encoder, not a diagnostic ground truth |
| Auxiliary aid | Image AnomalyCLIP / `3911738c0867544f545a076ad78f3f11d9ecbfdf`, fixed epoch 15 | Official prompt checkpoint trained on industrial VisA, not a chest-trained universal detector |

Model integrity records: `weights/download_manifest.json`, `data/smoke/weight-verification.json`, `weights/anomalyclip/manifest.json`. Files are local ignored artifacts and may be absent from a fresh clone. Access credentials are not research artifacts.

AnomalyCLIP remains an **initial experimental choice**. Its response score is uncalibrated, and the current chest overlay has not been clinically validated. Decide its final role on separate development data. Do not select checkpoints, thresholds or display styles by looking at final test answers. Anatomical segmenters such as MedSAM/SAM do not automatically identify abnormalities.

### Execution record that must not be overstated

- The historical 28 October BF16 seven-image run returned a structured report after **2540.05 seconds**, but its MCQ choice was null/invalid. The prompt already mentioned the azygos lobe, so that phrase is not evidence of independent discovery. The **9457.8 MiB RSS was an ending sample**, not a measured peak or an enforced process limit.
- Two later original-image CPU runs completed with an incorrect option on one development question. Four full-context INT8 attempts timed out. A partial stream containing the correct letter was incomplete/invalid and is not a successful scored answer.
- The 30 October decoder corrections passed software checks but have not produced a verified new native full-context completion.
- A small matched Gemma3 loader parity test supports correct streaming INT8 conversion in that test architecture. It does not establish preservation of the real 4B model's medical accuracy under INT8.

Detailed evidence: [corrected answer status](../../ANSWER_PIPELINE_STATUS_2026-10-30.md), [experiment ledger](../../experiments.md), `data/diagnostics/medgemma-20261029/`, `data/diagnostics/medgemma-20261030-loader-audit/parity.json`. Older claims of successful diagnosis, bounded peak RAM or a 9x speedup are superseded by those corrected records.

## 5. Benchmark fit

The two previously proposed evaluations were ChestAgentBench and **only a VQA portion of CheXbench**, not two full official benchmark runs. The historical counts of 250 plus 238 questions were proposals, not adopted requirements.

| Candidate | Compatible outcome | Fit with current code | Limitation |
| --- | --- | --- | --- |
| ChestAgentBench | Complex six-choice clinical QA, including diagnosis | Preparation and MCQ scoring exist; eligible single-image tasks fit | No gold tool policy or report-quality score; query eligibility needs auditing |
| CheXbench VQA | Closed Yes/No clinical questions | Needs access, images, adapter and scorer validation | The 238-item task is binary; do not assume every item is sophisticated reasoning |
| CheXbench fine-grained reasoning | Distinguishing similar finding descriptions, including location/severity | A single-image subset can fit after adaptation | Two choices and task-specific labels; this is not free-text reporting |
| CheXbench findings generation | Generated radiological findings compared with reference findings | Needs source access, a report-task adapter and scorer | A different output/evaluation task; some samples supply multiple originals |

ChestAgentBench was introduced to evaluate the MedRAX agent, but its scored endpoint is final-question accuracy. A fixed workflow can be tested on it without changing into an autonomous tool planner. [MedRAX paper](https://proceedings.mlr.press/v267/fallahpour25a.html)

CheXbench covers eight tasks across perception, image-text reasoning and text generation. The revised paper reports **238 VQA items**, **380 fine-grained reasoning items**, and **2,451 findings-generation samples**. Findings summarization is text-only and would not test our image evidence workflow. These are paper-reported task sample counts, not independent patient counts or a verified inventory of the currently gated metadata. [Official CheXagent/CheXbench paper](https://arxiv.org/html/2401.12208)

### ChestAgentBench: available, but final cohort not prepared

Local pinned release: `wanglab/chest-agent-bench`, revision `921e60440927f9893228d843c0206b755744252a`. The preparation records **2,500 questions, 609 distinct source case IDs and 1,346 unique figure paths**. The paper describes 675 curated cases; report the observed released-revision counts separately rather than silently equating these quantities. True patient identifiers are unavailable. [Official dataset](https://huggingface.co/datasets/wanglab/chest-agent-bench)

Current local preparation is `data/benchmarks/chestagentbench/preparations/pilot-v2-seed20261027/`:

- Five development cases, five reserved reference cases, 599 other case IDs reserved.
- Development file: **21 questions**; six use one original image, eleven use two and four use three.
- Only one development query image is currently audited, covering five questions from the same case. Fifteen multi-image questions fall outside current support; the other single-image query is unaudited.
- The ten audited rows cover that query plus nine reference images. The reviewer label is `xcortex_backend_engineer`; this is an engineering eligibility audit, not independent clinical adjudication.

Before final sampling, check modality, required views/prior images, whether supplied context suffices, figure composites and embedded answer cues. Do not drop required images or infer CXR-only eligibility from a chest case title. Exclude unsupported tasks under a declared rule before model scoring. A resulting CXR-only/single-image subset must be reported as a custom subset, with category coverage and exclusions.

The seven capability labels can overlap; do not treat their counts as independent samples. Diagnosis questions are genuine diagnosis-choice tasks, but selecting among supplied alternatives is different from producing an unrestricted diagnostic report.

### CheXbench: not acquired or integrated

The connected Hugging Face account **could not access the gated release on 2 November 2026**; this does not establish that an access application was formally rejected. The public access instructions require CITI verification and relevant source-data agreements. Public Hub metadata identified revision `97fc510924d1d268665e271d30fa1465afa5ca36`; the gated question file was not inspected. Its small metadata file is not the radiograph collection; source images and valid path mappings are still needed. [Access instructions](https://huggingface.co/datasets/StanfordAIMI/chexbench/blob/main/README.md)

The official findings runner uses image input(s) and indication to generate findings, comparing with `section_findings` using a CheXbert F1 scorer. Preserve the permitted indication and image set; a one-image implementation cannot silently discard the second view. [Official findings runner](https://github.com/Stanford-AIMI/CheXagent/blob/main/evaluation_chexbench/axis_3_text_generation/run_findings_generation.py)

Source-image agreements and third-party code/data licenses remain applicable. Do not assume the X-Cortex Apache license covers benchmark assets. Benchmark access, image acquisition, input mapping, eligibility and scoring remain prerequisites.

## 6. Current evaluation choice

The user selected **ChestAgentBench as the sole current benchmark**. Implement and validate this evaluation first; do not obtain CheXbench access, download secondary data or schedule another benchmark as part of the current scope.

For ChestAgentBench, measure both the **detector proposal stage** (using independent finding annotations and matching) and the **final MCQ answer** (using the private official key). These have different denominators and cannot substitute for one another. MCQ answers alone do not supply an exhaustive lesion/finding standard for detector recall.

The earlier CheXbench options in Section 5 are retained as research background only. If later expanding the report-quality claim, revisit a suitable findings-generation task with its own access, eligibility and scoring validation.

Do not add more datasets simply to increase the benchmark count. Optional REVEAL-CXR was discussed historically; it is not selected, acquired or integrated, and is outside this two-evaluation plan.

For budgeting, consider **10–20 disjoint development cases**, then approximately **100–200 independent source cases/questions for primary QA**. These are starting budget proposals, not power calculations or guaranteed sufficient publication samples. Validate eligible counts and use pilot costs plus a prespecified precision/detectable-effect target to choose the final size. Detector screening/matching adds work before the final MedGemma runs.

With four conditions and one generation per task, 100 QA tasks imply **400 generations**; 200 imply **800**, before development or optional controls. Count detector forward passes separately. Count unique cases separately from questions, original images, derived views and reference attachments. The reference collection is not itself an agent evaluation cohort.

## 7. Controlled comparison protocol

Use the same held-out tasks and base MedGemma checkpoint, allowed clinical information, decoding/schema, seed policy and resource limits across conditions. Document additional evidence as the intervention.

| ID | Original input | Retrieved evidence | Anomaly context |
| --- | --- | --- | --- |
| B | Q0 + permitted question/context | None | None |
| R | Same | Actual selected references + declared metadata | None |
| A | Same | None | Q1 + declared detector ledger |
| RA | Same | Same retrieval policy | Same detector/display policy |

The benchmark `condition` argument now configures actual collector switches. Tests verify registry changes and rejection of forbidden image/text evidence. Disabling retrieval removes its images and text; disabling anomaly context removes detector/segmentation outputs. Production defaults remain unchanged; the research runner uses a copied configuration for each intervention. GPU execution of these comparisons is still pending.

Prespecify RA versus B as the main comparison if testing the full framework. R/A comparisons isolate component contributions. Optional matched random-reference or sham-overlay controls can test whether benefits are due to relevant aids rather than additional images/context. Do not claim those mechanisms without the appropriate controls.

For MCQs, freeze a compact answer contract and deterministic scoring. For free-text findings, freeze the requested section and deterministic conversion from the structured output into the scorer's input. Do not change prompts/schemas between conditions or tune them on test outcomes. One initial generation; no answer-aware retries, partial-output repair or best-of-N selection.

### Leakage and reference corpus

The present reference bank has **nine images from five cases**, generic captions and `label=unspecified`. It tests integration; it is not a clinically curated knowledge collection. `patient_<case>` values are case-derived proxies, not verified patient identities.

Choose a documented reference pool and permissible text before final evaluation. Freeze its manifest and labels/reports, exclusion rules, encoder and index. Exclude test cases, target answers/reports, identical images and available same-patient/study matches. Audit near duplicates and cross-benchmark overlap. Do not insert benchmark answer explanations into the model's context. Preserve case-level exclusions when true patient identifiers are missing.

Public foundation-model pretraining overlap is a separate issue from retrieval leakage. Audit published training data for MedGemma, MedSigLIP and the auxiliary checkpoint against selected sources; retain unknown overlap explicitly. Do not claim unseen-patient or contamination-free evaluation without evidence.

### Outcomes and uncertainty

- **MCQ primary:** correct first-attempt choices / all eligible attempted tasks. Invalid, incomplete, timed-out and failed attempts remain in this denominator. Record completion and valid-choice rates separately.
- **Reports:** prespecified clinical-content metrics, with task-appropriate reference processing; ideally add blinded qualified review of important false positives, omissions, laterality errors and unsupported measurements. A generated MCQ explanation is not a reference-scored report.
- **Uncertainty:** paired differences and confidence intervals; resample at the case/patient grouping available. If exactly one independent question per case is selected, a suitable paired binary test can complement the effect-size interval. Repeated questions from one case are not independent patients.
- **Efficiency:** cold loading separately from warm case latency; prefill/decoding and collector stages where observable; tokens, image counts, peak VRAM, host memory, failures and cost per task.
- **Interpretation:** report negative/null effects, category coverage, and completion failures. A statistically uncertain improvement is not established superiority. Subset results cannot be compared directly with full-benchmark published percentages.

Published MedRAX evaluation used retries and response extraction that differ from our one-generation contract. Rerun any direct comparator under a matched declared protocol rather than treating its published score as an identical-condition baseline. [MedRAX experimental setup](https://arxiv.org/html/2502.02673v2)

## 8. Modal implementation and remaining acceptance work

`configs/chestagentbench.yaml` remains the historical CPU profile. New `configs/modal-chestagentbench.yaml` and `infra/modal_research.py` select the separate CUDA research path. See [MODAL_RUNBOOK.md](MODAL_RUNBOOK.md) for the account boundary, volume layout, request templates and later execution commands.

Implemented: explicit named profile/environment guard; allowlisted source packaging; direct dependency pins; three persistent-volume contracts; model/path preflight; Linux index-building function; independent detector collection; bounded batch evaluation; fingerprint-checked continuation without retrying attempted questions; per-case commits; and GPU allocator/timing measurement code. The DenseNet adapter now respects explicit CUDA instead of forcing CPU.

Research account identity, the isolated child launcher and three persistent volumes are ready. The allowlisted 1,383-file / 13,299,733,288-byte transfer is complete, including all 1,346 metadata-referenced benchmark figures. Every returned SHA256/size record matches `temp/modal-storage/assets.json`. Local completion proof is `temp/modal-storage/verification.json`; checked remote receipt `xcortex-research-output:/transfers/20261103T112819954324Z.json` has SHA256 `3f5995093930efd06681b298f2d973000b47f100c44282af98ec82a3f786a3fd`. The bounded CPU hash verifier has no inference dependencies or GPU; an optional full local `--verification readback` path remains available. Remaining: build the research Linux image and resolve its dependency lock, validate one real complete answer, inspect actual devices/precision and resource use, run the disjoint pilot, then freeze the detector group/reference bank/cohort/protocol. Storage verification and offline checks are not medical-model execution evidence.

Modal provides [GPU functions](https://modal.com/docs/guide/gpu) and [persistent volumes](https://modal.com/docs/guide/volumes). Hardware size and paid-run budget should be selected after measuring the complete image package, not from model weight size alone. No GPU runtime, cost or throughput has been measured for this project yet.

## 9. Readiness gates and immediate sequence

| Gate | Current state |
| --- | --- |
| Software regression checks | Passed 2 November after implementation: 343 tests, Pyright 0 |
| Complete corrected native full-context answer | Unverified |
| Modal GPU runner/config/storage | Implemented and SDK-imported offline; account verified; three volumes populated and every planned SHA256/size plus receipt verified; research build/GPU validation pending |
| Actual four-condition interventions | Implemented with software coverage; native GPU comparison pending |
| Detector grouping, raw collection and minimum-subset coverage | Implemented for integrated adapters / reviewed prediction manifests; no real comparison yet |
| Final query cohort and reference bank | Not frozen; current pilot insufficient |
| Other benchmarks | Explicitly deferred by user |
| Final endpoints, uncertainty and budget | Proposed; not frozen |
| Final clinical benchmark results | None |

Order of work: build/preflight the research Linux environment and validate one real completion using the verified stored assets; establish independent detector gold/matching and run the disjoint pilot; choose/freeze the detector group, reference pool, eligible ChestAgentBench cohort and scoring; execute paired final runs; analyze all attempts; write results from saved artifacts. Other benchmarks wait.

Scope choice still needed: retain an explicitly single-original-image paper cohort, or implement and verify multiple original query views before final selection. Do not promise full ChestAgentBench or all CheXbench tasks under the current single-image scope. PDF formatting remains deferred and is not an evaluation gate.

## 10. Paper-writing materials to preserve

Suggested paper framing: **single-generation chest-radiograph reasoning with retrieved visual references and auxiliary anomaly context**. A title and novelty claim are provisional. Review MedRAX and related systems before asserting that fixed evidence collection or component integration is novel.

| Paper element | Required material |
| --- | --- |
| Introduction / related work | Precise clinical task, why evidence may help or mislead, comparison with prior tool-augmented and retrieval systems |
| Methods | Fixed graph, model/checkpoint identities, preprocessing, reference selection, overlay equations/display, prompt/schema and generation contract |
| Data / protocol | Frozen dataset revisions/IDs, access terms, eligibility and exclusion flow, grouping, splits, overlap audit and reference corpus |
| Main results | Paired B/R/A/RA scores with denominators, failures and uncertainty; separate QA and report endpoints |
| Efficiency | Hardware, cold/warm definitions, latency/token/VRAM/cost distributions |
| Error analysis | Missed findings, misleading aids, retrieval copying, hallucinated measurements, schema/timeout failures; selection rules for example cases |
| Limitations | Actual anatomical/view scope, detector domain gap, unknown pretraining overlap, report-evaluation/reviewer limits |
| Reproducibility | Code commit, container/lock, all manifest/config/prompt hashes, scorer version and permitted artifacts |

Each run needs: experiment/protocol ID; purpose (development/final/control); source digest; dataset and question/case/image IDs; input hashes; private scoring-key hash; exact condition; reference IDs/ranks/text/hashes; auxiliary model/map/display hashes; ordered Q/R attachment manifest; exact permitted prompt; decoder/schema settings; actual tokens/devices/dtypes; raw and validated output; failure status; timings/memory/cost; scorer version and scores. Keep private answer contents out of prompts and publish data only as source terms permit.

Use the existing richer run template in [experiments.md](../../experiments.md) as a starting point, updating CPU-era resource fields for GPU execution. Keep development attempts out of the frozen evaluation table.

## 11. Sources, project links and contact routes

Benchmark/model sources were checked on **2 November 2026**. Project links are retained for reference; the public demo was not retested during this research audit. Access is distinct from permission to redistribute.

| Purpose | Source / contact route |
| --- | --- |
| Project source | [Ali-Nadhir/X-Cortex](https://github.com/Ali-Nadhir/X-Cortex) |
| Interface demonstration | [X-Cortex demo](https://x-cortex-demo.chxx8878.chatgpt.site) |
| ChestAgentBench / MedRAX citation | [ICML 2025 / PMLR paper](https://proceedings.mlr.press/v267/fallahpour25a.html), [methods and evaluation](https://arxiv.org/html/2502.02673v2) |
| ChestAgentBench release | [Official Hub dataset](https://huggingface.co/datasets/wanglab/chest-agent-bench) |
| MedRAX questions / data discrepancies | [Official issues](https://github.com/bowang-lab/MedRAX/issues); paper correspondence: `adibvafa.fallahpour@mail.utoronto.ca` |
| CheXbench task definitions / citation | [Official revised paper](https://arxiv.org/html/2401.12208) |
| CheXbench access | [Official Hub page](https://huggingface.co/datasets/StanfordAIMI/chexbench), [access instructions](https://huggingface.co/datasets/StanfordAIMI/chexbench/blob/main/README.md) |
| CheXbench tooling / support | [Official repository](https://github.com/Stanford-AIMI/CheXagent), [issues](https://github.com/Stanford-AIMI/CheXagent/issues) |
| MedGemma model and citation | [MedGemma 1.5 model card](https://huggingface.co/google/medgemma-1.5-4b-it), [1.5 technical report](https://arxiv.org/abs/2604.05081), [official code](https://github.com/google-health/medgemma) |
| MedSigLIP model and citation | [Model card](https://huggingface.co/google/medsiglip-448), [technical report referenced by its card](https://arxiv.org/abs/2507.05201), [official code](https://github.com/google-health/medsiglip) |
| AnomalyCLIP identity / citation | [Official repository](https://github.com/zqhang/AnomalyCLIP), [paper](https://arxiv.org/abs/2310.18961) |
| Modal execution documentation | [GPU](https://modal.com/docs/guide/gpu), [volumes](https://modal.com/docs/guide/volumes) |

No external authors were contacted. Project author name recorded by the repository is **Ali Nadhir**; final author order, affiliations, corresponding-author address, clinical reviewers, funding and venue remain to be supplied rather than invented. Copy final BibTeX from the cited publication/version when assembling the manuscript.

## 12. Decision ledger

| Date | Decision / status |
| --- | --- |
| 24–27 October 2026 | User established mandatory evidence collection, whole-image top-5 retrieval, actual image attachments and one initial generation; selected LangGraph, MedGemma, ChestAgentBench development and initial AnomalyCLIP |
| 30 October 2026 | Corrected decoder software checks passed; local native-model run held; no corrected full-context efficacy result |
| 2 November 2026 | User selected Modal for research experiments; no cloud execution performed yet |
| 2 November 2026 | Fresh software checks passed; this audit reconfirmed lack of final cohort, secondary-data access and actual benchmark ablation switches |
| 2 November 2026, later user clarification | ChestAgentBench only; other benchmarks deferred. Research work-Gmail-owned account context/authentication comes later; build functions before uploads |
| 2 November 2026, architecture clarification | Benchmark-specific high-sensitivity detector pool, development-only selection/pruning, then MedGemma filtering; no fixed universal single detector or guaranteed recall |
| 2 November 2026, implementation | Modal/volume functions, detector collection/grouping, real conditions, continuation, GPU telemetry and reviewed-coverage selection implemented; 343 tests passed, Pyright 0; GPU build/run still pending |
| 3 November 2026, authenticated | Reused existing second-account tokens; profile action-experiment and workspace ali-nadhir1999 verified with Qwen Python. Private project copy ignored; production config unchanged; no compute allocated |
| 3 November 2026, storage preparation | Created research environment and three VolumeFS v2 volumes through the SDK; started allowlisted asset population and bounded read-only CPU hash verification |
| 3 November 2026, storage completed | All 1,383 files / 13,299,733,288 bytes matched the local SHA256/size manifest, and receipt `/transfers/20261103T112819954324Z.json` passed local readback. Three public detector files fetched inside Modal; three total temporary CPU calls, zero GPU calls/inference. Research image and GPU validation remain pending. See [STORAGE_TRANSFER.md](STORAGE_TRANSFER.md) |
| Pending | User validation of final benchmark tasks; single-/multi-image scope; final detector/reference bank; protocol, cohort size, scoring/review and compute budget |

Future updates should record the decision maker, rationale, supporting artifact and affected protocol version. Recommendations in this file do not become adopted results or user-approved final protocol merely by being documented.
