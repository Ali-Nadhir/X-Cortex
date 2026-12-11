# Research brief: pick the primary benchmark for a recall-controlled detector-union + VLM-filtering study

**Prepared:** 16 November 2026
**Status:** external research brief (paste into a browsing-capable research assistant). Not a protocol, not a result.
**Project:** X-Cortex — https://github.com/Ali-Nadhir/X-Cortex

---

## 0. Instructions to the assistant reading this

You are a research collaborator. Your job is **dataset and literature research**, not method design.

- Do not redesign the experiment, propose new architectures, or propose training a new detector.
- Assume the method in §3 is fixed. Only challenge it if a *factual* constraint makes it impossible on every available dataset — then say so with evidence.
- Verify every dataset claim by fetching the dataset card, paper, or licence page. Cite a URL for each factual claim.
- If you cannot verify a number, write `unverified` instead of guessing.
- Distinguish clearly between: public download, automated/gated acceptance, routine credentialing (CITI/DUA), and manual owner approval with unknown latency.

---

## 1. One-paragraph summary

We are building a chest-radiograph system in which several deterministic abnormality detectors — different architectures, different training distributions — each propose findings for the same image. Individually each has high sensitivity but misses a different subset of cases. Their **union** therefore has much higher candidate recall than any single model; in the limiting experimental condition we construct the candidate set so that it provably contains **every gold-positive finding** for that image. The price of the union is a large number of false-positive proposals. A vision-language model (MedGemma) then reads the original radiograph, plus optionally similar labelled reference cases retrieved by image embedding, and must decide **per candidate** whether it is a true finding or a false alarm, and must **name the primary diagnosis** using canonical terminology. The scientific object is the sensitivity–precision trade-off of that union and whether the VLM can recover precision without destroying the recall the union bought.

---

## 2. The scientific question

**Primary.** Under a candidate set that contains every gold-positive finding by construction, does MedGemma filtering (a) retain a high, pre-declared fraction of true findings and (b) remove a substantial fraction of false positives, compared with the raw union?

**Secondary.**

1. Does image-embedding retrieval of labelled reference cases add anything on top of filtering alone?
2. Does a detector pool selected and frozen on development data retain most of the full-coverage benefit on held-out data?
3. Does MedGemma name the correct primary diagnosis, not merely detect that something is abnormal?
4. Where does filtering fail — sycophancy to the candidate list, hallucination, omission, laterality, ontology mismatch?

**Falsifiable outcome.** A negative result (filter destroys recall, or does not improve precision, or only works when candidates are perfect) is a publishable measurement result. The study is not designed to guarantee a positive finding.

---

## 3. Mechanism, step by step (technical)

Per query image `I0`:

1. **Preserve** the original radiograph untouched. Any overlay is a separate rendered image, never a replacement.
2. **Detector group** `D = {d1 … dk}`. Each detector `di` has a fixed threshold `τi` and returns findings with label, score, and optionally a heatmap or box. Detectors output *image-level* scores today; disease-specific boxes are not yet validated.
3. **Candidate set** `C = ⋃i {label : score_i(label) ≥ τi}`. Every candidate keeps provenance: which detector fired, score, spatial evidence if any.
4. **Retrieval.** `I0` → MedSigLIP-448 embedding → top-k reference images from a bank of *other* studies with known labels/reports. References are separate images, explicitly marked as other patients; the query case and same-patient studies are excluded.
5. **Reasoning.** MedGemma receives `I0`, a ledger of candidates, optionally a detector overlay `Q1`, and optionally references `R1..Rk`. It returns structured JSON: `findings[]` with canonical name, ontology id, status (present/absent/uncertain), location, evidence, confidence; plus `primary_diagnosis`, `answer`, `abstain`, `evidence_used`.
6. **Scoring.** Deterministic validation and scoring against frozen ontology/synonyms. One generation per case. No retries, no partial-output repair, no best-of-N. Invalid, incomplete, timed-out and failed attempts stay in the denominator.

**Two experimental conditions.**

| Condition | Candidate set | Purpose |
|---|---|---|
| **Full-coverage** | all gold positives ∪ detector false positives | isolates the filter: candidate recall is 100% by construction |
| **Frozen pool** | union of development-selected detectors at frozen thresholds | deployment realism; actual held-out union recall may be <100% |

The gap between the two is itself a result.

**Controls.** All-label checklist (every finding offered for every image), shuffled detector labels, random candidate sets, detector-only baseline, oracle filter, and label-only vs overlay variants. These test whether the filter is actually using the image and whether the 100% condition is trivially satisfiable.

---

## 4. Claim boundaries — what this study is NOT

- Not a claim of universal or deployment 100% recall.
- Not a claim that detector ensembles are new.
- Not a claim that a VLM is a validated diagnostic device.
- Not a claim that the system discovers findings outside the declared target ontology.

100% is the **constructed input condition**, reported separately from held-out union recall and from post-filter recall. Any brief or recommendation that collapses these three into one number is wrong.

---

## 5. Why this needs an unusual benchmark

Most CXR benchmarks cannot support this experiment because they give either:

- only positive labels (so precision cannot be measured), or
- only MCQ answers (so per-finding recall cannot be measured), or
- labels without explicit negatives (absence of a label means "not extracted", not "absent").

The full-coverage condition requires **per-finding explicit positives and explicit negatives**, plus a defined universe of findings per case so the all-label control means something.

---

## 6. Requirements

### Hard requirements

| ID | Requirement | Why |
|---|---|---|
| **H1** | Per-image, per-finding labels with explicit positives, covering roughly 12–20 findings that map to a standard CXR detector ontology (CheXpert-14 / TorchXRayVision-18 style). | Detector union and per-finding recall/precision. |
| **H2** | Explicit per-finding negatives — the report or label states absence, not merely omits the finding. | Without this only recall is measurable. |
| **H3** | Scorable diagnosis name for at least a subset of cases (pneumonia, TB, COVID-19, pneumothorax, pulmonary edema, cardiomegaly, COPD, lung cancer, etc.), or a defensible frozen finding→diagnosis mapping. | The user requires diagnosis naming for full credit; abnormality detection alone is partial credit. |
| **H4** | Access within days by one researcher, without an institutional DUA committee, ethics application, or manual owner approval of unknown latency. "Instant" = downloadable with an HF/Kaggle/OpenI account in <24 h; "fast" = ≤1 week automated or routine credentialing. | PadChest-GR manual approval is the current blocker. |
| **H5** | Small enough for a full LLM evaluation: ideally ≤5,000 studies and ≤20 GB; acceptable ≤50 GB; the 300-case slice must be extractable without downloading everything if possible. | Local machine is CPU-only and weak; GPU is Modal-only. |
| **H6** | One frontal image per study, or filterable to one image. | Pipeline supports exactly one original query image. |
| **H7** | Case/patient IDs, for case-disjoint splitting and for excluding query cases from the retrieval bank. | Leakage control. |
| **H8** | Citable provenance: peer-reviewed or widely cited, 2022–2026, licence permitting non-commercial research. | The paper needs a SOTA-adjacent benchmark, not a legacy toy set. |

### Soft preferences

| ID | Preference |
|---|---|
| S1 | Bounding boxes per finding |
| S2 | Free-text reports (for label extraction and reference-bank captions) |
| S3 | Multiple readers / adjudication |
| S4 | Published VLM baselines (MedGemma, LLaVA-Med, Qwen2.5-VL) |
| S5 | ≥20–30% normal studies (needed for the all-label checklist control) |
| S6 | A leftover pool of labelled studies usable as the retrieval bank after the 300-case slice is removed |

### Scoring rubric for candidates

Score each 0–3 and show the weighted total.

| Criterion | Weight |
|---|---|
| Explicit negatives per finding (H2) | 30% |
| Access friction / realistic latency (H4) | 20% |
| Per-finding label coverage and ontology overlap (H1) | 20% |
| Diagnosis-name ground truth (H3) | 15% |
| Size and sliceability (H5) | 10% |
| Provenance and prestige (H8) | 5% |

---

## 7. Already assessed — do not re-propose without new information

Verify current figures; the numbers below are working approximations from prior review.

| Dataset | What it has | Why it is not the first choice | Access |
|---|---|---|---|
| **PadChest-GR** (NEJM AI 2025) | 4,555 studies, 3,099 abnormal + 1,456 normal, ~7,037 positive and ~3,422 negative finding sentences, radiologist boxes, 2 readers | 46 GB; manual BIMCV Google Form approval; B2DROP link; multi-week latency | Manual approval |
| **PadChest** | ~160k images, 174 labels, Spanish reports | Same BIMCV request bottleneck; no explicit negatives without report parsing | Manual approval |
| **ReXVQA** (2025) | ~653k 4-option MCQs, 160k studies; presence 36%, negation 36%; MedGemma baseline ~83% | MCQ format gives no per-finding labels; multi-view studies | HF gated, click-accept |
| **RadRBench-CXR** (2025) | ~59k VQA, 14 CheXpert labels, reasoning chains | JSON public but images come from CheXpert; labels not independent of CheXpert | HF + CheXpert access |
| **ChestAgentBench** (2025) | 2,500 MCQs, 609 cases; already uploaded to our Modal volume | No exhaustive finding labels; explanations are not annotations | Public HF, already local |
| **CXR-LT 2024** | ~377k images, 45 labels, long-tail rare findings | Classification only, no reports; PhysioNet credentialing | PhysioNet |
| **CheXpert** | ~224k images, 14 observations with 1/0/-1, reports | Uncertain label band; registration + gated HF; verify current approval latency | Registration + gated HF |
| **MIMIC-CXR / MIMIC-CXR-JPG** | ~377k images, reports, CheXpert labels, patient IDs | PhysioNet credentialing + CITI training | Credentialed, days |
| **NIH ChestX-ray14** | ~112k images, 14 labels | No explicit negatives; known label noise; weak for precision claims | Public |
| **VinDr-CXR** | ~18k images, 22 findings + boxes, 3 radiologists | PhysioNet credentialing; Vietnamese reports | Credentialed |
| **ChestX-Det** | ~7.8k images, ~13 findings + boxes | Derived from NIH; small; limited diagnosis labels | Public |
| **OpenI** | ~7.5k images (≈3.8k frontal), reports, MeSH terms | Small; labels must be extracted; low prestige | Fully public, no credentialing |
| **CheXbench** | 8 tasks incl. Yes/No VQA and findings generation | Gated with CITI verification; not acquired | Gated |
| **VQA-RAD / SLAKE** | ~3.5k / ~14k QA, small image sets | QA, not per-finding labels | Public |

If one of these is actually the right answer, say so and justify it — do not avoid a dataset merely because it appears above.

---

## 8. Labelling transformations we accept and refuse

**Accept**

- Select frontal, single-image studies; map findings to a frozen ontology with an explicit synonym table.
- Convert explicit positive and explicit negative report sentences into binary labels with a deterministic rule (negation detection + finding lexicon); exclude uncertain or unmapped findings.
- Convert true presence/absence MCQs into binary labels.
- Convert diagnosis MCQs into two tasks: diagnosis-name identification, and per-option "is this the primary diagnosis" (a 0 means *not the primary diagnosis*, not *absent from the image*).
- Balance positive/negative finding instances.

**Refuse**

- Inferring negatives from MCQ distractors.
- Treating unmentioned findings as negative in the primary metric.
- Using test answers to choose cases, thresholds, prompts or detector groups.
- Changing labels after seeing model outputs.
- Extracting labels from LLM-generated explanations inside another benchmark.

---

## 9. Current system state (for feasibility judgement)

- Python package `xcortex`; fixed LangGraph graph `collect → assemble → reason → format`; one generation per case.
- Reasoner: MedGemma 1.5 4B IT (`google/medgemma-1.5-4b-it`), 27B available later.
- Retrieval: MedSigLIP-448 whole-image embeddings, Chroma index, top-5 references.
- Detectors integrated: TorchXRayVision DenseNet (18 labels, image-level scores) and AnomalyCLIP (generic anomaly map, uncalibrated, trained on an industrial dataset — a stated limitation).
- Detectors planned but not integrated: XRV ResNet512, CheXzero, BioViL-T.
- Compute: local machine is CPU-only; GPU runs on Modal (L40S). 13.3 GB of benchmark assets already uploaded to Modal volumes.
- Evaluation harness exists for eligibility, scoring, failure accounting and provenance; no final benchmark has been run.
- 396 tests pass; no GPU benchmark result exists yet.

---

## 10. Deliverables you must return

**D1 — Ranked table.** One row per candidate dataset, columns:

`Dataset | Year / venue | Images | Studies | Findings | Explicit positives | Explicit negatives | Diagnosis labels | Boxes | Reports | Patient IDs | Access type | Realistic latency | Licence | Size | Single-image filterable | Retrieval-bank pool | VLM baselines | Weighted score | Verdict`

**D2 — Top three deep dives.** For each: exact access steps (URL, form, account type), licence terms, label semantics with a concrete example row, split strategy, leakage risks, how to construct the full-coverage condition on it, and how diagnosis naming would be scored.

**D3 — Recommendation.** Primary dataset, fallback dataset, and a third option: build the evaluation set from a public report corpus with our own deterministic label extraction. State which you would choose and why.

**D4 — Prior work.** 5–8 closest papers on detector ensembles, VLM/VLM-as-filter, selective prediction, and retrieval-augmented CXR. For each: what it measured and what it did **not** measure. This defines the novelty gap.

**D5 — Risks.** Label noise, pretraining overlap with MedGemma/MedSigLIP, licensing, access latency, and any dataset that would make the 100%-candidate condition trivial or unmeasurable.

**D6 — Dataset card draft** for the primary choice: one page, in the style of a Hugging Face dataset card.

---

## 11. Rules for your answer

1. Verify before asserting. Cite URLs.
2. Never invent counts, percentages, or access times.
3. Separate "public" from "gated" from "manual approval", and give the realistic latency for each.
4. Do not recommend data we cannot legally obtain or redistribute.
5. If a dataset cannot support explicit negatives, label it **recall-only fallback**, not primary.
6. Prefer 2022+ peer-reviewed provenance, but do not discard a small, well-labelled public dataset purely for prestige — justify the trade-off explicitly.
7. Flag anything that would let a reviewer call the benchmark choice opportunistic.

---

## 12. Specific questions to answer directly

1. Which chest X-ray dataset gives per-finding **explicit positives and explicit negatives** with the lowest access friction?
2. Which one also gives **diagnosis-name** ground truth, not only findings?
3. Which supports a **300-case evaluation slice** plus a leftover labelled pool for retrieval, without downloading the whole corpus?
4. Which has published **VLM baselines** we can cite?
5. Does any existing benchmark already evaluate **noisy candidate set → VLM filtering**? If yes, what exactly did it measure?
6. What minimum sample size is defensible for a **finding-level F1 difference** under a paired, case-clustered design?
7. What is the strongest **honest** SOTA-adjacent framing we can put in the title without overclaiming?
