# ChestAgentBench detector selection and coverage protocol

Updated: 2 November 2026. Scope: the first benchmark, **ChestAgentBench only**. This document describes the implemented measurement harness and the annotation/model work still required. No detector-comparison result has been produced.

## Hypothesis and execution boundary

X-Cortex will collect proposals from a benchmark-specific set of detectors before one MedGemma answer. The proposal stage prioritizes sensitivity; MedGemma judges the fallible proposals against the original image and retrieved evidence. Several specialized detectors may complement a broad anomaly model. The number and identities are selected using development data and frozen before evaluating held-out cases.

The aim is high **union coverage** of relevant findings, followed by accurate reasoning, not agreement with every proposal. False positives are allowed as candidates, but must be measured: extra proposals can distract the reasoner and increase context, image count, latency and cost. High detector recall by itself does not establish better final answers.

An all-positive image flag or an unrestricted list of every finding label can achieve trivial sensitivity. Keep image sensitivity, named-finding coverage and spatial coverage separate. If the selected aid is largely a finding checklist, consider a prespecified fixed-checklist/all-positive control to test whether its image-dependent output adds value. Any proposal-count or localization-matching rule belongs to the frozen development protocol.

“100%” must identify its denominator. Covering all annotated findings in a finite development cohort is an observed development result, not a guarantee of capturing every possible chest abnormality. If the full candidate pool misses findings, the harness reports the target unmet rather than inventing coverage or changing the target silently.

## Three distinct endpoints

| Endpoint | Unit and required labels | What does not count |
| --- | --- | --- |
| Image abnormality sensitivity | Positive images identified by a declared image-level abnormality flag | A high score without a frozen operating point; evidence of localization |
| Finding-identity recall | Annotated findings matched to a compatible proposal under an audited rule | Marking any abnormality somewhere in the image |
| Localized-finding recall | Annotated findings matched to spatial proposals under a frozen geometry/review rule | An image-level label or unthresholded heatmap alone |

The implementation supports independently supplied finding matches. It does **not** infer clinical truth or match lesions automatically. A heatmap needs a frozen threshold and region-extraction rule plus a defensible matching procedure before it can establish finding or localized-finding coverage. The chosen matching policy must state thresholds, ontology mappings, geometry conventions and adjudication rules. Merely placing the name `localized_finding` in a manifest does not validate those rules.

ChestAgentBench's multiple-choice answer is not an exhaustive per-image finding annotation, negative finding list, box set or lesion mask. It cannot be repurposed into a claim of full detector recall without additional annotation. Questions about anatomy, relationships or characterization may not require an abnormality proposal at all. Normal anatomical variants also need a deliberate definition in the chosen ontology.

## Implemented harness

Source: [detector_coverage.py](../../src/xcortex/evaluation/detector_coverage.py). It loads explicit typed manifests, validates provenance/identity, computes union coverage, selects a detector subset on development data, and evaluates a frozen selection on held-out data. No native models or cloud resources are invoked by these functions.

### Annotation manifest

`AnnotationManifest` supplies:

- `benchmark=ChestAgentBench`, `benchmark_revision`, `cohort_id`, and `split` (`development` or `evaluation`).
- Versioned `ontology`, `matching_policy` and `matching_level` (`finding_identity` or `localized_finding`).
- Each image's unique `sample_id`, source `case_id`, `study_id`, optional true `patient_id`, SHA256 and annotation source/reviewer.
- `status=annotated` or `unannotated`. Unannotated images cannot carry findings or be called exhaustive negatives.
- Findings with unique per-image `finding_id`, label and optional normalized `box_xyxy` (`x_min,y_min,x_max,y_max`, top-left origin, values in `[0,1]`).
- `findings_exhaustive`, declaring complete findings **for the stated ontology**, not every imaginable disease. Without this flag, unmatched proposals are not automatically false positives and an empty finding list is not an established normal image.

The finding denominator includes every annotated positive finding in this manifest, irrespective of detector scope. Duplicate image hashes are rejected to avoid counting the same image repeatedly. Repeated benchmark questions about one image do not become separate images for detector recall. If more than one image belongs to one case, retain case grouping for later statistical analysis.

### Detector and prediction manifests

`PredictionManifest` contains:

- A detector specification for each candidate: ID, model revision, checkpoint SHA256, scope and an exact `operating_point` dictionary. Record preprocessing, thresholds, class mapping and proposal extraction here; do not hide them as unspecified implementation defaults.
- Exactly one row for each candidate × sample. Missing or unknown rows are rejected. Record absent execution explicitly as `failed`, `unsupported` or `not_run`; it remains a miss against gold positives.
- Completed rows with the original image SHA256, an independent `matching_reviewer`, optional image-level `abnormality_flag`, and proposals.
- Each proposal's unique ID, kind (`image_score`, `finding_label`, `box`, `mask`, `heatmap_region`), optional label/score, and independently assigned `matched_finding_ids`.

An `image_score` proposal cannot claim finding matches. Under `localized_finding`, matched proposals must be spatial (`box`, `mask`, `heatmap_region`). Unknown finding IDs, duplicate rows/proposals and mismatched image hashes are rejected. The matching reviewer must be independent of the answer-generation model; agreement between two models is not automatically clinical ground truth.

These matching IDs and gold annotations are **evaluation data**, never a way of giving MedGemma the correct findings. Detector image outputs used by the agent come from the detector, not gold boxes or this reviewed mapping.

### Exact subset selection

`select_detectors()` accepts development annotations only. For at most 20 preregistered candidate operating points, it enumerates combinations in increasing size and chooses the **minimum number of detectors** meeting the requested gold-finding coverage. Ties use sorted detector IDs, not held-out performance. This is exact minimum cardinality, not a greedy algorithm; it does not minimize runtime, image count, proposal count or false positives.

If the requested target cannot be reached, it selects the smallest subset retaining the full pool's **maximum achievable coverage**, while setting `target_met_on_development=false` and `selection_objective=maximum_achievable_coverage`. A zero-coverage pool can produce an empty selection with a failed target; that must not be interpreted as a valid high-sensitivity ensemble.

Treat threshold variants as separate candidate operating points if comparing them; fitting those thresholds is itself development selection. Limit the search space before evaluation. Do not use a later test failure to add a detector or lower a threshold and keep reporting on the same test set as though the protocol were frozen.

The frozen artifact hashes the development annotations and predictions, selected detector specifications, target, method and selected IDs. It stores development cases, known patients and image hashes for overlap checks. The development report preserves the full-pool union as a **development candidate-pool upper bound**, plus covered/missed finding IDs, per-label coverage, proposal burden and each selected detector's unique marginal coverage. This is not an inference-time oracle or an oracle guarantee on unseen cases.

### Held-out evaluation

`evaluate_selection()` requires `split=evaluation`, matching benchmark revision/ontology/policy, unchanged selected specifications and disjoint case/image/known-patient identities. It revalidates the frozen artifact hash and does not select a new subset. True patient disjointness remains unknown when patient identities are absent; case proxies must not be presented as verified patient IDs.

Outputs separate:

- Finding recall and explicit missed findings; no positive labels means recall is `null`, not zero or one.
- Image-level abnormality sensitivity from supplied flags, with missing image decisions exposed. Missing decisions remain misses for positive images.
- Proposal count per image, unmatched proposals and reviewed false-positive finding proposals **only on exhaustive images for the declared ontology**; with no exhaustive samples that false-positive count is `null`. Duplicated proposals matched to the same true finding do not inflate recall.
- Failed/unsupported/not-run rows, per-label coverage, and each selected detector's unique contribution.

The harness does not calculate clinical confidence intervals or claim statistical independence of lesions. The paper analysis must use the source case/patient grouping, report positive counts and appropriate uncertainty, and evaluate the final MedGemma answers separately. The frozen subset must improve the actual end task to support the full framework claim.

### Evaluate the reasoning filter

`filtering_report(annotations, candidates, detector_ids, final_findings, reasoner_id=...)` compares independently reviewed candidate and final-report finding matches against the same gold IDs. It records true findings retained, true findings lost during reasoning, and additional true findings identified by the reasoner outside the proposals. It also preserves separate proposal/final false-positive burdens on exhaustively annotated images. It does not infer clinical truth from the model's own accept/reject statement or from a correct MCQ letter. This is important: a reasoner can remove false positives while losing a true finding, so final MCQ accuracy alone does not validate the proposed filtering mechanism.

## Commands and minimal example

Prepare annotation/prediction JSON files using the typed schemas. JSON Schema can be generated without any model execution:

```python
from xcortex.evaluation.detector_coverage import AnnotationManifest, PredictionManifest

annotation_schema = AnnotationManifest.model_json_schema()
prediction_schema = PredictionManifest.model_json_schema()
```

An illustrative completed prediction row is:

```json
{
  "sample_id": "development-image-001",
  "image_sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
  "detector_id": "candidate-checkpoint-operating-point-v1",
  "status": "completed",
  "abnormality_flag": true,
  "matching_reviewer": "independent-reviewer-or-audited-matcher-version",
  "proposals": [
    {
      "proposal_id": "candidate-region-1",
      "kind": "heatmap_region",
      "score": 0.42,
      "matched_finding_ids": ["annotated-finding-1"]
    }
  ]
}
```

This is a schema example, not a clinical result. Its score has no implied calibration. The corresponding gold finding must exist in the private annotation file and the declared matching rule must have been applied.

```powershell
python -m xcortex.evaluation.detector_coverage select --annotations data/coverage/development.annotations.json --predictions data/coverage/development.predictions.json --target-recall 1.0 --out data/coverage/frozen-selection.json
python -m xcortex.evaluation.detector_coverage evaluate --annotations data/coverage/evaluation.annotations.json --predictions data/coverage/evaluation.predictions.json --selection data/coverage/frozen-selection.json --out data/coverage/evaluation.coverage.json
```

Existing output files are not overwritten. These commands score prepared annotations/predictions; they do not run a detector or upload anything.

## Work needed before real comparison

1. Freeze the eligible ChestAgentBench cases, images, finding ontology and scope; reserve development versus final evaluation before inspecting model outcomes.
2. Obtain independent finding/localization annotations and adjudication sufficient for the chosen metric. Record whether negatives are exhaustive and include normal/variant cases according to a declared rule.
3. Preregister the practical detector/checkpoint/operating-point candidate inventory, task coverage, training overlap and access/license status. “All detectors” means that declared finite inventory, not every published chest model.
4. Implement or verify each detector runner to export real proposals with hashes and status; map labels consistently. Current coverage tooling is adapter-ready, not evidence that every candidate detector is installed or tested.
5. Run candidates on development data, perform independent matching, select the smallest pool meeting the target if attainable, and freeze it.
6. Evaluate the frozen pool on held-out cases, preserving misses, false positives, cost and uncertainty. Run the same frozen proposals through MedGemma and compare final-answer accuracy with baseline/retrieval/anomaly/combined conditions.

Retain negative results. If full coverage is unattainable, report the observed ceiling and uncovered findings. If many proposals degrade MedGemma's answers, report that tradeoff rather than optimizing the detector metric in isolation.
