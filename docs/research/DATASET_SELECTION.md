# Dataset selection

A useful evaluation case pairs a radiograph with a finding that can be scored without giving the reader the answer choices. The same image must be available to every detector and to the reader.

## What the annotations support

| Annotation | Valid comparison | Limitation |
| --- | --- | --- |
| Image-level normal or abnormal label | Sensitivity and specificity | A correct abnormal call can still name the wrong finding. |
| Explicit positive finding | Agreement with the recorded name | A missing label does not establish absence. |
| Bounding box or polygon | Overlap between a proposed region and the reference | Spatial overlap alone does not establish a correct diagnosis. |
| Multiple-choice question | Agreement with a documented finding when the correct answer unambiguously names it | Distractors are not reliable negatives. Questions about management or prognosis measure a different task. |

## Cohort construction

1. Select studies with the required view and annotation type. Record the dataset revision, image identifier, and available patient and study identifiers.
2. Freeze the vocabulary and accepted synonyms before scoring. Retain distinct findings on multi-label images.
3. Keep inspected cases in development data. Exclude evaluation patients, related studies, and duplicate images from any retrieval bank. Record missing identifiers and unresolved overlap.
4. Use explicit normal labels for false-alarm estimates. Keep unknown or empty annotations separate.
5. Report detector coverage and false alarms separately from the reader's finding accuracy and correct normal answers.

## Dataset roles

[ChestX-Det](CHESTXDET_STORAGE.md) provides spatial annotations for the detector experiments. The [Montgomery County pilot](SPATIAL_PILOTS.md#direct-50-image-binary-pilot) includes explicit normal and abnormal labels for a narrower binary task. The [ChestAgentBench protocol](DETECTOR_SELECTION_PROTOCOL.md) covers question answering and detector coverage.

See the [dataset comparison](DIAGNOSIS_DATASET_REVIEW_2026-11-16.md) and [access review](OPEN_BENCHMARK_ACCESS_2026-11-17.md) for the original selection criteria and sources.
