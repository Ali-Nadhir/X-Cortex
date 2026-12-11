# Presenting detector evidence to MedGemma

Date: **17 November 2026**. Scope: ChestX-Det and the fixed collect -> assemble -> reason -> format workflow. The common schema, combined renderer and graph integration are implemented and software-tested. Their effect on MedGemma answer accuracy is not yet measured.

## Recommendation

Use **both a compact structured text ledger and actual rendered image attachments**. Coordinates alone make the model perform the coordinate-to-anatomy association; painted images alone lose exact scores, model identity and geometry. JSON is serialized into the prompt as text, not supplied merely as an inaccessible filename. Image files are opened and passed as actual multimodal inputs.

Keep the unannotated query view `Q0` first. Retain the original source file separately; the current code's `Q0` is its unannotated normalized display, not a claim of byte-identical raw DICOM pixels. Derived images are explicitly the same query study. Retrieved `R1..Rk` remain separate labelled reference cases and cannot establish a query diagnosis by themselves.

The implemented first version uses **at most one combined detector image**, rather than one image per model: generic fixed-scale responses first, then native boxes and mask contours, labelled with candidate IDs. Classifier-only evidence creates no spatial image. A compact ledger preserves the kind, score type, threshold and source for every proposal. Sources sharing a finding group retain all locations; a group does not assert one lesion. The complete numeric artifacts and transforms remain in the run directory. No ground-truth annotation enters this packet.

## The output types must stay distinct

| Native output | What it establishes | Input to MedGemma |
| --- | --- | --- |
| Image-level classification / disease score | A named whole-image hypothesis at a frozen threshold | Candidate name, source model, raw score, score semantics and threshold in text. Geometry is null; draw no invented lesion box. |
| Labelled object/lesion detection | A model-proposed location and finding identity | Numbered thin boxes on a separate query copy, plus matching candidate IDs and coordinates in the ledger. Several detectors can share one view. |
| Disease-specific segmentation | A proposed lesion's pixel support, if the checkpoint actually supplies semantic lesion masks | Thin mask boundaries or low-opacity fills on a separate view, grouped by finding. Keep masks and disagreement separately recoverable. |
| Anatomical / generic segmentation | A lung, heart, other structure, or unnamed region | Optional anatomical context. It is not automatically an abnormality proposal and does not count as disease detection. |
| Anomaly response / classifier attribution map | A model's spatial response, not necessarily a lesion or disease identity | Separate fixed-scale response view with declared meaning. A thresholded component or enclosing box remains a heuristic derived proposal, not a native detector box or gold lesion. |

The existing DenseNet adapter supplies classification scores. AnomalyCLIP supplies a generic score and response map. Neither currently supplies validated disease-specific lesion boxes. The current SAM2 tool emits unnamed masks; its own payload correctly declares that they are not validated lesion/anatomical labels. See [ChestXRayTool](../../src/xcortex/tools/chestxray.py), [AnomalyCLIP adapter](../../src/xcortex/tools/anomalyclip.py), [segmentation adapter](../../src/xcortex/tools/segmentation.py).

## Rendering several models without overwhelming the image

Current packet: `Q0`, one combined auxiliary view when spatial evidence exists, and all configured retrieved reference images. Future development experiments may compare separate finding-group views if the combined image is crowded. No blank view is made for classifier-only evidence.

Use candidate IDs such as `C01`, not long diagnoses painted across lung tissue. Put the ID-to-label/source legend in adjacent text or image margins. Make colours distinguish findings or mark groups consistently across views, rather than assigning an independent colour to every model. Preserve the visible anatomy, orientation and aspect ratio.

Several segmentation masks can be displayed together as labelled contours. If their boundaries overlap heavily, use additional finding-group views with the same framing instead of blending every mask and heatmap into one opaque colour field. AnomalyCLIP's generic response should not be merged with a disease-specific mask as though they represented the same quantity. A large montage can reduce effective lesion resolution; separately attached views are the starting recommendation, subject to the measured image/token budget.

Deduplicate **presentation**, not clinical truth. Exact duplicate marks may share an ID with all supporting sources listed. If using an overlap-based grouping rule, freeze its class compatibility and geometry threshold on development data. Do not average incomparable scores, merge conflicting labels or suppress different lesions merely because their boxes overlap. Preserve every raw candidate and its provenance. Standard NMS can discard proposals, so it is not automatically appropriate for a stage whose objective is candidate recall.

A crowded case should paginate spatial views deterministically. If a hard image budget prevents showing every spatial proposal, preserve all candidates in text and record the omitted visual IDs; do not claim the rendered packet contains full spatial coverage. Determine this policy on development data before final evaluation.

## Geometry and storage contract

For spatial outputs, retain native coordinates and the full resize/crop/pad/flip transform. In the common ledger use `box_xyxy_norm = [x_min/W, y_min/H, x_max/W, y_max/H]` on `Q0`, top-left origin, with original display width/height and orientation recorded. Distinguish `xywh` from `xyxy`; inverse-map detector crops before rendering. Image-left is not automatically patient-left. Without known orientation, do not infer clinical laterality from horizontal coordinates alone.

Save raw per-model scores, boxes, binary masks, float maps and hashes as artifacts. MedGemma sees only the selected text and rendered images: a `.npy` path or a JSON artifact URL does not make its bytes visually available. Avoid serializing full polygon/pixel arrays into the prompt; retain those arrays for scoring and provide candidate IDs, compact geometry and rendered boundaries instead.

Minimal classifier-only example below uses an **illustrative score**, not an actual prediction. Spatial fields remain null because a classifier does not provide them:

```json
{
  "query_image_id": "Q0",
  "candidates": [
    {
      "candidate_id": "C01",
      "canonical_label": "Pleural effusion",
      "kind": "image_level_classification",
      "sources": [
        {
          "evidence_id": "TRI-1",
          "detector_id": "xrv_densenet_all",
          "native_label": "Effusion",
          "score": 0.42,
          "score_type": "uncalibrated_sigmoid_score"
        }
      ],
      "box_xyxy_norm": null,
      "mask_artifact": null,
      "visual_mark_id": null
    }
  ]
}
```

The full artifact also needs checkpoint/configuration hashes, threshold, input hash and transforms. These are omitted from the example for readability. A source score is not MedGemma's confidence, and low/missing detector evidence does not establish normality. Ground-truth labels, boxes and masks used for evaluation must never enter this real-detector packet. A separately declared constructed-coverage condition must preserve its own provenance and hide truth status from the reasoner.

## Research basis and limits

Google's MedGemma 1.5 documentation describes longitudinal CXR interpretation and simultaneous whole-slide patches, supporting exploration of multiple image inputs. It does not validate this particular original/overlay/reference packet. The current Hub card also retains a broad limitation about multi-image evaluation, so generic multi-image support must not be presented as evidence that our configuration is effective. [Official 1.5 card](https://developers.google.com/health-ai-developer-foundations/medgemma/model-card), [Hub card](https://huggingface.co/google/medgemma-1.5-4b-it).

Set-of-Mark studies marked regions, masks and boxes with speakable identifiers for GPT-4V. SCAFFOLD studies visual coordinate anchors for general spatial reasoning. They motivate an ID-linked visual/text interface, but neither establishes the best rendering or diagnostic performance for MedGemma on CXR. Contours, opacity, grouping and image count above are engineering proposals to compare on development data, not reported clinical findings. [Set-of-Mark paper](https://arxiv.org/abs/2310.11441), [official implementation](https://github.com/microsoft/SoM), [SCAFFOLD paper](https://arxiv.org/abs/2402.12058).

A small presentation comparison can hold raw candidates fixed and vary ledger-only versus ledger plus derived views. Inspect answer quality, true-candidate retention, prompt length and visual occlusion before freezing the format. This tests presentation without changing the fixed one-generation architecture.

## Implemented interface and remaining evaluation

- [evidence_fusion.py](../../src/xcortex/tools/evidence_fusion.py) validates typed proposals and normalizes classification, native detection, segmentation and generic response-map outputs. It groups candidate presentation without dropping source proposals or averaging their scores. Exact duplicate display marks are deduplicated. Generic maps keep unknown semantics and a declared fixed display scale.
- [detector_evidence.py](../../src/xcortex/core/detector_evidence.py) bridges the actual tool outputs, reads registered numeric artifacts without pickle, saves the complete candidate JSON and builds one combined overlay. Unnamed SAM2 masks retain unknown semantics. Unsupported outputs remain visible through their original interface rather than silently disappearing.
- [workflow.py](../../src/xcortex/core/workflow.py) keeps Q0 and every reference, replaces recognized per-model overlays with the combined view and calls the reasoner once. [messages.py](../../src/xcortex/core/messages.py) supplies one compact proposal ledger while retaining source triage and measurement values; raw source payloads remain in the result for audit.
- [medgemma.py](../../src/xcortex/core/backends/medgemma.py) opens those paths and passes their image pixels to the processor. Raw map/mask arrays are retained by the pipeline but are not automatically attached as images.
- [schema.py](../../src/xcortex/report/schema.py) currently requests prose findings and an impression. It lacks the planned canonical-label/ontology and per-candidate present/absent/uncertain contract. Its MCQ-specific schema caps findings at two; do not reuse that cap or supplied options for the new multi-abnormality naming task.

These gaps are identified for subsequent implementation. This review changed documentation only.
