# Spatial evidence and binary classification pilots

These development runs tested whether a second view with detector annotations changed MedGemma's answers. The later [frozen location experiment](LOCATION_V3_RESULTS.md) removed detector names and scores.

## ChestX-Det cohort

The study used 20 of the 3,025 training images at revision `d82eb07e66aae1423ba2502522bafaf10cdceb0d`. Sixteen images contained annotated findings, including six with one distinct finding. The remaining four had empty annotations and were excluded from the finding accuracy denominator. The 553 test images were reserved. No retrieval was used.

## Detectors and scoring

- `infra/modal_detector_assets.py` downloaded six files through a CPU Modal function, verified lengths and publisher SHA-256 values, and persisted them. The receipt is `temp/chestxdet-spatial/spatial-assets.json`. Paths on the weights volume are `qfae/chest.pth`, `qfae/mae.safetensors`, `vindr_yolov8s/best.pt`, and the three required files in `medsam_vit_b/`. The QFAE checkpoint contained the encoder weights and loaded successfully, so the separate DINO copy was unnecessary.
- `src/xcortex/tools/qfae.py` loads the frozen DINOv2 encoder from the chest checkpoint, reconstructs the X-ray, and compares the original and reconstruction using the authors' separate MAE feature model at three scales. It publishes a continuous map aligned to the original image and a whole-image score. The map is unnamed. Its display scaling does not give a normal/abnormal verdict.
- `src/xcortex/tools/vindr_spatial.py` runs the pinned VinDr YOLOv8s on the image alone at 1024 input size, 0.25 minimum score and 0.7 non-max-suppression overlap. It returns native labels and normalized boxes. Keep the combined `Nodule/Mass` label intact. Only explicit equivalent names such as Pleural effusion → Effusion and Pulmonary fibrosis → Fibrosis count as exact name matches.
- MedSAM ViT-B uses the X-ray and the **actual YOLO boxes**. It reuses the image embedding and decodes box prompts in groups of 16. Each original-size binary mask keeps the ID of the box that prompted it. Mask quality is a MedSAM score, not a second vote for the YOLO diagnosis. Empty masks are recorded as empty and aren't drawn. Dataset annotation boxes do not enter the detector or the MedSAM input.
- `src/xcortex/tools/evidence_fusion.py` makes one combined Q1 from the same image pixels as Q0. QFAE tint goes underneath, MedSAM dashed outlines above it, then YOLO solid rectangles. Distinct B/M/H IDs and labels in Q1 match the text ledger. Hints without a disease name say `Abnormal area`. A linked outline has a parent box ID. DenseNet's saved scores at published settings are verified against the input image hash and contribute text only. Original image bytes, raw rasters, per-model scores and source labels stay traceable.
- `infra/modal_chestxdet_spatial.py` runs the detector, CPU preparation and GPU reasoner stages. Detectors write per-image `Q1.png`, `evidence.json`, `full-proposals.json`, and `rasters.npz`. CPU preparation verifies the saved artifacts, reconstructs the detector text from the saved proposals, and writes `Q1-boxes.png` and `boxes-evidence.json` under `ablation-v1/`. The reduced overlay and ledger preserve YOLO's original box IDs, names and coordinates. The six cases without boxes receive an unmarked second copy in that arm, so the two assisted arms receive the same number of images.
- The reasoner checks both sets of evidence and every X-ray against the saved hashes. It sends Q0 first in all three conditions. In `image_only`, Q0 is the only image. In `boxes_and_named`, Q1 has YOLO rectangles and the text has YOLO and DenseNet predictions. In `detector_evidence`, Q1 also has the QFAE tint and MedSAM outlines, and the text includes these extra proposals. The reasoner sees no retrieval, annotation text, or tool calls. Each answer is one constrained JSON finding from the same vocabulary, including `No abnormality identified`.
- The revised prompt asks MedGemma to form its impression from Q0, use detector output as a cue for a second look, and keep a suggestion only if it has support on Q0. One call receives the original, the marked copy when applicable, and a short list of marks and candidate names. The saved JSON ledgers retain detector scores, thresholds and coordinates for review. The revised prompt leaves those details out of the model input. This design lets MedGemma pick findings outside the marks or absent from the suggestions.
- `infra/chestxdet_spatial_eval.py` reports pairwise case IDs gained and lost. It counts a match against any annotated finding and also scores single-label cases on their own. The four empty cases run through inference and are excluded from match denominators. The reasoner records input image, evidence and prompt hashes, weight-index and backend hashes, GPU and decoding settings. It saves to the volume after each batch. An infrastructure timeout stops the run and leaves the previous batches available for resume. Invalid model answers count separately.

## Spatial pilot results

Run ID `dev20-20261118T210517413871Z`. Modal output volume path `/chestxdet-spatial/dev20-20261118T210517413871Z/`. Local copies are under `temp/chestxdet-spatial/dev20-20261118T210517413871Z/`. The local `example-Q1.png` is the real combined output for `46920.png`, with the YOLO boxes, MedSAM outlines and QFAE tint.

**Detector stage completed** on all 20 cases in 42.2 worker seconds on one L40S. YOLO produced 61 boxes. At least half overlap by box IoU was found for 17/62 annotation records and the location and exact finding name both matched for 4/62. MedSAM returned 60 drawable masks from the 61 boxes. On the same mask-overlap check against the polygons, the original rectangular boxes matched 11/62 and MedSAM masks matched 6/62. Masks added three matches and lost eight on this check. The strongest point of QFAE's map landed in 0/62 polygons. That is the single-peak check, not a measured recall for every part of the full heatmap. Many peaks fell near image edges. Inspect the saved maps and validate the adapter against the original implementation before deciding how to use QFAE.

**CPU preparation completed** on Modal. It verified the 20 originals, the full overlays and ledgers, 61 saved YOLO boxes, 118 saved DenseNet hints, and both MedGemma tensor shards (8,600,277,880 bytes). The preparation receipt is `ablation-v1/prepared.json` under the local output path above.

### First prompt with the full detector ledger

The first MedGemma comparison completed in 67.2 worker seconds on one NVIDIA A100 40 GB. All 60 answers passed validation. The first prompt showed the same images and the full JSON ledger of detector proposals in both assisted arms. Those results are saved at `ablation-v1/reasoner.json`. The 553 reserved images remain outside these runs.

| MedGemma input | Match among annotated cases | Match among single-label cases | Valid answers |
| --- | ---: | ---: | ---: |
| Original X-ray | 7/16 | 1/6 | 20/20 |
| Original, YOLO boxes, and named hints | 5/16 | 1/6 | 20/20 |
| Original and full evidence | 4/16 | 1/6 | 20/20 |

Both assisted versions added one match (`61717.png`) and lost three (`39105.png`, `69385.png`, `69976.png`) compared with the original X-ray alone. The full evidence lost one more match (`46668.png`) compared with boxes and named hints. These five changes were on images with multiple annotated findings.

| Image | Reference findings | Original only | Boxes and names | Full evidence |
| --- | --- | --- | --- | --- |
| `61717.png` | Calcification, Effusion, Pneumothorax | No abnormality identified | Pneumothorax | Pneumothorax |
| `39105.png` | Consolidation, Emphysema | Emphysema | Fibrosis | Fibrosis |
| `69385.png` | Consolidation, Effusion, Nodule | Effusion | Pleural Thickening | Pleural Thickening |
| `69976.png` | Consolidation, Diffuse Nodule, Effusion | Diffuse Nodule | Cardiomegaly | Cardiomegaly |
| `46668.png` | Consolidation, Effusion | Effusion | Consolidation | Cardiomegaly |

### Revised prompt with short hints

The runner reused the same saved X-rays and overlays, MedGemma weights, answer choices, and scoring. The revised instructions apply to all three conditions, so the image-only baseline was rerun. All 60 answers passed validation in 62.5 worker seconds. The result is saved at `ablation-v2/reasoner.json`.

| MedGemma input | Match among annotated cases | Match among single-label cases | Median input tokens, first → current |
| --- | ---: | ---: | ---: |
| Original X-ray | 8/16 | 1/6 | 418 → 439 |
| Original, YOLO boxes, and named hints | 8/16 | 1/6 | 2,270 → 765 |
| Original and full evidence | 8/16 | 1/6 | 3,030 → 801 |

Both assisted versions gained a match on `61717.png`. Its annotations included Effusion and Pneumothorax. The baseline said “No abnormality identified,” boxes and names picked Effusion, and the full evidence picked Pneumothorax. Both lost a match on `45722.png`, whose labels were Atelectasis and Consolidation. The baseline picked Consolidation, and both assisted versions picked Nodule. The arms therefore tied on this cohort. Their scores measure agreement with the saved labels. They cannot show how the model internally weighed each clue.

### What the two changed cases show

- `61717.png` is a credible example of useful evidence. YOLO gave a correctly named Pneumothorax box with 0.645 overlap by IoU. It also proposed Effusion, which is another annotated finding. Both assisted prompts found a recorded abnormality that MedGemma missed with the original alone.
- `45722.png` shows how a useful location can carry the wrong name. A YOLO box overlapped the annotated consolidation at 0.701 IoU, and no YOLO box with the name Consolidation matched. YOLO suggested Lung Opacity and Nodule/Mass in almost the same region. The DenseNet prompt included both Consolidation and Nodule, along with Fracture and Mass. Both assisted runs picked Nodule. This is consistent with a misleading suggestion winning over a valid image interpretation. The observed outputs do not show which hint changed the model's decision.
- The saved ledgers `evidence-61717.json` and `evidence-45722.json` were read back from Modal and matched the original SHA-256 values. For saved overlays and rasters, use the per-case subfolders on the output volume.

### What the existing answers say about binary detection

Collapsed the saved answers after the run. Any disease name counts as an abnormal call. The model originally answered the finding-name question.

| Current prompt | Abnormal calls on 16 annotated positives | Abnormal calls on four images with empty annotations |
| --- | ---: | ---: |
| Original X-ray | 12/16 | 0/4 |
| Original, YOLO boxes, and named hints | 16/16 | 4/4 |
| Original and full evidence | 16/16 | 4/4 |

The assisted versions flagged every image seen. Of the four newly flagged annotated positives, both assisted versions picked a recorded name only on `61717.png`. The other three were `60904.png` (Fracture → Atelectasis), `67563.png` (Consolidation → Diffuse Nodule), and `70945.png` (Consolidation → Atelectasis). The four empty annotations are unverified and cannot provide specificity. This pattern is consistent with improved sensitivity and a shift toward calling more abnormality. The earlier full-ledger run showed the same direction, with 11/16, 15/16, and 16/16 abnormal calls on annotated positives. The current one-name score gives one point at most per image, so it misses changes in how many coexisting findings the model identifies.

## Direct 50-image binary pilot

- The cohort manifest is `temp/binary50/manifest.json`. The results are in `temp/chestxdet-binary/montgomery-binary50-v1/reasoner.json`. Matching volume paths are `/benchmarks/montgomery-cxr/binary50-v1/` on the data volume and `/chestxdet-binary/montgomery-binary50-v1/` on the output volume. `infra/modal_binary_cohort.py` verifies the data and `infra/modal_chestxdet_binary.py` runs the comparison.
- The 50 images come from the NLM Montgomery County release. The cohort includes 25 released normal PA radiographs and 25 abnormal PA radiographs with findings consistent with TB. Selection used a fixed seed over public image IDs before inference. Inputs are 8-bit grayscale with a 1,024-pixel longest edge and unchanged aspect ratio. Opaque file names, score-after-inference, and no retrieval keep the source labels out of the prompts. This is a narrow development cohort. Confirmed patient IDs and all model pretraining overlap are unresolved. [Official NLM dataset](https://lhncbc.nlm.nih.gov/LHC-publications/pubs/TuberculosisChestXrayDatasets.html)
- Same MedGemma 1.5 4B BF16, same explicit binary question and JSON constraint across three inputs. The original image, the original plus its unmarked duplicate, and the original plus the marked copy and short hints. The last arm runs DenseNet, VinDr YOLO, QFAE, and MedSAM at fixed settings. The former ChestX-Det QFAE display scale is frozen for these images. Detector scores, coordinates, and labels behind the marks are saved separately.
- A separate exploratory control uses eight annotated positive X-rays from the older ChestX-Det development cohort. It gives MedGemma two images and identical text in both arms. In the second arm the copy has a correctly placed outline from the reference annotation with the disease name withheld. Treat it as a response to a known-location cue. This comparison cannot establish whether location itself caused a change because the presence of the mark also differs. Its eight positives supply no estimate of false alarms.

### Completed binary results

All 150 Montgomery answers passed validation. The same A100 worker finished the binary comparison and the 16 extra outline-control answers in 168 seconds.

| Input | Abnormal caught | Abnormal missed | Normals correctly cleared | False alarms | Total correct |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original only | 25/25 | 0 | 25/25 | 0 | 50/50 |
| Original plus unmarked duplicate | 24/25 | 1 | 25/25 | 0 | 49/50 |
| Original plus full detector evidence | 25/25 | 0 | 21/25 | 4 | 46/50 |

Against the original alone, evidence gained zero abnormal cases and lost four normal cases. Against the same image repeated, evidence gained the one missed abnormal case and created four false alarms. Readback verified all four false-alarm ledgers by hash. All four had one or more DenseNet disease hints and the QFAE mark labeled `H01 Abnormal area`. Three had YOLO boxes and their MedSAM refinements. One had no YOLO box and still flipped from normal to abnormal. The combined arm cannot attribute the errors to a single detector, a mark, or the added text. QFAE receives no binary decision threshold and produces a response map for every image, so its visible prominence and wording are a concrete issue to isolate.

The reference-outline control scored 8/8 with the clean duplicate and 8/8 with the correct mark. That positive-only subset left zero misses to recover. It gives no estimate of MedGemma's ability to distinguish correct from misleading positions. For a stronger matched location check, NLM publishes a two-radiologist consensus ROI CSV with boxes for all 25 Montgomery positives. Select a harder cohort on an independent development split to avoid tuning on this pilot. [NLM ROI annotations](https://data.lhncbc.nlm.nih.gov/public/Tuberculosis-Chest-X-ray-Datasets/Montgomery-County-CXR-Set/MontgomerySet/montgomery_consensus_roi.csv)
