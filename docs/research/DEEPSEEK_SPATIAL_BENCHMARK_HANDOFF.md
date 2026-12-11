# DeepSeek master prompt for the X-Cortex benchmark

Work in `D:\games and other\temp\X-Cortex`. Take over the **X-Cortex research benchmark**. Your immediate task is to explain the two development experiments and use them to propose the smallest useful next experiment. Read this file, `docs/research/IMAGE_ONLY_DIAGNOSIS_EVALUATION.md`, and the saved receipts. Return your analysis and proposed protocol first. Keep the public demo separate. Explain results plainly with case counts and examples.

## What the user wants

Start with a shared set of X-rays and its known annotations. Give each detector the image alone. A detector can return named findings, unnamed suspicious regions, boxes, or masks. Score the outputs against the saved annotations after inference. Keep a model in the team if it finds useful regions or named findings that the other models miss. The eventual target is full coverage on a defined cohort, with the size and number of extra marks reported. A detector earns its place with measured contribution. It does not need to name a disease.

Only then test MedGemma. Give it the original X-ray and any enabled evidence. It forms its own impression from the original and uses hints to recheck the image. It gives one answer in one inference call. The ChestX-Det pilot asked for one best finding. The Montgomery pilot asks whether any abnormality is present. Keep these endpoints distinct and hold the reasoner, answer format, and decoding fixed within each comparison. A later 27B comparison tests a different model. MedSigLIP is for reference retrieval. Keep retrieval off while isolating the effect of detector hints.

Use the published settings as the first baseline for each detector. Earlier DenseNet threshold experiments are historical sensitivity checks. The prior 60-answer BioViL-T study tested a different problem with disease text prompts and many possible labels per answer. It is not evidence for this detector-first experiment. BioViL-T can be explored separately as an optional whole-image flag using one fixed normal/abnormal pair on confirmed cases. ResNet512 is excluded because its three matches at published settings were all found by DenseNet.

## Architecture in one pass

```text
Original X-ray (Q0)
        |
        v
Collect required evidence in the fixed workflow
  - detector proposals from the image
  - whole-image MedSigLIP retrieval when enabled
        |
        v
Assemble Q0 + marked copy (Q1) + a short hint list + references if available
        |
        v
MedGemma uses Q0 to make the decision in one call
        |
        v
Validate output and score against annotations outside the prompt
```

The main LangGraph workflow is `collect → assemble → reason → format` in `src/xcortex/core/workflow.py`. The offline pilot uses the dedicated Modal runner below. It isolates the MedGemma call, reads saved detector evidence, and skips retrieval. There is no loop for MedGemma to call tools. The marked copy and retrieved cases are supporting evidence for interpreting the original X-ray.

## Data and Modal setup

- Use the research account `action-experiment`, workspace `ali-nadhir1999`, environment `xcortex-research`. Qwen's Modal client is `D:\software\cond\envs\qwen\python.exe`. Existing launchers use `xcortex.cloud.account.child_environment` to select the ignored project credential copy and remove inherited token overrides, then verify workspace identity before touching cloud resources. Preserve that flow. Keep tokens out of outputs and the repo. Leave production `mdark8878` alone. Local tests use `D:\software\cond\envs\xcortex\python.exe`.
- The existing volumes are `xcortex-research-weights`, `xcortex-research-data`, and `xcortex-research-output`. Mount model weights and input images read-only for inference. The runner uses one bounded GPU worker. Use `--gpu auto` to let Modal choose among L40S, L4, and A100 for a new run. Use the same GPU type for a partial-run restart. Reasoner batches are four conversations on a 40 GB or larger GPU and two on L4. Each conversation has its own images and decoder state.
- ChestX-Det is pinned at `d82eb07e66aae1423ba2502522bafaf10cdceb0d` under `/benchmarks/chestxdet/` on the data volume. There are 3,025 train and 553 reserved test images. The detector pilot uses the same 20 training images as the prior pilot, containing 39 unique image/finding pairs and 62 annotated box/polygon records. The 20 include 16 annotated images, of which six have exactly one distinct finding. The other four have empty annotations and should not be scored as normal.
- The 3,005-image retrieval manifest excludes the 20 development images. Its MedSigLIP index is still to be built. Keep retrieval and detector-training splits explicit. Check the model training source for NIH overlap before claiming unseen-image performance. If training a new detector, exclude all development and test cases from detector training.

## What is implemented and verified

- `infra/modal_detector_assets.py` downloaded six files through a CPU Modal function, verified lengths and publisher SHA-256 values, and persisted them. The receipt is `temp/chestxdet-spatial/spatial-assets.json`. Paths on the weights volume are `qfae/chest.pth`, `qfae/mae.safetensors`, `vindr_yolov8s/best.pt`, and the three required files in `medsam_vit_b/`. The QFAE checkpoint contained the encoder weights and loaded successfully, so the separate DINO copy was unnecessary.
- `src/xcortex/tools/qfae.py` loads the frozen DINOv2 encoder from the chest checkpoint, reconstructs the X-ray, and compares the original and reconstruction using the authors' separate MAE feature model at three scales. It publishes a continuous map aligned to the original image and a whole-image score. The map is unnamed. Its display scaling does not give a normal/abnormal verdict.
- `src/xcortex/tools/vindr_spatial.py` runs the pinned VinDr YOLOv8s on the image alone at 1024 input size, 0.25 minimum score and 0.7 non-max-suppression overlap. It returns native labels and normalized boxes. Keep the combined `Nodule/Mass` label intact. Only explicit equivalent names such as Pleural effusion → Effusion and Pulmonary fibrosis → Fibrosis count as exact name matches.
- MedSAM ViT-B uses the X-ray and the **actual YOLO boxes**. It reuses the image embedding and decodes box prompts in groups of 16. Each original-size binary mask keeps the ID of the box that prompted it. Mask quality is a MedSAM score, not a second vote for the YOLO diagnosis. Empty masks are recorded as empty and aren't drawn. Dataset annotation boxes do not enter the detector or the MedSAM input.
- `src/xcortex/tools/evidence_fusion.py` makes one combined Q1 from the same image pixels as Q0. QFAE tint goes underneath, MedSAM dashed outlines above it, then YOLO solid rectangles. Distinct B/M/H IDs and labels in Q1 match the text ledger. Hints without a disease name say `Abnormal area`. A linked outline has a parent box ID. DenseNet's saved scores at published settings are verified against the input image hash and contribute text only. Original image bytes, raw rasters, per-model scores and source labels stay traceable.
- `infra/modal_chestxdet_spatial.py` runs the detector, CPU preparation and GPU reasoner stages. Detectors write per-image `Q1.png`, `evidence.json`, `full-proposals.json`, and `rasters.npz`. CPU preparation verifies the saved artifacts, reconstructs the detector text from the saved proposals, and writes `Q1-boxes.png` and `boxes-evidence.json` under `ablation-v1/`. The reduced overlay and ledger preserve YOLO's original box IDs, names and coordinates. The six cases without boxes receive an unmarked second copy in that arm, so the two assisted arms receive the same number of images.
- The reasoner checks both sets of evidence and every X-ray against the saved hashes. It sends Q0 first in all three conditions. In `image_only`, Q0 is the only image. In `boxes_and_named`, Q1 has YOLO rectangles and the text has YOLO and DenseNet predictions. In `detector_evidence`, Q1 also has the QFAE tint and MedSAM outlines, and the text includes these extra proposals. The reasoner sees no retrieval, annotation text, or tool calls. Each answer is one constrained JSON finding from the same vocabulary, including `No abnormality identified`.
- The current prompt asks MedGemma to form its impression from Q0, use detector output as a cue for a second look, and keep a suggestion only if it has support on Q0. One call receives the original, the marked copy when applicable, and a short list of marks and candidate names. The saved JSON ledgers retain detector scores, thresholds and coordinates for review. The current prompt leaves those details out of the model input. This design lets MedGemma pick findings outside the marks or absent from the suggestions.
- `infra/chestxdet_spatial_eval.py` reports pairwise case IDs gained and lost. It counts a match against any annotated finding and also scores single-label cases on their own. The four empty cases run through inference and are excluded from match denominators. The reasoner records input image, evidence and prompt hashes, weight-index and backend hashes, GPU and decoding settings. It saves to the volume after each batch. An infrastructure timeout stops the run and leaves the previous batches available for resume. Invalid model answers count separately.

## Actual run and results

Run ID `dev20-20261118T210517413871Z`. Modal output volume path `/chestxdet-spatial/dev20-20261118T210517413871Z/`. Local copies are under `temp/chestxdet-spatial/dev20-20261118T210517413871Z/`. The local `example-Q1.png` is the real combined output for `46920.png`, with the YOLO boxes, MedSAM outlines and QFAE tint.

**Detector stage completed** on all 20 cases in 42.2 worker seconds on one L40S. YOLO produced 61 boxes. At least half overlap by box IoU was found for 17/62 annotation records and the location and exact finding name both matched for 4/62. MedSAM returned 60 drawable masks from the 61 boxes. On the same mask-overlap check against the polygons, the original rectangular boxes matched 11/62 and MedSAM masks matched 6/62. Masks added three matches and lost eight on this check. The strongest point of QFAE's map landed in 0/62 polygons. That is the single-peak check, not a measured recall for every part of the full heatmap. Many peaks fell near image edges. Inspect the saved maps and validate the adapter against the original implementation before deciding how to use QFAE.

**CPU preparation completed** on Modal. It verified the 20 originals, the full overlays and ledgers, 61 saved YOLO boxes, 118 saved DenseNet hints, and both MedGemma tensor shards (8,600,277,880 bytes). The preparation receipt is `ablation-v1/prepared.json` under the local output path above. [Modal CPU run](https://modal.com/apps/ali-nadhir1999/xcortex-research/ap-xQnkdwfrh4lTluOLNXVg0T)

### First prompt with the full detector ledger

The first MedGemma comparison completed in 67.2 worker seconds on one NVIDIA A100 40 GB. All 60 answers passed validation. The first prompt showed the same images and the full JSON ledger of detector proposals in both assisted arms. Those results are saved at `ablation-v1/reasoner.json`. The 553 reserved images remain outside these runs. [Modal GPU run](https://modal.com/apps/ali-nadhir1999/xcortex-research/ap-ssHwO6aaOoHYYwx6cmZNtq)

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

### Current prompt with short hints

The runner reused the same saved X-rays and overlays, MedGemma weights, answer choices, and scoring. The revised instructions apply to all three conditions, so the image-only baseline was rerun. All 60 answers passed validation in 62.5 worker seconds. The result is saved at `ablation-v2/reasoner.json`. [Modal GPU run](https://modal.com/apps/ali-nadhir1999/xcortex-research/ap-O6vudffMraBUqufVJAycHm)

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

- Use `temp/binary50/manifest.json` for the cohort and `temp/chestxdet-binary/montgomery-binary50-v1/reasoner.json` for the run. Matching volume paths are `/benchmarks/montgomery-cxr/binary50-v1/` on the data volume and `/chestxdet-binary/montgomery-binary50-v1/` on the output volume. `infra/modal_binary_cohort.py` verifies the data and `infra/modal_chestxdet_binary.py` runs the comparison.
- The 50 images come from the NLM Montgomery County release. The cohort includes 25 released normal PA radiographs and 25 abnormal PA radiographs with findings consistent with TB. Selection used a fixed seed over public image IDs before inference. Inputs are 8-bit grayscale with a 1,024-pixel longest edge and unchanged aspect ratio. Opaque file names, score-after-inference, and no retrieval keep the source labels out of the prompts. This is a narrow development cohort. Confirmed patient IDs and all model pretraining overlap are unresolved. [Official NLM dataset](https://lhncbc.nlm.nih.gov/LHC-publications/pubs/TuberculosisChestXrayDatasets.html)
- Same MedGemma 1.5 4B BF16, same explicit binary question and JSON constraint across three inputs. The original image, the original plus its unmarked duplicate, and the original plus the marked copy and short hints. The last arm runs DenseNet, VinDr YOLO, QFAE, and MedSAM at fixed settings. The former ChestX-Det QFAE display scale is frozen for these images. Detector scores, coordinates, and labels behind the marks are saved separately.
- A separate exploratory control uses eight annotated positive X-rays from the older ChestX-Det development cohort. It gives MedGemma two images and identical text in both arms. In the second arm the copy has a correctly placed outline from the reference annotation with the disease name withheld. Treat it as a response to a known-location cue. This comparison cannot establish whether location itself caused a change because the presence of the mark also differs. Its eight positives supply no estimate of false alarms.

### Completed binary results

All 150 Montgomery answers passed validation. The same A100 worker finished the binary comparison and the 16 extra outline-control answers in 168 seconds. [Modal GPU run](https://modal.com/apps/ali-nadhir1999/xcortex-research/ap-aFSFEFyXEMP3ySGtEW4CHV)

| Input | Abnormal caught | Abnormal missed | Normals correctly cleared | False alarms | Total correct |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original only | 25/25 | 0 | 25/25 | 0 | 50/50 |
| Original plus unmarked duplicate | 24/25 | 1 | 25/25 | 0 | 49/50 |
| Original plus full detector evidence | 25/25 | 0 | 21/25 | 4 | 46/50 |

Against the original alone, evidence gained zero abnormal cases and lost four normal cases. Against the same image repeated, evidence gained the one missed abnormal case and created four false alarms. Readback verified all four false-alarm ledgers by hash. All four had one or more DenseNet disease hints and the QFAE mark labeled `H01 Abnormal area`. Three had YOLO boxes and their MedSAM refinements. One had no YOLO box and still flipped from normal to abnormal. The combined arm cannot attribute the errors to a single detector, a mark, or the added text. QFAE receives no binary decision threshold and produces a response map for every image, so its visible prominence and wording are a concrete issue to isolate.

The reference-outline control scored 8/8 with the clean duplicate and 8/8 with the correct mark. That positive-only subset left zero misses to recover. It gives no estimate of MedGemma's ability to distinguish correct from misleading positions. For a stronger matched location check, NLM publishes a two-radiologist consensus ROI CSV with boxes for all 25 Montgomery positives. Select a harder cohort on an independent development split to avoid tuning on this pilot. [NLM ROI annotations](https://data.lhncbc.nlm.nih.gov/public/Tuberculosis-Chest-X-ray-Datasets/Montgomery-County-CXR-Set/MontgomerySet/montgomery_consensus_roi.csv)

Use these commands to reproduce missing binary-pilot artifacts from the repo root. The launcher reuses verified completed stages.

```powershell
& 'D:\software\cond\envs\qwen\python.exe' infra/modal_binary_cohort.py
& 'D:\software\cond\envs\qwen\python.exe' infra/modal_chestxdet_binary.py
```

## What to analyze and return to the user

1. Rank the likely explanations and name the evidence that supports each. Address noisy or conflicting names, the possibility that the annotated copy itself raises suspicion, the one-name score on multi-finding images, and MedGemma's ability to turn a useful location into a specific diagnosis. Treat model capability as an open question. The strong gain on one case and loss on another constrain the explanation.
2. Analyze the 50-image results against both original-image controls. Report abnormalities caught and missed, false alarms on confirmed negatives, and paired gains and losses. Explain whether evidence improved detection or merely shifted the model to call more scans abnormal. Propose a detector-only binary rule calibrated on a separate development split if the next goal is to measure what reasoning adds. Recommend a broader labeled dataset for a subsequent test and check overlap with development, detector training and retrieval wherever identities can be checked.
3. Analyze the eight-case outline control. Design an equally styled misplaced or neutral outline as a follow-up to distinguish a location effect from the presence of a mark. Keep reference-derived controls distinct from deployable system performance. Explain what to change if verified clues help and real hints do not, and what to test if verified clues are ineffective. Consider unnamed marks versus marks with names to isolate the effect of a misleading label.
4. Explain how exact diagnosis follows binary detection, including how to score coexisting findings. For a later multi-finding task, count true findings found and false names added. Use separate region scores for boxes and masks. Audit QFAE against the upstream preprocessing and a full-map localization measure before increasing its role. Keep, replace, or separate detectors based on which meaningful regions they add and the false alarms they create.

Deliver a short diagnosis of the current experiment, a pilot table showing the inputs to each run and what each run can answer, and criteria for choosing the next detector or reasoner change. Keep the reserved final test for the frozen method.

These commands reproduce preparation and allow recovery with the same GPU type if working from a partial copy of the current results. Run them from the repo root. The launchers select and check the research account themselves:

```powershell
& 'D:\software\cond\envs\qwen\python.exe' infra/modal_chestxdet_spatial.py prepare --run-id dev20-20261118T210517413871Z
& 'D:\software\cond\envs\qwen\python.exe' infra/modal_chestxdet_spatial.py reasoner --run-id dev20-20261118T210517413871Z --gpu A100
```

The first command verifies and reuses the prepared inputs. Start another GPU run only if answers are missing. A fresh checkout also needs the saved `temp/chestxdet-screen/screen.json` from the research output volume at `/detector-screen/chestxdet-dev20-screen-v1/screen.json`. The launcher uses its 20 IDs and input hashes to lock the cohort. Use a separate versioned output for any change to this experiment. Keep the user updated at real milestones and give measured results and exact misses without paper jargon.
