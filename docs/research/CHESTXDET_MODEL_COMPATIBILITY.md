# ChestX-Det model compatibility

Updated **17 November 2026**. ChestX-Det is the selected starting dataset. **MedSigLIP is retrieval-only, never an anomaly/classification candidate.** Following the interface review, DenseNet, ResNet512 and BioViL-T checkpoints were loaded and screened on 20 development training images. The best prespecified union covered 37/39 labelled findings; see the [measured results](CHESTXDET_DETECTOR_SCREEN.md). The vocabulary matrix below describes interfaces, not measured sensitivity.

## Output types must remain distinct

| Task | Native evidence | Suitable candidates |
| --- | --- | --- |
| Image classification | One score per named finding; no lesion coordinates | XRV DenseNet/ResNet, CheXzero; BioViL-T with frozen prompts |
| Reference retrieval | Whole-image embedding and similar labelled training images | MedSigLIP, retrieval-only |
| Object detection / phrase grounding | Label or prompt plus one or more predicted boxes | ChEX prompt detector; requires a new verified adapter |
| Phrase-conditioned spatial similarity | Coarse map conditioned on a finding phrase | BioViL-T; not a calibrated lesion mask |
| Generic anomaly localization | Unnamed anomaly score/map | Current AnomalyCLIP; cannot establish named-disease coverage alone |
| Lesion segmentation | Pixels belonging to a named abnormality | A verified lesion-segmentation checkpoint; none selected here |
| Anatomical segmentation | Lung, heart, bone or other anatomical masks | ChestX-Det's released PSPNet; not a disease detector |

Scores from different models are not interchangeable probabilities. A classifier attribution map is not a detector's native bounding box. Preserve the raw output type, checkpoint, preprocessing, score definition and geometry transform.

## Thirteen-label interface matrix

`H`: named fixed head after naming normalization. `P`: can query that text through a frozen prompt bank, but empirical coverage is unknown. This is **not** a sensitivity table.

| ChestX-Det label | XRV DenseNet-all | XRV ResNet512-all | CheXzero / BioViL-T |
| --- | --- | --- | --- |
| Atelectasis | H | H | P |
| Calcification | — | — | P |
| Cardiomegaly | H | H | P |
| Consolidation | H | H | P |
| Diffuse Nodule | — | — | P |
| Effusion | H | H | P |
| Emphysema | H | H | P |
| Fibrosis | H | H | P |
| Fracture | H | H | P |
| Mass | H | H | P |
| Nodule | H | H | P |
| Pleural Thickening | H (`Pleural_Thickening`) | H | P |
| Pneumothorax | H | H | P |

The 11 matching heads do not imply 11 labels are reliably detected. Do not merge diffuse nodule into generic nodule merely to count coverage. Freeze any synonym/ontology mapping before evaluation. [Dataset labels](https://github.com/Deepwise-AILab/ChestX-Det-Dataset), [actual XRV heads and checkpoints](https://raw.githubusercontent.com/mlmed/torchxrayvision/main/torchxrayvision/models.py).

## Concrete artifacts and readiness

| Candidate | Checkpoint and availability | Project status |
| --- | --- | --- |
| XRV DenseNet | `densenet121-res224-all`; [official weights](https://github.com/mlmed/torchxrayvision/releases/download/v1/nih-pc-chex-mimic_ch-google-openi-kaggle-densenet121-d121-tw-lr001-rot45-tr15-sc15-seed0-best.pt) | Stored, loaded and screened on Modal; configurable per-class operating-point multiplier in the pipeline |
| MedSigLIP | `google/medsiglip-448`; [official card](https://huggingface.co/google/medsiglip-448) | Stored on Modal for **retrieval only**. Encode the query and eligible training-bank images; return relevant reference images with their labels. It is excluded from detector screening and detector-union recall. |
| CheXzero | MIMIC-CXR-trained weights linked by the [official release](https://github.com/rajpurkarlab/CheXzero#model-checkpoints); positive/negative text templates in [inference code](https://raw.githubusercontent.com/rajpurkarlab/CheXzero/main/zero_shot.py) | Not acquired/integrated. Pin one checkpoint or declared fixed ensemble; no native boxes |
| BioViL-T | Both text model and image weights needed; [official image loader](https://raw.githubusercontent.com/microsoft/hi-ml/main/hi-ml-multimodal/src/health_multimodal/image/model/pretrained.py) specifies `v1.0/biovil_t_image_model_proj_size_128.pt` | Acquired, hashed, loaded and screened with 13 positive/negative prompt pairs. The image-level score adapter is separate from any future phrase-map adapter |
| XRV ResNet512 | `resnet50-res512-all`; [official weights](https://github.com/mlmed/torchxrayvision/releases/download/v1/pc-nih-rsna-siim-vin-resnet50-test512-e400-state.pt) | Acquired, hashed and screened; did not improve maximum development union coverage; same two vocabulary gaps |
| AnomalyCLIP | Existing fixed industrial-trained epoch-15 checkpoint; [official implementation](https://github.com/zqhang/AnomalyCLIP) | Integrated/stored; generic map control, not 13-class semantic detector |

XRV ResNet512 and both BioViL-T components subsequently passed downloaded-byte/hash checks and real L40S inference; the result summary records checkpoint hashes. CheXzero's official Drive link is published; its actual acquisition remains untested. Preserve all checkpoint licences and notices separately from dataset terms.

## Boxes and masks: avoid the PSPNet trap

The dataset paper's SAR-Net is a Mask R-CNN-based **lesion** detection/instance-segmentation architecture. However, the inspected official repository only advertises a pretrained **anatomical PSPNet** download; a trained SAR-Net lesion checkpoint was not verified there. PSPNet's code lists anatomical classes including clavicles, scapulae, lungs, hila, heart, aorta and mediastinum. It even contains demo-code defects, so it is not a ready-made 13-class lesion detector. [Paper](https://arxiv.org/html/2104.10326), [released anatomical class list](https://raw.githubusercontent.com/Deepwise-AILab/ChestX-Det-Dataset/main/pre-trained_PSPNet/seg.py).

ChEX offers a separately identifiable DETR-style prompt-box module and a published [stage-3 checkpoint link](https://github.com/philip-mueller/chex#model-checkpoints). Its detector can be considered separately from its text generator, but checkpoint acquisition, legacy environment, geometry and actual outputs must be verified first. It is not yet installed. [Box output contract](https://raw.githubusercontent.com/philip-mueller/chex/main/src/model/detector/token_decoder_detector.py). A generic COCO Mask R-CNN/DETR checkpoint is not a chest lesion model. MAIRA-2 is a generative grounded-report model and is outside the initial deterministic pool; SAM/MedSAM alone does not decide which tissue is abnormal.

## Proposed sequence and overlap

Screen **DenseNet, ResNet512 and a verified CheXzero/BioViL-T adapter** as the named-score pool. Actual acquisition/loading and development coverage must be reported; this is not an established ensemble. Keep AnomalyCLIP as a separately identified generic-map control. Add ChEX only when its box adapter works; do not delay the score-level experiment for unverified segmentation weights. ResNet512 is not a solution to the two missing labels by itself.

MedSigLIP supplies retrieval embeddings and shares the medical image-encoder family used by MedGemma. It provides contextual reference cases, **not detector votes**. [Google model documentation](https://developers.google.com/health-ai-developer-foundations/medgemma/model-card).

The training split contains 3,025 images, not 30,000. `infra/chestxdet_bank.py` creates the existing indexer's CSV format with known finding names in the reference text. Development query filenames and exact source-file duplicates are excluded explicitly; test images never become reference rows. Patient IDs remain unknown, and image-level logical IDs are not claimed as verified clinical studies. Empty annotations stay `unspecified`, not confirmed normal. The generator does not build embeddings or run MedSigLIP; query/index code already uses whole-image embeddings and separately attached reference images.

The generated local manifest `temp/chestxdet-bank/references.csv` contains **3,005** references after excluding the deterministic 20-image training-development screen. It has 2,462 images with at least one named finding and 543 with unspecified clinical status; all 13 finding names remain represented. The accompanying `references.audit.json` records the exact excluded IDs, per-finding counts, source-file duplicate checks and manifest/annotation SHA256 values. No further same-file train/test overlap or training duplicates were found in the acquisition ledger. This is a reference manifest, not a completed embedding index or a patient-overlap guarantee.

Prompt-based candidates must use the same frozen 13-label prompt bank for every image. Never choose the queried disease names from that image's gold labels, boxes or masks; thresholds are developed separately and the real candidate ledger contains model predictions only.

ChestX-Det derives from NIH; both XRV candidates declare NIH training. ChEX's [stage-1 configuration](https://raw.githubusercontent.com/philip-mueller/chex/main/conf/experiment/chex_stage1_train.yaml) trains on MIMIC/Chest ImaGenome and VinDr; its NIH evaluation may still influence model/postprocessing choices. Exact overlap must be audited before calling any result unseen-image generalization. All prompts, thresholds and display policies are chosen on development, then frozen. Ground-truth boxes/masks are scoring references, never ordinary detector evidence. A constructed full-coverage control must be explicitly separate from real predictions.
