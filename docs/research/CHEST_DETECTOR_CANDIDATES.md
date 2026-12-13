# ChestAgentBench detector candidates

Updated: **2 November 2026**. Scope: **ChestAgentBench only**. This is a candidate inventory and testing plan, not a measured leaderboard or a final ensemble selection. No new weights were downloaded and no detector/model inference was run for this review. Published checkpoint links were inspected; their bytes, compatibility and GPU resource requirements remain to be verified when acquired.

## Research objective

The proposed contribution is a two-stage system: collect a sensitive union of fallible finding proposals, then let MedGemma inspect the original radiograph and filter or qualify those proposals. The required detector set can vary by benchmark, but must be selected on a **separate development partition**, frozen, then evaluated on held-out cases. Do not choose the subset using the answers or findings of the final test cases.

Use **candidate-union recall** or **oracle coverage of the fixed candidate pool** with an explicit denominator. An oracle union means a reference finding was covered by at least one member under a prespecified matching rule; it is not an oracle detector deployed at inference time. An observed 100% on a development set is a finite-sample result, not a promise of 100% on the held-out set or all diseases.

Before claiming this result, define which outcome is measured:

| Outcome | Necessary reference | What it does not establish |
| --- | --- | --- |
| Abnormal-image sensitivity | Reliable binary image abnormality labels | Capturing each finding; calling every image abnormal is trivial |
| Finding-label recall | Exhaustive or explicitly scoped per-image finding labels and ontology | Correct localization or detection of separate lesions sharing a label |
| Lesion/localization recall | Expert lesion boxes/masks and a frozen label + overlap/point rule | Diagnosis or full-report correctness |
| Final clinical QA accuracy | Private MCQ answer key | Complete lesion coverage or clinical precision of the detector pool |

ChestAgentBench supplies questions/choices and answers, not an exhaustive lesion annotation set. Its six-choice diagnosis answer is not a list of all visible abnormalities. We therefore need a separate, documented finding/localization annotation exercise on eligible cases to measure the proposed oracle coverage. A supplied source-case diagnosis is not automatically visibly detectable on each supplied radiograph. [Official release](https://huggingface.co/datasets/wanglab/chest-agent-bench), [MedRAX methods](https://arxiv.org/html/2502.02673v2)

## Practical first screening pool

Start with **five candidates**, including two already present, rather than treating every released chest model as a distinct required detector. Screen their marginal coverage and cost; keep only the development-selected subset. Two TorchXRayVision architectures count as two candidates but are not independent clinical opinions.

| ID | Candidate / published checkpoint | Native output | Initial role and integration status |
| --- | --- | --- | --- |
| `xrv_densenet_all` | TorchXRayVision `densenet121-res224-all` | Image-level finding scores | Broad fixed-label baseline; official weights installed and CPU smoke-tested; device-aware collection implemented, native GPU verification pending |
| `xrv_resnet_all` | TorchXRayVision `resnet50-res512-all` | Image-level finding scores | Different resolution/training mix; checkpoint published; not downloaded/integrated/tested here |
| `chexzero` | Official CheXzero MIMIC-CXR checkpoint(s) | Prompted image-level finding similarity/class scores | Contrastive comparator beyond fixed DenseNet labels; published Drive checkpoints; needs pinned adapter, prompt bank and threshold calibration |
| `biovil_t` | `microsoft/BiomedVLP-BioViL-T` plus its actual image checkpoint | Image/text similarity and phrase-conditioned spatial similarity map | A chest-specific spatial-aid candidate; not a turnkey exhaustive lesion detector; new adapter needed |
| `anomalyclip` | Current official epoch-15 image AnomalyCLIP checkpoint | Generic anomaly score and spatial response map | Existing cross-domain aid/control; CPU-tested locally; cannot assign named disease coverage from an arbitrary hot region |

An additional inexpensive comparator is **MedSigLIP zero-shot finding classification**, using the already installed encoder and a frozen positive/negative prompt bank. It shares parameters with retrieval, so its errors are not independent of the retriever. It supplies global scores, not native clinical boxes. Treat this as a sixth candidate only if the experiment budget and explicit comparison justify it. [Official MedSigLIP card](https://huggingface.co/google/medsiglip-448)

### Checkpoint, training and access details

**TorchXRayVision.** The official source publishes DenseNet and ResNet weight URLs and pathology orders. DenseNet-all uses NIH/PadChest/CheXpert/MIMIC/Google/OpenI/RSNA training sources; ResNet-all reports PadChest/NIH/RSNA/SIIM/VinDr and 512-pixel training input. Both expose scores rather than clinical boxes. ResNet metadata has unavailable operating points for some heads; do not assume every named head is usable without checking its training/threshold metadata. [Official model definitions](https://github.com/mlmed/torchxrayvision/blob/main/torchxrayvision/models.py)

Use the official grayscale scaling/cropping/resizing separately for each checkpoint and record those transforms. A different image size alone is not a justified adapter. The library's supplied operating points were not optimized for this study's high-recall target. Preserve raw score semantics and fit prespecified thresholds on development data. The library license distinguishes its Apache-2.0 core from separately licensed baseline subpackages. [Official README](https://github.com/mlmed/torchxrayvision), [license](https://github.com/mlmed/torchxrayvision/blob/main/LICENSE)

**CheXzero.** The authors publish MIMIC-CXR-trained checkpoint links and positive/negative text-pair inference. Use the official Rajpurkar Lab release, not an arbitrary similarly named fork. Freeze the selected checkpoint(s), prompt templates, label vocabulary and ensemble policy before testing. Code is MIT; retain the third-party notices and verify any checkpoint-specific terms on acquisition. Public checkpoint publication does not require downloading its full training dataset merely for inference. [Official repository and checkpoint instructions](https://github.com/rajpurkarlab/CheXzero), [notices](https://github.com/rajpurkarlab/CheXzero/blob/main/NOTICE.md)

**BioViL-T.** Load both text and image models. Merely loading the Hub text model does not load a radiograph detector. The official loader specifies `biovil_t_image_model_proj_size_128.pt` under the `v1.0` model release. The image inference pipeline resizes to 512 then center-crops to 448. Persist every required file in the model volume and adapt the loader so it does not redownload to an ephemeral temp directory on each worker. [Official image loader](https://github.com/microsoft/hi-ml/blob/main/hi-ml-multimodal/src/health_multimodal/image/model/pretrained.py), [transform selection](https://github.com/microsoft/hi-ml/blob/main/hi-ml-multimodal/src/health_multimodal/image/utils.py)

The model uses MIMIC radiographs/reports and PubMed/MIMIC text pretraining. Its phrase maps are conditional on the supplied phrase, so the tested phrase bank and thresholds are part of the detector specification. A map for "effusion" is not independent confirmation that an effusion exists. The card/code are MIT and describe research use; verify all pinned files when packaging. [Official model card](https://huggingface.co/microsoft/BiomedVLP-BioViL-T), [grounding toolbox](https://github.com/microsoft/hi-ml/tree/main/hi-ml-multimodal)

**AnomalyCLIP.** The installed manifest records upstream revision `3911738c0867544f545a076ad78f3f11d9ecbfdf`, industrial VisA prompt training, fixed epoch 15 and `clinical_validation=false`. Preserve its generic score/map output type; it is not a chest-trained all-finding detector. Code is MIT. Its medical-domain experiments do not validate every ChestAgentBench disease or lesion localization. [Official release](https://github.com/zqhang/AnomalyCLIP), local integrity record: `weights/anomalyclip/manifest.json`.

These training-source lists are an initial overlap audit, **not proof of no overlap with Eurorad**. Public case images may appear in other sources. Audit exact/near duplicates, available case/patient identities, and public model training documentation. Unknown foundation-model overlap remains unknown.

## Finding support matrix

This table describes **native interface coverage**, not measured sensitivity. `H` = explicit fixed classifier head; `P` = possible frozen text-prompt query, empirical coverage unknown; `G` = generic anomaly response with no disease identity; `—` = no dedicated head. A label head does not establish anatomical location, lesion count or calibrated disease probability.

| Finding family | XRV DenseNet-all | XRV ResNet-all | CheXzero | BioViL-T | AnomalyCLIP | MedSigLIP optional |
| --- | --- | --- | --- | --- | --- | --- |
| Mass / nodule | H | H | P | P | G | P |
| Pleural effusion | H (`Effusion`) | H | P | P | G | P |
| Consolidation / opacity | H | H | P | P | G | P |
| Pneumothorax | H | H | P | P | G | P |
| Atelectasis | H | H | P | P | G | P |
| Pulmonary edema | H | H | P | P | G | P |
| Cardiomegaly | H | H | P | P | G | P |
| Fibrosis / emphysema | H | H | P | P | G | P |
| Fracture / hernia | H | H | P | P | G | P |
| Support devices / malposition | — | — | P | P | G | P |
| TB, cavitation, bronchiectasis, calcification, lymph nodes, rare entities | No dedicated heads for these exact concepts | No dedicated heads for these exact concepts | P | P | G | P |
| Normal anatomical variants, e.g. azygos lobe | — | — | P | P | G, without disease semantics | P |

Do not credit a generic `G` response as every disease being detected. For example, a hot region that overlaps no adjudicated lesion cannot be matched to all of the case's gold findings. Conversely, normal variants may be relevant to a question without being pathological anomalies at all. Freeze a clinically reviewed ontology and the allowable coarse-to-specific mappings; `lung opacity` should not silently count as correct detection of every specific disease that can cause opacity.

## Spatial specialists and other model families

| Candidate / resource | Why it might help | Why it is outside the first five |
| --- | --- | --- |
| **ChEX** | Text-query-conditioned detector boxes and regional descriptions; official trained-model download is linked | Legacy environment/checkpoint acquisition and geometry adapter need verification. Its prompt detector can be evaluated separately from its text generator. [Official code/weights](https://github.com/philip-mueller/chex), [paper](https://arxiv.org/html/2404.15770) |
| **MAIRA-2** | Grounded findings generation and phrase-to-box output | A 7B generative auxiliary model with gated MSRLA weights; changes the computation and interpretation of a deterministic-detector stage. Phrase grounding needs an input finding phrase; it is not autonomous full recall. Use a separately declared generative-aid condition if selected. [Official card](https://huggingface.co/microsoft/maira-2) |
| **CheXlocalize** | Ground-truth localization data and saliency evaluation tools | A dataset/evaluation resource, not a new independent pretrained universal detector. Attribution maps from classifiers need their own localization validation. [Official repository](https://github.com/rajpurkarlab/cheXlocalize) |
| **MedSAM / SAM / lung segmenters** | Anatomical masks or segmentation of a prompted region | Segmentation alone does not decide abnormality; supplying an oracle lesion prompt would leak the target. [MedSAM](https://github.com/bowang-lab/MedSAM) |
| **CXR Foundation / RAD-DINO embeddings** | Representation features for a supervised head or similarity method | An embedding alone is not a complete anomaly detector. A trained head requires separate training data, labels and frozen validation. CXR Foundation's official card now recommends MedSigLIP for new development. [CXR Foundation card](https://developers.google.com/health-ai-developer-foundations/cxr-foundation/model-card) |
| **VinDr / NIH specialist YOLO, DETR, U-Net models** | Potential boxes/masks for covered lesion types such as nodules, opacity or pneumothorax | Dataset names and architecture names do not identify a reproducible checkpoint. Admit a specialist only after verifying official weights, labels, training split, license and inference pipeline; no particular specialist checkpoint is selected here |

No finite list of public models establishes universal disease coverage. Add a specialist only for a measured development coverage gap or a declared complementary output, not simply because it increases the model count. Keep omitted-finding and unsupported-finding counts visible.

## Experimental procedure

1. Audit the eligible original radiographs and assign case-disjoint development and final evaluation groups. Keep MCQ scoring keys separate.
2. Establish independently reviewed target finding labels and, if claiming localization, boxes/masks. Mark non-exhaustive or uncertain annotations explicitly. Do not use MedGemma's own predictions as the sole gold reference for its candidate pool.
3. Fix each candidate's checkpoint, score meaning, ontology, input/view support and preprocessing. Tune high-sensitivity thresholds/prompt choices on development only. Include ordinary and negative cases, not only dramatic positives.
4. Cache candidate outputs once per image/specification; store failures and input hashes. Deterministic detector screening does not require a MedGemma call for every candidate combination.
5. Compute individual and union coverage. Find the smallest subset meeting the declared development target if possible; otherwise report the achievable ceiling and uncovered findings. Freeze the subset and exact thresholds before running held-out evaluation.
6. Measure held-out coverage and candidate burden with that frozen set. Do not replace failing members using held-out answers. Repeated detector failures remain misses for otherwise eligible reference findings.
7. Supply all permitted proposals/maps to MedGemma with neutral source IDs and original images. Measure whether final reasoning removes false positives **and preserves true positives**. Filtering can reduce recall; it must be measured, not assumed.
8. Compare against the same MedGemma model without detector context, with retrieval held constant. Keep an optional oracle-aid condition separate from the deployed predicted-aid system.

False positives are intentionally tolerated at proposal generation, but proposal burden still matters. Unlimited low-threshold labels or whole-image boxes can make an apparent recall target trivial and overwhelm the reasoner. Report candidates per image, covered findings, false/unmatched proposals where labels are exhaustive, and the full-system precision/recall or clinical-QA outcome. Any cap, NMS, merging or top-score filtering changes candidate recall and must be frozen and evaluated as part of the proposal stage.

## Detector adapter requirements

Existing adapters: `src/xcortex/tools/anomalyclip.py` and `src/xcortex/tools/chestxray.py`. The DenseNet adapter now honors the configured device and supports independent cached collection, but its architecture and preprocessing remain DenseNet at 224 resolution. Changing its weight string does not implement ResNet512. New adapters must honor actual device, architecture, input transformation, verified local checkpoint path and labels. Native GPU validation is pending. The inventory ID `xrv_densenet_all` maps to the integrated runtime backend name `chestxray`; preserve that mapping in reviewed coverage specifications and final request configuration.

Each cached prediction needs detector ID/version/checkpoint hash; threshold/prompt/preprocessing hash; original image hash and dimensions; score type; named candidates if available; geometry/map and transform; execution status and timing. Generic anomaly maps and image-level scores must retain those output identities rather than inventing boxes or masks.

The separate detector-coverage harness and protocol should enforce split/manifest identity, fixed matching decisions, missing/failed output accounting and immutable selected ensembles. Future benchmark-specific detector profiles can reuse that interface. **CheXbench is deferred; it is not part of this first implementation or selection experiment.**
