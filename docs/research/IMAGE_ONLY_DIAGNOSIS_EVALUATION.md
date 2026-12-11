# The detector test comes first

Run each eligible detector on every image in the same set. Give it only the image. Save its output before using the dataset annotations to score it.

**First choice for the detector pool:** models that mark unusual regions on a chest X-ray without using disease names or text comparisons. Keep DenseNet as a separate comparison for named findings. A model's score for deciding whether a whole image looks abnormal does not measure where it points.

| Detector returns | What earns a match |
| --- | --- |
| Abnormal or normal for the whole image | The same image-level answer is confirmed in the dataset. An empty annotation list does not establish normality. |
| A named finding | The same finding name is annotated for the image. |
| A box or mask marked abnormal | The region overlaps an annotated abnormal area. This earns a location match. |
| A box or mask with a finding name | The same region and name earn a named location match. |
| A heatmap | Strongly marked regions can be checked against the same annotations. Use the detector's documented rule for marking regions when it has one. |

Count the findings or locations found by each detector, then count the union. Keep every miss and unmatched proposal. For each task, choose the smallest team whose combined outputs cover the target cases on development, then check it on the reserved test set. Named findings and locations get their own totals.

## What the two image-only classifiers found

Rechecked the saved DenseNet and ResNet512 predictions for the same 20 development X-rays. All 40 input image hashes matched the acquisition ledger. The original annotations give 39 distinct image/finding pairs and 62 box records. These two classifiers produce names and scores only.

| Detector | Published cutoffs | Half cutoffs | Quarter cutoffs |
| --- | ---: | ---: | ---: |
| DenseNet | 28/39 | 33/39 | 35/39 |
| ResNet512 | 3/39 | 8/39 | 14/39 |

Use the **published settings** for the baseline. At those settings DenseNet covers **28/39**, ResNet512 covers **3/39**, and their combination covers **28/39**. The half and quarter settings above record earlier sensitivity checks. At the quarter setting, DenseNet reaches 35/39 and supplies 190 suggested image/finding pairs, of which 155 are unmatched. The four misses mentioned in the earlier discussion apply to that quarter setting. Neither model can name calcification or diffuse nodule, so their vocabulary limits the team to 37/39 even if all supported names were emitted. The 62 box records are available to check detectors that give locations.

**Team decision.** Keep DenseNet as the named-finding baseline. At the published settings, all three ResNet512 matches are among DenseNet's 28, so ResNet512 adds zero hits. Both sets of saved predictions are available for audit.

**Two kinds of miss.** Neither checkpoint has a separate output for calcification or diffuse nodule. An ordinary nodule output is a different label in this dataset. Their training sets may still contain images showing those findings. For other findings the models have a score, and a sufficiently low score can keep a label out of the output.

Reproduce the scoring with `python -m infra.chestxdet_image_only_score`. The report in `temp/chestxdet-screen/image-only-coverage-v2.json` puts the published settings first and records each detector's suggestions and each team's misses. BioViL-T's disease-phrase scores are outside this test. AnomalyCLIP's generic heatmap uses fixed normal/abnormal text embeddings internally. Its chest location accuracy remains unmeasured. No 100%-coverage team is established.

A public VinDr-CXR YOLOv8s checkpoint is a candidate for the box test. Its inference code takes an image and returns names, scores, and boxes, including a calcification class. Diffuse nodule remains a gap. This checkpoint has not been run on the 20 images. [Inference code](https://github.com/NguyenPhanVietNhat/chest-xray-detection/blob/main/src/api/main.py#L59-L73) · [Pinned weights](https://huggingface.co/nguyenphanvietnhat/chest-xray-yolov8-detection/blob/e924f6703fdbf999f2aba6a39c985f3744793f63/best.pt).

## First models to check for unnamed regions

- **QFAE (WACV 2026)** takes the chest X-ray and highlights where its reconstruction differs. The released chest configuration uses a vision-only DINOv2 encoder. The authors' chest result measures whether an image looks abnormal overall. Their supplement shows maps, including responses to image markings. The locations still need to be checked against ChestX-Det's boxes. First candidate with published chest weights. RSNA and ChestX-Det both draw from NIH X-rays, so check training overlap before using the result as independent test evidence. [Paper](https://openaccess.thecvf.com/content/WACV2026/html/Dalmonte_Q-Former_Autoencoder_A_Modern_Framework_for_Medical_Anomaly_Detection_WACV_2026_paper.html) · [Chest configuration](https://github.com/emirhanbayar/QFAE/blob/main/configs/chest.ini) · [Pinned chest weights](https://huggingface.co/ebayar/QFAE-checkpoints/blob/6b6dd71568eb8136c0770e8b83c456278ae3bfd4/chest/last_ckpt.pth).
- **ART-ASyn (WACV 2026)** led the methods compared in its paper for overlap with the drawn COVID-related lung abnormality masks. Its results do not cover all types of ChestX-Det findings. The authors publish training and testing code. We could not verify a released trained checkpoint. [Paper, Table 1](https://openaccess.thecvf.com/content/WACV2026/papers/Cao_ART-ASyn_Anatomy-aware_Realistic_Texture-based_Anomaly_Synthesis_Framework_for_Chest_X-Rays_WACV_2026_paper.pdf) · [Author code](https://github.com/angelacao-hub/ART-ASyn).

QFAE chest checkpoint identified by the public file index: 1,424,674,106 bytes, SHA-256 `c91a10cf84931b9c142d45c0e5134432282a40d8d9a0b551a988474d5ed7ae70`. Neither candidate has been run on our images. Compare where each model points with the annotated regions on the same images. Record how much of the image it marks, so painting most of the image is visible in the results.

## Proposed detector team

- **Find the spots.** Train a chest X-ray box or mask detector using the training split. Map each annotated abnormality to a single class, "abnormal region". Put every case used for development or final scoring outside the detector's training data. Compare this detector with QFAE, which finds unusual regions in a different way. Keep each if it adds useful coverage on the same images. [ChestX-Det boxes and masks](https://github.com/Deepwise-AILab/ChestX-Det-Dataset).
- **Trace the outline.** MedSAM is a medical version of Meta's SAM. It takes an X-ray and a box and returns a mask. Feed it boxes from a detector and compare those boxes with the resulting masks. The dataset's answer boxes stay with the scorer. [MedSAM paper and input format](https://www.nature.com/articles/s41467-024-44824-z).
- **Optional whole-image check.** Try BioViL-T with one fixed pair of descriptions, "Normal chest radiograph" and "Abnormal chest radiograph". Compare its two image-to-text scores. It supplies one image-wide hint and earns no location matches. Its published disease-specific results do not validate this generic pair. Use confirmed normal and abnormal cases to test it. [Microsoft's matching example](https://github.com/microsoft/hi-ml/blob/main/hi-ml-multimodal/test_multimodal/vlp/test_zero_shot_classification.py).

Use MedGemma 1.5 4B for both sides of the first evidence-on/off comparison. A later paired comparison can use Google's vision-capable MedGemma 1 27B, a different release. Keep the set of images and scenarios fixed when comparing what the detector clues add. [Google model card](https://developers.google.com/health-ai-developer-foundations/medgemma/model-card).

## MedGemma comes afterward

1. Run the detector on the X-ray alone. A trained detector can scan for multiple findings in one pass using its built-in labels. The case's known label stays with the evaluator.
2. Give MedGemma the original X-ray and any useful hints the detector actually produced. A named detection can carry its own box or mask. An unnamed heatmap can direct attention to a region. An image-level classifier supplies names as text. Draw location hints on a copy of the image.
3. Ask MedGemma for one best finding for the whole image. It may use the hints and can name a finding the detector missed.
4. Compare the answer with the dataset label. Use the same cases and answer format with and without detector hints. Count how many answers match in each run and which cases changed.

For ChestX-Det, the answer is a named X-ray finding. Use cases with exactly one annotated finding for this single-label comparison. A dataset with a designated primary diagnosis can support the same test. Keep held-out images for final scoring.

The earlier MedGemma results describe a different experiment that used BioViL-T disease-phrase scores. The corrected MedGemma comparison comes after the detector test.
