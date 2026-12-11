# Benchmark access and detector fit

Checked **17 November 2026**. User priority: a credible benchmark used by current models, with recognizable abnormality names and no credentialing/manual-permission delay. This is an access review and recommendation, not a newly adopted dataset or result. Only public documentation, annotation metadata and archive headers were read; no image archives were downloaded or cloud jobs started.

## Recommendation under the access constraint

**ChestX-Det is the leading practical candidate.** The official release supplies named abnormalities and spatial annotations, and its image archives are directly accessible. Most categories have an existing XRV counterpart; that is vocabulary compatibility, not measured sensitivity. It supports abnormality naming rather than a uniquely ranked etiological diagnosis. [Official release](https://github.com/Deepwise-AILab/ChestX-Det-Dataset).

Live unauthenticated HEAD checks of the official HTTPS archives returned HTTP 200:

| File | Bytes |
| --- | ---: |
| [Training images](https://resource.deepwise.com/ChestX-Det/train_data.zip) | 1,219,964,333 |
| [Test images](https://resource.deepwise.com/ChestX-Det/test_data.zip) | 222,502,111 |

Total: 1,442,466,444 bytes, approximately 1.44 GB. Header access does not establish downloaded archive integrity.

An independent count of the public [training JSON](https://raw.githubusercontent.com/Deepwise-AILab/ChestX-Det-Dataset/main/ChestX_Det_train.json) and [test JSON](https://raw.githubusercontent.com/Deepwise-AILab/ChestX-Det-Dataset/main/ChestX_Det_test.json) gives:

| Distinct annotated labels per image | Training | Test |
| --- | ---: | ---: |
| Zero | 547 | 64 |
| One | 843 | 118 |
| At least two | 1,635 | 371 |
| Total | 3,025 | 553 |

Empty annotations are not automatically exhaustive normal labels. A limited agent evaluation can include multi-abnormality cases; a large deterministic-model dataset does not require running the agent on every image. Sampling and accepted answer sets must be declared before model outcomes are examined.

The 13 categories include 11 names compatible with XRV after basic naming normalization. Calcification and diffuse nodule need complementary evidence or a justified matching policy; generic nodule is not automatically equivalent to diffuse nodule. No 100% coverage has been demonstrated. [Actual XRV labels](https://raw.githubusercontent.com/mlmed/torchxrayvision/main/torchxrayvision/models.py).

The release is older, but contemporary papers still use it: [Foundation X, WACV 2025](https://openaccess.thecvf.com/content/WACV2025/papers/Islam_Foundation_X_Integrating_Classification_Localization_and_Segmentation_through_Lock-Release_Pretraining_WACV_2025_paper.pdf) and [LeADER, WACV 2025](https://openaccess.thecvf.com/content/WACV2025/papers/Haghighi_Learning_Anatomy-Disease_Entangled_Representation_WACV_2025_paper.pdf). This establishes ongoing benchmark use, not that our adapted diagnosis endpoint is identical to their classification/localization/segmentation evaluations or that X-Cortex is state of the art.

Its NIH origin overlaps the existing detector's declared training sources. Exact image/split overlap needs auditing before external-generalization claims. Patient IDs are absent from these JSON files and filenames are renumbered, so their patient-disjointness cannot be independently established from this metadata. Preserve the [repository licence](https://github.com/Deepwise-AILab/ChestX-Det-Dataset/blob/main/LICENSE) and underlying [NIH attribution](https://docs.cloud.google.com/healthcare-api/docs/resources/public-datasets/nih-chest#license_and_attribution); they are distinct provenance records.

## Two alternatives

**NIH with Google's expert labels:** the 810-image PA subset provides 14 finding labels and normal/abnormal decisions. Labels are obtained through a self-service survey; the form states a download link is provided after submission. This is not CITI credentialing or a documented owner-approval queue. The form was inspected, not submitted. NIH supplies public image archives; Google's image mirror is Requester Pays. The separate four-finding release contains 4,374 images and must not be confused with the 810-image subset. [Official documentation](https://docs.cloud.google.com/healthcare-api/docs/resources/public-datasets/nih-chest), [survey](https://docs.google.com/forms/d/e/1FAIpQLSdq2XB2YYmtOvUyDFPdOK4HsiDDJ3hV1mh_LZEViysrZsTMjA/viewform).

**RSNA Pneumonia Challenge:** RSNA itself supplies direct public image/annotation links; Kaggle is not mandatory. The adjudicated image archive returned HTTP 200 unauthenticated and reports 3,978,753,654 bytes. This is a narrow opacity/pneumonia task, not a broad multi-abnormality benchmark. Research and other permitted uses require the stated attribution. [Official downloads and terms](https://www.rsna.org/artificial-intelligence/ai-image-challenge/rsna-pneumonia-detection-challenge-2018).

## Why yesterday's recommendations change

Full [VinDr-CXR](https://physionet.org/content/vindr-cxr/1.0.0/) requires PhysioNet credentialing, CITI and a DUA. [CheXbench](https://huggingface.co/datasets/StanfordAIMI/chexbench/blob/main/README.md) requires CITI evidence and manual Hub approval; its source images are separate. Both remain scientifically relevant; neither meets a strict no-special-permission constraint through those routes. The Kaggle VinBigData competition has a different, reduced label inventory and is not a substitute for the full VinDr diagnostic release.

Recent branding is insufficient: [WHO-CXRBench's official preview](https://github.com/LyxDLiI/WHO-CXRBench) contains no source images or image paths and says the controlled-access release is being prepared. REVEAL-CXR's executable image-download access remains unverified. No new 2025-2026 benchmark was verified here to simultaneously satisfy ungated images, established diagnostic VLM comparisons and broad detector compatibility.

Later on 17 November the user adopted ChestX-Det as the first experiment. Direct Modal acquisition and independent file/receipt verification are complete; see [the storage record](CHESTXDET_STORAGE.md). Detector overlap review, dataset/output adapters, development/evaluation/reference partitioning and inference remain pending. ChestAgentBench is retained for a later adapted task.
