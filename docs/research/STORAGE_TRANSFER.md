# Modal research storage transfer

Date: 3 November 2026. Workspace: `ali-nadhir1999`; credential profile: `action-experiment`; environment: `xcortex-research`.

Three **VolumeFS v2** volumes were created through the SDK, without the website:

| Volume | Stored assets |
| --- | --- |
| `xcortex-research-weights` | MedGemma 1.5 4B, MedSigLIP, AnomalyCLIP prompt/backbone, TorchXRayVision DenseNet and download manifests |
| `xcortex-research-data` | All 1,346 metadata-referenced ChestAgentBench figures, pinned metadata/provenance, development inputs/audit/private answer key and request templates |
| `xcortex-research-output` | Transfer receipt; later reference index and experiment outputs |

The completed transfer contains **1,383 files / 13,299,733,288 bytes**: 27 weight files and 1,356 data files. Every stored file matched its prepared local SHA256 and size. The pinned 822,949,819-byte figure ZIP passed SHA256 validation before extraction. Its 20,713 archive entries include unrelated figures; only the 1,346 benchmark-referenced images are included. All 21 existing pilot images matched the archive bytes. Source assets were preserved; extraction remains under the ignored project `temp` directory.

MedGemma and MedSigLIP were uploaded from the existing local weights. Three public detector files were downloaded directly inside Modal: AnomalyCLIP `epoch_15.pth`, CLIP `ViT-L-14-336px.pt` and the TorchXRayVision DenseNet checkpoint. Each public download matched the same expected SHA256/size before staged publication; the final all-file verifier checked these files again. Their sanitized download proof is `temp/modal-storage/public-fetch.json` (`downloaded_files=3`, `failed_files=0`). No Hugging Face credentials were sent to that public-fetch function.

## Verification contract

`src/xcortex/cloud/assets.py` builds an explicit allowlist and records each source/destination, byte count, SHA256 and modification time. It excludes credentials, hidden Hub caches, CPU offload files, unrelated figures, archives and Windows Chroma databases.

`infra/modal_storage.py` uses the existing Qwen SDK in an isolated child. It verifies the workspace first and removes inherited credential overrides. Uploads use `force=False`. Existing files are skipped only as upload operations: their contents must still pass verification, so a same-size wrong file is rejected rather than trusted or overwritten.

The default `--verification cpu` method uses `infra/modal_storage_hash.py`: one temporary, bounded CPU function mounts exactly the weights and data volumes read-only and hashes every planned regular file in chunks. Actual SHA256 and byte counts must match the local manifest, both inside the verifier and in the client result check. The function uses a standalone Python 3.10 standard-library image matching the Qwen client, one CPU, 512 MiB RAM, a 600-second timeout, no retries and automatic shutdown. Source inclusion is disabled; only the self-contained serialized function and remote asset identities are sent. No credentials, local source directories or model inference dependencies are included. No GPU or medical inference is started.

The alternative `--verification readback` method streams every planned file through `Volume.read_file()` to the local client and checks the same SHA256/size values. It avoids a verifier container but downloads the full asset set. Volume listing alone supplies no SHA256 and is insufficient for either method.

The operation writes progress, per-file verification records and a receipt under `temp/modal-storage/`. After all asset checks, the initial receipt has `state=files_verified`; completion requires that receipt to be written to the output volume and read back by the local client with a matching SHA256/size. Only then does the local record become `state=complete` with `receipt_path` and `receipt_sha256`. A running upload, SDK acknowledgement or intermediate receipt is not a completed verification result.

## Commands

The 3 November transfer is complete. Run at most one writer against a transfer plan; these commands support later preparation, resumption or re-verification.

```powershell
$modalPython = 'D:\software\cond\envs\qwen\python.exe'
# Idempotent storage creation in the verified research workspace:
& $modalPython infra/modal_storage.py init
# Upload absent files, then hash all stored contents in one CPU-only function:
& $modalPython infra/modal_storage.py upload --verification cpu
# Recheck every stored file without changing model/data contents:
& $modalPython infra/modal_storage.py verify --verification cpu
# Alternative: hash full streamed readback on the local client:
& $modalPython infra/modal_storage.py verify --verification readback
```

These commands reuse `temp/modal-storage/assets.json`. The local-only preparation call is `prepare_assets(project_root, project_root / 'temp/modal-storage')`; preserve its output before transferring. Each transfer child has finite time limits. Partial runs can be restarted: completed remote files are verified and retained, absent files are uploaded, and conflicts stop rather than overwrite.

This is file-transfer verification, not model inference, dataset eligibility review or a scientific result. The development/reference fixtures remain integration data; the final reference bank, reviewed finding labels and evaluation cohort still need selection. No GPU execution belongs to this storage step.

## Execution state

Completed on **3 November 2026** in workspace `ali-nadhir1999`, environment `xcortex-research`. Local proof `temp/modal-storage/verification.json` has `state=complete`, **1,383 verified files / 13,299,733,288 verified bytes**, and complete per-file SHA256/size records matching `temp/modal-storage/assets.json` exactly.

The independently checked receipt is `/transfers/20261103T112819954324Z.json` in `xcortex-research-output`; its SHA256 is `3f5995093930efd06681b298f2d973000b47f100c44282af98ec82a3f786a3fd`. The client read back this receipt successfully before recording completion.

The storage step used **three temporary CPU function calls**: an initial single-shard hash probe (4,961,251,752 bytes, 47.594 seconds including startup; proof `temp/modal-storage/cpu-preflight.json`), one three-artifact public fetch, and the final complete hash verification. It used **zero GPU functions and no medical-model inference**. The final receipt's `cpu_verification_functions_started=1` counts its own final verification run, not the earlier probe or fetch. Focused storage transfer/hash/fetch checks passed **31 tests**, with **Pyright 0 errors** for the storage code.

The research inference image, real GPU full-context completion, final reference bank, detector selection and frozen evaluation cohort/protocol remain pending. Completed storage verification is not a model-quality or benchmark result.
