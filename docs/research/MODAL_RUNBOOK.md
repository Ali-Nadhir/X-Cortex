# Modal research jobs

Use the research launchers for isolated batch jobs. The public application's [on-demand tools](../../deployment/modal_tools.py) run separately.

## Environment

Run commands from the repository root with the intended Modal client environment active. The launchers use the same Python executable for the child process. The [account guard](../../src/xcortex/cloud/account.py) checks the expected profile, configuration path, environment and workspace before a job can start. The checked-in values identify the original research workspace. Forks must set their own expected identity before using the launchers.

The isolated child ignores inherited token and OAuth overrides. The guard reads the project-local profile from `.secrets/experimental_modal.toml`. Keep credentials outside version control. Verify the workspace before running jobs that allocate compute.

```sh
python infra/modal_account.py verify
python infra/modal_account.py modal -- volume list
```

## ChestX-Det

The [acquisition record](CHESTXDET_STORAGE.md) documents the dataset revision, image archive hashes and file counts. The [spatial pilots](SPATIAL_PILOTS.md) describe the development runs.

```sh
python infra/modal_chestxdet.py fetch
python infra/modal_chestxdet.py verify
```

## ChestAgentBench batch functions

`infra/modal_research.py` defines a batch app named `xcortex-research`:

| Function | Purpose | Resources |
| --- | --- | --- |
| `preflight` | Validate uploaded request paths, selected model identities and tensor-file completeness | CPU; does not load medical models |
| `build_reference_index` | Encode references and build Chroma at stable Linux paths | One L40S |
| `collect_detectors` | Cache one selected detector's raw scores/maps/proposals without MedGemma | One L40S |
| `run_experiment` | Run bounded, audited questions through an explicit research condition | One L40S |


The CUDA configuration is in [modal-chestagentbench.yaml](../../configs/modal-chestagentbench.yaml). The image includes the Python package, project metadata, license, and cloud configuration. The data and weights come from separate volumes.

## Persistent storage

| Volume | Remote mount | Contents |
| --- | --- | --- |
| `xcortex-research-weights` | `/xcortex/weights` | Pinned model directories, detector checkpoints and download manifests |
| `xcortex-research-data` | `/xcortex/data` | Original images, cohort requests, reference manifests and private scoring keys |
| `xcortex-research-output` | `/xcortex/output` | Linux reference index, raw proposals/maps, answer artifacts, logs and provenance |

```sh
# Idempotently create/confirm the isolated environment and volumes:
python infra/modal_storage.py init
```

App definitions use `create_if_missing=False`; importing them does not create these resources. Existing weights can be uploaded once, avoiding repeated Hub downloads. Model reads still use Modal's distributed storage/network and local caching; a persistent volume does not mean physically network-free storage.

The expected weight layout is:

```text
/xcortex/weights/
  download_manifest.json
  hf/google__medgemma-1.5-4b-it/   # complete config/tokenizer/processor/tensor files
  hf/google__medsiglip-448/
  anomalyclip/epoch_15.pth
  anomalyclip/ViT-L-14-336px.pt
  anomalyclip/manifest.json
  torchxrayvision/<official densenet checkpoint filename>
```

The pinned model IDs/revisions are checked against the uploaded download manifest. AnomalyCLIP verifies hashes in its loader. CPU preflight does not establish successful inference or exhaustively rehash every HF tensor file; preserve the verified local integrity records and verify transfer contents before a frozen paper run.

Use the allowlisted manifest transfer from the repository root. The initial transfer is complete; later operations must retain one writer at a time.

```sh
# Upload absent files and hash every planned remote file on CPU:
python infra/modal_storage.py upload --verification cpu
# Recheck stored bytes without changing model/data contents:
python infra/modal_storage.py verify --verification cpu
# Alternative without a verifier container: stream all bytes to the client:
python infra/modal_storage.py verify --verification readback
```

The prepared manifest is `temp/modal-storage/assets.json`: 1,383 files / 13,299,733,288 bytes, including 27 weight files and all 1,346 metadata-referenced ChestAgentBench figures. It excludes local environment files, unrelated model caches, archives and Windows Chroma databases. The default CPU verifier uses a standalone standard-library image, exactly two read-only mounts, one CPU, 512 MiB RAM and a 600-second timeout, with no GPU or medical inference. Every actual SHA256/size and the complete returned file set must match the local manifest. Successful completion also requires the output-volume receipt to pass local readback verification; the final local record must have `state=complete`, `receipt_path` and `receipt_sha256`. A listing, intermediate `files_verified` receipt or interrupted run is insufficient. Local progress and final proof remain under `temp/modal-storage/`. The optional `readback` method downloads all asset bytes for local checking instead. See [STORAGE_TRANSFER.md](STORAGE_TRANSFER.md) for details. Keep private scoring keys and reviewed finding annotations out of the reasoner's input schema even though the scoring job can read them.

Completion proof: `temp/modal-storage/verification.json`, `state=complete`, 1,383 files / 13,299,733,288 bytes. Remote receipt: `xcortex-research-output:/transfers/20261103T112819954324Z.json`; SHA256 `3f5995093930efd06681b298f2d973000b47f100c44282af98ec82a3f786a3fd`. The entire storage step used three CPU calls: a successful 47.594-second single-shard probe, a direct public fetch of three checksum-matching detector artifacts, and the final all-file verifier. GPU calls and medical inference: zero. Focused transfer/hash/fetch tests: 31 passed; storage Pyright: 0 errors.

## Requests and reference bank

`infra/requests/chestagentbench-development.json` is a **one-question development template**, not a frozen paper protocol. It explicitly selects the previously audited single-image development task `7575_7575_8353800862306`, avoiding the pilot file's unsupported multi-image first rows. The task ID was checked against the local development file. Its paths are relative to the data volume. The completed transfer includes checksum-verified selected questions, image audit, private answers and the request at `requests/cab-dev-full-v1.json`. These remain integration/development inputs; the final evaluation must exclude these previously inspected cases.

The intended data layout is:

```text
/xcortex/data/
  benchmarks/chestagentbench/raw/figures/...
  cohorts/cab-dev/questions.jsonl
  cohorts/cab-dev/audit.jsonl
  private/cab-dev/answers.jsonl
  references/<chosen-bank>.csv
  requests/cab-dev-full-v1.json
  detector-inputs/development.jsonl
```

Reference corpus choice is pending. Prefer a suitable permitted training/reference split; if absent, reserve cases before evaluation or use a separate relevant corpus. A different dataset name alone does not establish no overlap. Audit source case/patient identifiers, normalized pixels and near duplicates; exclude evaluation answers, reports and related source cases. The existing nine-image bank is an integration fixture, not the chosen scientific bank.

Before indexing, prepare explicit CSV columns such as `image_path,label,region,patient_id,study_id,reference,source,split`; use `train` or `reference`, and preserve missing identities honestly. Paths must resolve under the selected uploaded image root. Record bank provenance, meaningful available finding text, relevance review and all leakage checks. Do not infer diagnosis labels for unknown references.

After upload and verification, the operational order is:

```sh
python infra/modal_account.py modal -- run infra/modal_research.py --action preflight --request requests/cab-dev-full-v1.json
python infra/modal_account.py modal -- run infra/modal_research.py --action index --manifest references/chosen-bank.csv --image-root benchmarks/chestagentbench/raw
python infra/modal_account.py modal -- run infra/modal_research.py --action benchmark --request requests/cab-dev-full-v1.json
```

The index image root above is illustrative; use the actual chosen reference corpus root. Run index construction and experiments sequentially with one writer. The function refuses a nonempty existing index; choose a new explicitly versioned bank/index configuration rather than silently overwriting it. Resource configuration is provisional: L40S, at most one container per function and 3,600-second GPU job timeout. No price or throughput is claimed.

## Detector collection and coverage

`infra/requests/chestagentbench-detectors.example.jsonl` illustrates an input manifest without answers or gold findings. In Modal its `image_path` resolves under the data mount. `split=test` identifies held-out collection; the independent coverage-annotation manifest calls that split `evaluation`.

```sh
python infra/modal_account.py modal -- run infra/modal_research.py --action detectors --manifest detector-inputs/development.jsonl --output-name cab-dev-anomalyclip-v1 --detector anomalyclip
python infra/modal_account.py modal -- run infra/modal_research.py --action detectors --manifest detector-inputs/development.jsonl --output-name cab-dev-xrv-v1 --detector chestxray
```

These two adapters are integrated. The broader inventory in [CHEST_DETECTOR_CANDIDATES.md](CHEST_DETECTOR_CANDIDATES.md) includes ResNet512, CheXzero and BioViL-T whose additional adapters/checkpoints remain to be verified. They are not silently substituted by the current DenseNet runner.

The Python collection function also accepts a configured group via `models.detector_backends`. Multiple detector evidence IDs and filenames remain distinct. Raw scores/maps are cached with input/source/configuration hashes and per-pair status. The collector never calls MedGemma. **Raw output is not a finding-coverage result**: map it to independently reviewed gold finding IDs using the declared matching policy and frozen operating points, then run the selection/evaluation commands in [DETECTOR_SELECTION_PROTOCOL.md](DETECTOR_SELECTION_PROTOCOL.md).

For benchmark inference, the request's `detector_backends` chooses a group from the integrated adapters. Use development jobs to screen groups. A final request must agree with the frozen selection and operating points; the generic coverage artifact is not currently an automatic configuration loader for unimplemented model families.

## Conditions, continuation and measurements

`baseline`, `retrieval_only`, `anomaly_only` and `full_context` change the actual collector registry. Disabling a collector removes its text, scores and image attachments. The same MedGemma model, generation contract and allowed query information remain in place.

Each case preserves raw/validated output, status, private scoring result and provenance. Failures stay in the eligible-attempt denominator. In the grouped reasoning workflow, a collector execution error fails the attempt; independent detector collection instead records that detector/image failure and continues other pairs. GPU telemetry records synchronized case wall time and allocator allocated/reserved peaks, not total board usage.

For a stopped experiment, set the original request's `resume` to true and retain all other inputs, code, model/index state and selected tasks. The runner checks a strict fingerprint, restores durable cases and continues unstarted tasks. Completed, failed and interrupted attempts are not retried. A started case lost before a terminal record is counted interrupted. Incomplete trailing benchmark log writes are archived. Mutated inputs or index snapshots cause refusal, not an automatic new study. A local file lock plus one-writer operation is used; no distributed multi-writer coordination is claimed.

Per-case output commits are requested, with an additional final commit on ordinary exit/errors. A hard kill can still lose uncommitted filesystem changes; the backend does not promise that every in-flight case survives termination. Detector collection also rejects incompatible fingerprints and preserves failed pairs; a malformed/truncated collection JSONL currently fails closed for inspection.
