# ChestX-Det: verified Modal acquisition

Completed **17 November 2026** in research workspace `ali-nadhir1999`, environment `xcortex-research`. Official image archives were downloaded and extracted inside bounded CPU functions. Image payloads stayed on Modal; local files contain code, small metadata/index reads and verification records. No GPU or medical-model inference was used.

## Stored assets

Data volume: `xcortex-research-data`.

Versioned root: `/benchmarks/chestxdet/d82eb07e66aae1423ba2502522bafaf10cdceb0d/`.

The [official metadata revision](https://github.com/Deepwise-AILab/ChestX-Det-Dataset/tree/d82eb07e66aae1423ba2502522bafaf10cdceb0d) is pinned. The directory contains training/test PNGs, the two original ZIPs, four source metadata/licence files, the transfer plan, two resumable-block ledgers and the dataset manifest.

| Verified contents | Count / bytes |
| --- | ---: |
| Training images | 3,025 |
| Test images | 553 |
| Total PNGs | 3,578 |
| All stored files | 3,588 |
| Extracted PNG bytes | 1,442,202,672 |
| Retained archive bytes | 1,442,466,444 |
| Total, including metadata/provenance | **2,888,228,336 bytes**, approximately **2.89 GB** |

The archive hashes below are **observed download SHA256 values**, not independently published publisher checksums:

| Official source | SHA256 |
| --- | --- |
| `https://resource.deepwise.com/ChestX-Det/train_data.zip` | `413f74a03383280e2d63f6215c8eb581aa386cfec323fb4148f0916d2f5f2900` |
| `https://resource.deepwise.com/ChestX-Det/test_data.zip` | `c52677d1e4043bf425bc997d62db2a780f6260ea1d67ad37c65fe3b2ffdef14f` |

## Verification and proof

Pinned annotation bytes matched their expected hashes. Extraction rejected unsafe/duplicate paths and required every annotation-referenced image. Reading ZIP members checked their CRCs. PNG signatures and IHDR dimensions were checked; this was not a full Pillow pixel-decoding validation.

A separate function with a read-only data mount rehashed every stored file and matched all **3,588 unique path/size/SHA256 tuples** against the acquisition ledger. The final four-worker verification took **9.998 seconds**; this is storage verification time, not model latency. Local proof is `temp/chestxdet-modal/verification.json`, with `state=complete` and receipt fields. Its records match `temp/chestxdet-modal/acquisition.json` exactly.

Output volume: `xcortex-research-output`.

Receipt: `/transfers/chestxdet-d82eb07e66aae1423ba2502522bafaf10cdceb0d-20261117T001723530696Z.json`.

Receipt SHA256: `b6932b0755c9e21b69c3aaad31dad26ed56b433ac47e888125962abfb3b647e0`.

The client read back that receipt before recording completion. Its hash refers to the uploaded pre-completion record, with `state=verified`; the final local record adds `state=complete` and receipt fields. The uploaded Windows-generated JSON uses CRLF line endings, which must be preserved when reproducing its byte hash.

## Execution limits and remaining work

The source server required network retries. Acquisition moved to `ap-southeast` after connectivity/range probes, resuming only blocks whose bytes matched their recorded hashes. Earlier unledgered partial files were not trusted. A slow sequential verifier was stopped and replaced with the completed four-worker read-only check. Temporary apps were confirmed stopped with zero active tasks by the parent execution audit. No GPU calls or benchmark inference occurred.

Downloader checks: **22 focused tests passed; Pyright 0 errors**. Existing ChestAgentBench assets and model weights were not changed. Dataset acquisition does not establish detector compatibility, a selected ensemble, full recall, a frozen evaluation/reference split or diagnostic performance; those remain separate research work.
