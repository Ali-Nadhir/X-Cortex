# X-Cortex

**An agentic X-ray harness for multimodal reasoning.** X-Cortex gives a vision model access to similar radiographs and an anomaly map. The model reads the original image, produces a structured report, and answers follow-up questions about the same case.

[Open the demo](https://xcortex.vercel.app) · [Run locally](#run-locally) · [Research](docs/research/) · [License](LICENSE)

[![X-Cortex study intake with image upload and case context](docs/workspace.png)](https://xcortex.vercel.app)

## How the harness works

The [web workspace](deployment/vercel/) lets the model request evidence for a chest X-ray. The [Python workflow](src/xcortex/core/workflow.py) fixes the tools before each run so experiments can compare the same reader with different inputs.

| Step | Web demo | Research workflow |
| --- | --- | --- |
| Select evidence | DeepSeek can request one [chest evidence tool](deployment/vercel/lib/demo-gateway.mjs) | LangGraph runs the [configured collectors](src/xcortex/tools/registry.py) |
| Gather images | One [on-demand GPU call](deployment/modal_tools.py) returns up to two MedSigLIP references and an AnomalyCLIP overlay | [Retrieval](src/xcortex/rag/) and detector outputs are recorded separately for each study |
| Read and validate | The gateway validates the report and streams progress to the browser | MedGemma generates one answer. [Pydantic](src/xcortex/report/schema.py) checks the schema and the [auditor](src/xcortex/report/verifier.py) checks evidence references |

The original X-ray is always the first image. A quiet detector never clears a case or prevents the reader from examining it. Follow-up questions reuse the case without another GPU tool call.

## Run locally

Use Python 3.11 in a virtual environment. From the repository root, run

```sh
python -m pip install -e ".[dev]"
xcortex --config configs/default.yaml serve --mock
```

Open [localhost:8417](http://127.0.0.1:8417). Mock mode uses fixtures and requires no model downloads. For model configuration, see [configs/default.yaml](configs/default.yaml) and the [backend implementations](src/xcortex/core/backends/).

## Research

Does showing the reader where to look improve finding identification without increasing false alarms? The [paired location experiment](docs/research/LOCATION_V3_RESULTS.md) reports both outcomes on the same 110 images. The [research index](docs/research/) links the cohort definitions, detector configurations, and earlier experiments.

## Tests

Run the Python suite from the repository root. The web gateway tests use Node.js 22 and simulated upstream responses.

```sh
python -m pytest -q
npm --prefix deployment/vercel test
```

X-Cortex is a research prototype. Use synthetic images in the public demo. It has not been validated for clinical use.
