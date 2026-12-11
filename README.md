# X-Cortex

**Agentic AI for evidence-augmented radiograph reasoning.**

[![Python](https://img.shields.io/badge/Python-3.11-3776ab?logo=python&logoColor=white)](pyproject.toml)
[![Tests](https://img.shields.io/badge/Tests-567%20passed-brightgreen)](#testing)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Deployment](https://img.shields.io/badge/Deploy-Modal%20GPU-7c3aed)](deployment/PREVIEW.md)

X-Cortex coordinates image retrieval, auxiliary visual evidence, and multimodal reasoning in one
workflow. A radiograph is reviewed together with similar reference cases and detector-derived
overlays, and the reasoner produces a structured interpretation that can be discussed in a
follow-up conversation.

The application runs on local open weights (MedGemma, MedSigLIP, AnomalyCLIP) or on hosted
OpenAI-compatible LLM APIs, with optional model-driven function calling for agentic integrations.

## Features

- **Fixed, auditable workflow.** `collect → assemble → reason → format` in LangGraph. Evidence is
  gathered before the single reasoning pass, so the model's inputs are explicit and reproducible.
- **Whole-image reference retrieval.** MedSigLIP embeddings over a Chroma index, with anatomy,
  patient, study, and duplicate exclusions.
- **Auxiliary visual evidence.** AnomalyCLIP score and heatmap overlay, plus optional additional
  detector backends. Auxiliary output is advisory; the reasoner reads the original image.
- **Structured reporting.** Pydantic schemas, constrained decoding, source identifiers, and
  deterministic metadata checks.
- **Interactive workspace.** FastAPI + SSE with image/DICOM intake, findings view, follow-up
  conversation, saved case history, and an optional desktop shell.
- **External LLM APIs.** OpenAI-compatible endpoints with per-endpoint timeouts, ordered
  fallbacks, and optional JSON-schema responses.
- **Function calling.** Provider-agnostic tool loop for model-driven tool use, with no vendor SDK.
- **GPU deployment.** One-command Modal preview with its own index, artifacts, and session volume.

## Architecture

```text
Radiograph + clinical context
             |
        Collect evidence
        /              \
MedSigLIP retrieval   AnomalyCLIP visual cues
        \              /
      Assemble multimodal context
             |
      MedGemma single-pass reasoning
             |
      Structured report + case conversation
```

The default orchestration is intentionally fixed: the reasoner does not choose tools during a
study. Model-driven function calling is available separately for integrations that want an agent
loop, through `xcortex.core.backends.tool_calling`.

## Quickstart

Python 3.11 is recommended. Model weights and datasets are obtained separately.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install -e ".[dev]"
python -m pytest -q
```

Run the workspace without weights to explore the interface:

```bash
xcortex --config configs/default.yaml serve --mock
```

Run with the real models:

```bash
python -m pip install -e ".[models,dev]"
xcortex --config configs/chestagentbench.yaml download medgemma siglip anomalyclip
xcortex --config configs/chestagentbench.yaml index --manifest path/to/references.csv
xcortex --config configs/chestagentbench.yaml serve
```

The reference manifest defines the eligible image collection; see
`data/benchmarks/chestagentbench/preparations/` for an example.

## External LLM APIs

Set `models.reasoner: openai` and describe the endpoint. Keys are read from the environment, never
from the config file. See [.env.example](.env.example).

```yaml
models:
  reasoner: openai
api:
  base_url: https://integrate.api.nvidia.com/v1
  api_key_env: NVIDIA_API_KEY
  api_model: nvidia/nemotron-3.5-super-vl-120b-a12b
  vision_enabled: true
  timeout_seconds: 60
  fallbacks:
    - base_url: https://generativelanguage.googleapis.com/v1beta/openai
      api_key_env: GEMINI_API_KEY
      api_model: gemini-3.1-flash-lite
      timeout_seconds: 60
```

Endpoints are tried in order; a provider that fails before producing answer text falls through to
the next one. Vision input must be enabled explicitly, and a schema request is never retried with
looser constraints.

## Function calling

`xcortex.core.backends.tool_calling` exposes Python callables as JSON-schema tools and runs the
standard loop: the model requests a function, it executes locally, the result goes back into the
conversation, and the model answers. Any OpenAI-compatible provider works, and the request
transport is injectable for testing.

```python
from xcortex.core.backends.tool_calling import Tool, ToolCallingLoop, openai_post

tools = [Tool(
    name="lookup_reference_case",
    description="Fetch a reference case and its report summary",
    parameters={"type": "object",
                "properties": {"case_id": {"type": "string"}},
                "required": ["case_id"]},
    handler=lambda case_id: {"case_id": case_id, "summary": "No acute abnormality."},
)]

loop = ToolCallingLoop(tools, max_rounds=3)
result = loop.run(openai_post(base_url, api_key, model),
                  [{"role": "user", "content": "Compare with reference case 16674."}])
print(result["answer"])
```

Run the offline demonstration, which prints the full call sequence using a stub provider:

```bash
python examples/function_calling.py
```

## Deployment

`deployment/modal_preview.py` serves the application on an L40S GPU with the models mounted from
volumes and preview-only state. Setup, indexing, and deploy commands are in
[deployment/PREVIEW.md](deployment/PREVIEW.md).

```bash
modal run --detach deployment/modal_preview_setup.py::build_index
modal deploy deployment/modal_preview.py
```

The preview scales to zero after 30 seconds idle and runs at most one container. Proxy
authentication is enabled by default; disable it only for a deliberately public link.

## Configuration

| File | Purpose |
| --- | --- |
| `configs/default.yaml` | Local application defaults |
| `configs/cpu-chest.yaml` | CPU execution with local MedGemma |
| `configs/cpu-int8.yaml` | Dynamically quantized INT8 CPU profile for limited RAM |
| `configs/chestagentbench.yaml` | Benchmark configuration with retrieval and AnomalyCLIP |
| `configs/modal-chestagentbench.yaml` | GPU execution on Modal volumes |

CPU inference of a 4B vision-language model is slow and memory-bound; use the Modal profile or a
hosted reasoner for interactive work.

## Repository structure

| Directory | Purpose |
| --- | --- |
| `src/xcortex/core` | Agent workflow, execution, reasoning backends, tool calling |
| `src/xcortex/rag` | Image encoding, indexing, retrieval |
| `src/xcortex/tools` | Detector and retrieval tools, registry |
| `src/xcortex/report` | Schemas, prompts, structured decoding, formatting |
| `src/xcortex/server` | FastAPI application, sessions, SSE |
| `src/xcortex/evaluation` | Dataset preparation, execution, provenance |
| `examples` | Runnable integration examples |
| `deployment` | Modal preview and presentation layer |
| `infra` | Research batch functions and Modal configuration |
| `configs` | Model and experiment configurations |
| `tests` | Workflow, reporting, retrieval, runtime, evaluation, tool-calling checks |

## Testing

```bash
python -m pytest -q      # 567 tests, no model downloads required
pyright                  # static analysis
```

The suite covers the workflow, report schemas, retrieval, tool calling, and runtime behavior with
local fixtures; it does not run clinical evaluation.

## Documentation

- [architecture.md](architecture.md) — workflow and image/context interfaces
- [deployment/PREVIEW.md](deployment/PREVIEW.md) — preview setup and deployment
- [project_context.md](project_context.md) — implementation snapshot and research scope
- [docs/research](docs/research) — research planning records

## Limitations

X-Cortex is research software, not a medical device, and it is not intended for diagnosis or
patient care. Detector and retrieval output is advisory and uncalibrated. Structured output
validity is checked mechanically; clinical correctness is a separate, ongoing evaluation.

## License

[Apache 2.0](LICENSE). Vendored components and bundled fonts retain their accompanying license
notices. Model weights and datasets follow their respective licenses.
