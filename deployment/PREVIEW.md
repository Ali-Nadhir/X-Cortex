# Interactive preview on Modal

The preview serves the full FastAPI workspace on an L40S GPU with MedGemma, MedSigLIP and
AnomalyCLIP loaded from the research volumes. It uses its own volume for the reference index,
artifacts and sessions, so research data is never modified.

## Prerequisites

- Modal CLI in the Python 3.11 environment (`pip install modal`). Serialized functions require the
  local interpreter to match the image's Python 3.11.
- `PYTHONPATH` containing `src` and the repository root, so `xcortex` and `infra` import.
- The research credentials selected through the environment, for example:

  ```bash
  export MODAL_CONFIG_PATH=/path/to/experimental_modal.toml
  export MODAL_PROFILE=action-experiment
  export MODAL_ENVIRONMENT=xcortex-research
  ```

## One-time setup

```bash
modal volume create xcortex-web-preview-state
modal secret create xcortex-web-preview PREVIEW=1

# reference manifest plus the images it points at
modal volume put xcortex-web-preview-state reference_manifest.csv reference_manifest.csv
modal volume put xcortex-web-preview-state figures images/

# encode and index the references on GPU
modal run --detach deployment/modal_preview_setup.py::build_index
modal run deployment/modal_preview_setup.py::check
```

`build_index` writes `reference-index/chroma.sqlite3` into the preview volume. `check` lists the
resulting files.

## Deploy

```bash
modal deploy deployment/modal_preview.py
```

The deployed preview is public (`modal.asgi_app(requires_proxy_auth=False)`) so it can be shared
as a portfolio link. Set `requires_proxy_auth=True` in `deployment/modal_preview.py` and redeploy
to restrict it to a Modal proxy auth token. The preview scales down after 30 seconds of inactivity
and runs at most one container.

Current deployment:
`https://ali-nadhir1999-xcortex-research--xcortex-web-preview-serve.us-east.modal.run`

## Reasoner selection

With no router or API keys in the environment, the preview runs MedGemma locally on the L40S.
Setting `XCORTEX_ROUTER_URL`, `NVIDIA_API_KEY`, or `GEMINI_API_KEY` switches it to the hosted
OpenAI-compatible reasoner with the fallbacks listed in `deployment/modal_preview.py`.
