"""Authenticated, request-scoped tools for the X-Cortex Vercel app."""

from pathlib import Path
import tempfile

import modal

from infra.modal_research import CONFIG, MOUNTS, image, weights

app = modal.App("xcortex-portfolio-tools", image=image, include_source=False)
PREVIEW_ROOT = "/xcortex/web-preview"
references = modal.Volume.from_name("xcortex-web-preview-state", create_if_missing=False)


@app.function(
    serialized=True,
    gpu="L4",
    cpu=4,
    memory=16384,
    min_containers=0,
    buffer_containers=0,
    max_containers=1,
    single_use_containers=True,
    timeout=105,
    volumes={
        str(MOUNTS.weights): weights.with_mount_options(read_only=True),
        PREVIEW_ROOT: references.with_mount_options(read_only=True),
    },
)
def evidence(raw: bytes):
    from xcortex.cloud.portfolio_tools import collect_evidence
    from xcortex.cloud.runtime import cloud_settings

    with tempfile.TemporaryDirectory(prefix="xcortex-request-") as scratch:
        yield from collect_evidence(
            raw, cloud_settings(CONFIG), Path(PREVIEW_ROOT) / "reference-index", Path(scratch),
        )


@app.function(serialized=True, min_containers=0, timeout=140)
@modal.asgi_app(requires_proxy_auth=True)
def tools():
    import json

    from fastapi import FastAPI, HTTPException
    from fastapi.responses import StreamingResponse
    from xcortex.cloud.portfolio_tools import decode_image

    api = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

    @api.post("/")
    def run(body: dict):
        try:
            raw = decode_image(body.get("image_data_url"))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="Invalid image") from exc

        def events():
            yield json.dumps({"event": "accepted"}) + "\n"
            for item in evidence.remote_gen(raw):
                yield json.dumps(item, separators=(",", ":")) + "\n"

        return StreamingResponse(events(), media_type="application/x-ndjson")

    return api
