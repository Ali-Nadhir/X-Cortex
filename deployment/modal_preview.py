"""Authenticated interactive preview of the full X-Cortex FastAPI app."""

import os
from pathlib import Path

import modal

from infra.modal_research import CONFIG, MOUNTS, data, image, weights

app = modal.App("xcortex-web-preview", image=image, include_source=False)
# Plain string, not a WindowsPath: this module is serialized to Linux containers.
preview_path = "/xcortex/web-preview"
preview_state = modal.Volume.from_name("xcortex-web-preview-state", create_if_missing=False)


@app.function(
    serialized=True,
    gpu="L40S",
    cpu=8,
    memory=32768,
    max_containers=1,
    scaledown_window=30,
    timeout=300,
    volumes={
        str(MOUNTS.weights): weights.with_mount_options(read_only=True),
        str(MOUNTS.data): data.with_mount_options(read_only=True),
        str(preview_path): preview_state,
    },
    secrets=[modal.Secret.from_name("xcortex-web-preview")],
)
@modal.concurrent(max_inputs=4)
# Private backend for the Vercel proxy, which authenticates with the Modal
# proxy key/secret. Set requires_proxy_auth=False only for a direct public link.
@modal.asgi_app(requires_proxy_auth=True)
def serve():
    from xcortex.cloud.runtime import cloud_settings
    from xcortex.config import ApiEndpoint, ApiSettings
    from xcortex.server.app import create_app

    settings = cloud_settings(CONFIG)
    preview_root = Path(preview_path)
    # Chroma may write to its index. Keep the preview copy and cases separate from research.
    settings.paths.db = str(preview_root / "reference-index")
    if not (Path(settings.paths.db) / "chroma.sqlite3").is_file():
        raise RuntimeError("The preview volume is missing its copy of the reference index")
    settings.paths.artifacts = str(preview_root / "artifacts")
    settings.paths.state = str(preview_root / "sessions.json")
    # The research data volume is read-only; uploads must land on the writable
    # preview volume instead.
    settings.paths.data = str(preview_root / "data")
    (preview_root / "data").mkdir(parents=True, exist_ok=True)

    router_url = os.getenv("XCORTEX_ROUTER_URL", "").strip()
    if router_url or os.getenv("NVIDIA_API_KEY") or os.getenv("GEMINI_API_KEY"):
        settings.models.reasoner = "openai"
        settings.api = ApiSettings(
            base_url=router_url or "http://127.0.0.1:3001/v1",
            api_key_env="FREELLM_API_KEY",
            api_model=os.getenv("XCORTEX_ROUTER_MODEL", "auto:vision"),
            vision_enabled=True,
            timeout_seconds=20,
            fallbacks=[
                ApiEndpoint("https://integrate.api.nvidia.com/v1", "NVIDIA_API_KEY",
                            os.getenv("NVIDIA_MODEL", "nvidia/nemotron-3.5-super-vl-120b-a12b"), 60),
                ApiEndpoint("https://generativelanguage.googleapis.com/v1beta/openai", "GEMINI_API_KEY",
                            os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite"), 60),
            ],
        )
    return create_app(settings)
