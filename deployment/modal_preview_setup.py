"""One-time setup for the interactive preview: build its reference index on GPU."""

from pathlib import Path

import modal

from infra.modal_research import CONFIG, image, weights

app = modal.App("xcortex-web-preview-setup", image=image, include_source=False)
preview_state = modal.Volume.from_name("xcortex-web-preview-state", create_if_missing=True)
# Keep the mount point as a plain string: a WindowsPath here would be pickled
# into the Linux container when the function is serialized.
PREVIEW_ROOT = "/xcortex/web-preview"


@app.function(
    serialized=True,
    gpu="L40S",
    cpu=8,
    memory=32768,
    timeout=1800,
    max_containers=1,
    volumes={
        "/xcortex/weights": weights.with_mount_options(read_only=True),
        PREVIEW_ROOT: preview_state,
    },
)
def build_index(manifest: str = "reference_manifest.csv", image_root: str = "images") -> dict:
    import torch

    from xcortex.cloud.runtime import cloud_settings
    from xcortex.rag.indexer import run_indexing

    preview_path = Path(PREVIEW_ROOT)
    assert torch.cuda.is_available(), "GPU required for reference encoding"
    settings = cloud_settings(CONFIG)
    settings.paths.db = str(preview_path / "reference-index")
    settings.paths.artifacts = str(preview_path / "artifacts")
    settings.paths.state = str(preview_path / "sessions.json")
    settings.ensure_dirs()

    csv = preview_path / manifest
    root = preview_path / image_root
    if not csv.is_file():
        raise FileNotFoundError(csv)
    count = run_indexing(settings, str(csv), root=str(root), batch=4)
    preview_state.commit()
    return {
        "indexed": count,
        "db": settings.paths.db,
        "sqlite": (Path(settings.paths.db) / "chroma.sqlite3").is_file(),
    }


@app.function(volumes={PREVIEW_ROOT: preview_state}, timeout=300)
def check() -> dict:
    preview_path = Path(PREVIEW_ROOT)
    root = preview_path / "reference-index"
    return {
        "files": [str(p.relative_to(preview_path)) for p in sorted(preview_path.rglob("*")) if p.is_file()][:30],
        "index_ready": (root / "chroma.sqlite3").is_file(),
    }
