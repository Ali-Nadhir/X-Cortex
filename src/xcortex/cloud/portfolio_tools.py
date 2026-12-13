"""Tool inputs and evidence for the public harness."""

from __future__ import annotations

import base64
import hashlib
import re
from io import BytesIO
from pathlib import Path
from shutil import copytree

from PIL import Image

from ..config import Settings

MAX_IMAGE_BYTES = 1200 * 1024
MAX_IMAGE_EDGE = 2048
_IMAGE_URL = re.compile(r"data:image/(jpeg|png|webp);base64,([A-Za-z0-9+/]+={0,2})")


def decode_image(value: object) -> bytes:
    if not isinstance(value, str) or len(value) > MAX_IMAGE_BYTES * 4 // 3 + 30:
        raise ValueError("Invalid X-ray image")
    match = _IMAGE_URL.fullmatch(value)
    if match is None:
        raise ValueError("Unsupported image format")
    raw = base64.b64decode(match[2], validate=True)
    if len(raw) > MAX_IMAGE_BYTES:
        raise ValueError("Image exceeds the upload limit")
    try:
        with Image.open(BytesIO(raw)) as image:
            if image.format != match[1].upper() or max(image.size) > MAX_IMAGE_EDGE:
                raise ValueError("Image format or dimensions are invalid")
            image.verify()
    except (OSError, SyntaxError, Image.DecompressionBombError) as exc:
        raise ValueError("Image could not be decoded") from exc
    return raw


def attachment(image: Image.Image, kind: str) -> dict[str, str]:
    thumbnail = image.convert("RGB")
    thumbnail.thumbnail((576, 576), Image.Resampling.LANCZOS)
    data = BytesIO()
    thumbnail.save(data, format="JPEG", quality=82)
    return {
        "kind": kind,
        "image_data_url": "data:image/jpeg;base64," + base64.b64encode(data.getvalue()).decode("ascii"),
    }


def collect_evidence(raw: bytes, settings: Settings, index: Path, scratch: Path):
    """Yield each real tool's progress, followed by the bounded image context."""
    import numpy as np
    from ..tools.anomalyclip import AnomalyCLIPTool
    from ..tools.rag_encoder import RAGRetrievalTool

    with Image.open(BytesIO(raw)) as image:
        pixels = np.asarray(image.convert("L"))
    metadata = {"region": "chest", "image_sha256": hashlib.sha256(raw).hexdigest()}
    attachments = []

    def retrieve():
        settings.paths.db = str(scratch / "reference-index")
        # Chroma needs writable storage even for a query. The mounted index is read-only.
        copytree(index, settings.paths.db)
        settings.rag.top_k = 2
        result = RAGRetrievalTool(settings).run(pixels, metadata, "")
        return [attachment(image, "reference") for _, image in result.images if isinstance(image, Image.Image)]

    def detect():
        result = AnomalyCLIPTool(settings).run(pixels, metadata, "")
        return [attachment(image, "anomaly_map") for _, image in result.images if isinstance(image, Image.Image)][:1]

    for step, run in (("retrieval", retrieve), ("anomaly_detection", detect)):
        yield {"event": "stage", "step": step, "status": "running"}
        try:
            images = run()
        except Exception as exc:
            print(f"X-Cortex {step} failed ({type(exc).__name__})", flush=True)
            yield {"event": "stage", "step": step, "status": "failed"}
        else:
            attachments.extend(images)
            yield {"event": "stage", "step": step, "status": "done", "count": len(images)}
    yield {"event": "evidence", "images": attachments}
