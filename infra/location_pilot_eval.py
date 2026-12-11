"""Location-only detector hints: unlabeled boxes, never detector diagnosis names."""
from __future__ import annotations

import json
from pathlib import Path

from PIL import Image, ImageDraw

from infra.chestxdet_spatial_eval import LABELS

CONDITIONS = ("image_only", "location_only")
BOX_COLOUR = (0, 211, 255)
SYSTEM = (
    "Form your own impression from the original chest X-ray Q0. Any additional image is only "
    "a second look at Q0, not a separate case. Make the final decision from Q0 itself."
)
QUESTION = (
    "Decide whether Q0 shows any radiographic abnormality. If it does, name the single best "
    "finding from the allowed list. If it does not, use status normal and finding None. "
    'Return only JSON: {"status":"abnormal"|"normal","finding":"<allowed label or None>"}. '
    "Allowed findings: " + json.dumps([*LABELS, "None"])
)


def build_messages(query: Path, overlay: Path | None = None) -> list[dict]:
    content = [
        {"type": "text", "text": "Q0 — the original chest X-ray. Inspect this image first."},
        {"type": "image", "path": str(query)},
    ]
    if overlay is not None:
        content.extend([
            {"type": "text", "text": (
                "Q1 — the same X-ray with unlabeled rectangles around regions flagged by a "
                "deterministic detector. The rectangles show possible abnormal locations only. "
                "They carry no diagnosis names and may be false positives. Recheck these locations "
                "on Q0, but also inspect the rest of Q0. Do not infer a diagnosis from the number, "
                "size, colour, or position of rectangles."
            )},
            {"type": "image", "path": str(overlay)},
        ])
    content.append({"type": "text", "text": QUESTION})
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": content}]


def render_location_overlay(image: Image.Image, boxes: list[list[float]]) -> Image.Image:
    """Draw identical unnamed rectangles; an empty box list yields an unmarked copy."""
    result = image.convert("RGB").copy()
    draw = ImageDraw.Draw(result)
    width = max(2, round(min(result.size) * 0.003))
    for box in boxes:
        if len(box) != 4:
            raise ValueError("Each location needs normalized xyxy coordinates")
        x0, y0, x1, y1 = (float(value) for value in box)
        if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
            raise ValueError("Location boxes must be valid normalized xyxy coordinates")
        draw.rectangle(
            (x0 * result.width, y0 * result.height,
             min(result.width - 1, x1 * result.width), min(result.height - 1, y1 * result.height)),
            outline=BOX_COLOUR, width=width,
        )
    return result
