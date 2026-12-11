"""Typed detector proposals, lossless fusion and one display overlay for Q0."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pydantic import BaseModel, ConfigDict, Field, model_validator


Kind = Literal["classification", "detection", "segmentation", "anomaly_response"]
Scope = Literal["finding", "anatomy", "anomaly", "unknown"]
_LABELS = ("Atelectasis", "Calcification", "Cardiomegaly", "Consolidation", "Diffuse Nodule",
           "Effusion", "Emphysema", "Fibrosis", "Fracture", "Mass", "Nodule",
           "Pleural Thickening", "Pneumothorax")
_ALIASES = {name.casefold(): name for name in _LABELS}
_ALIASES.update({"pleural effusion": "Effusion", "diffuse nodules": "Diffuse Nodule"})


def canonical_label(label: str | None) -> str | None:
    if label is None:
        return None
    text = " ".join(label.replace("_", " ").split())
    if not text:
        raise ValueError("Finding labels must be nonempty")
    return _ALIASES.get(text.casefold(), text)


class Proposal(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    proposal_id: str = Field(min_length=1)
    detector_id: str = Field(min_length=1)
    kind: Kind
    label: str | None
    source_label: str | None = None
    scope: Scope = "finding"
    score: float | None = Field(default=None, allow_inf_nan=False)
    score_type: str = Field(min_length=1)
    threshold: float | None = Field(default=None, allow_inf_nan=False)
    box_xyxy_norm: tuple[float, float, float, float] | None = None
    box_origin: Literal["native", "mask_extent"] | None = None
    raster_artifact: str | None = None
    source_to_query: tuple[float, ...] | None = None
    display_range: tuple[float, float] | None = None
    display_alpha: float = Field(default=.28, ge=0, le=1)
    parent_proposal_id: str | None = None
    provenance: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode="after")
    def check_semantics(self):
        if self.kind == "classification" and (self.box_xyxy_norm is not None or self.raster_artifact is not None):
            raise ValueError("A classifier cannot provide lesion geometry")
        if self.kind == "detection" and (self.box_xyxy_norm is None or self.box_origin != "native"):
            raise ValueError("Detection requires a native box")
        if self.parent_proposal_id is not None and self.kind != "segmentation":
            raise ValueError("Only a segmentation mask can refine a parent box")
        if self.kind in {"segmentation", "anomaly_response"} and not self.raster_artifact:
            raise ValueError("Spatial rasters require a preserved artifact identity")
        if self.kind == "anomaly_response" and (self.label is not None or self.scope != "unknown" or self.box_xyxy_norm is not None):
            raise ValueError("A generic response map cannot establish a named lesion")
        if self.scope == "finding" and self.label is None:
            raise ValueError("Named finding evidence requires a label")
        if self.display_range is not None:
            low, high = self.display_range
            if self.kind != "anomaly_response" or not np.isfinite([low, high]).all() or low >= high:
                raise ValueError("Only generic response maps accept a finite increasing display range")
        if self.box_xyxy_norm is not None:
            x0, y0, x1, y1 = self.box_xyxy_norm
            if not all(np.isfinite(v) and 0 <= v <= 1 for v in self.box_xyxy_norm) or x0 >= x1 or y0 >= y1:
                raise ValueError("Invalid normalized xyxy box")
        return self


class Candidate(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    candidate_id: str
    label: str | None
    scope: Scope
    proposals: tuple[Proposal, ...]


class UnifiedEvidencePacket(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    query_image_id: str = "Q0"
    image_size: tuple[int, int]
    candidates: tuple[Candidate, ...]

    def compact_ledger(self) -> dict:
        """Actual prompt contents; raw arrays and storage paths are not inputs."""
        marks = _display_marks(self)

        def describe(proposal: Proposal) -> dict:
            row = proposal.model_dump(exclude={"raster_artifact", "provenance", "source_to_query"})
            mark = marks.get(proposal.proposal_id)
            if mark is not None:
                row.update(mark_id=mark.id, mark_text=mark.text)
            if proposal.parent_proposal_id is not None:
                row["parent_mark_id"] = marks[proposal.parent_proposal_id].id
            return row

        return {"query_image_id": self.query_image_id, "image_size": self.image_size,
                "coordinates": "normalized xyxy on Q0, top-left origin",
                "candidates": [{"candidate_id": c.candidate_id, "label": c.label, "scope": c.scope,
                    "proposals": [describe(p) for p in c.proposals]} for c in self.candidates]}


@dataclass(frozen=True)
class NormalizedPrediction:
    proposal: Proposal
    raster: np.ndarray | None = None


def _matrix(source_size, image_size, source_to_query):
    if min(*source_size, *image_size) <= 0:
        raise ValueError("Image dimensions must be positive")
    if source_to_query is None and tuple(source_size) != tuple(image_size):
        raise ValueError("Resized/cropped predictions need an explicit source-to-query transform")
    matrix = np.eye(3) if source_to_query is None else np.asarray(source_to_query, dtype=float).reshape(3, 3)
    if not np.isfinite(matrix).all() or not np.allclose(matrix[2], [0, 0, 1]) or abs(np.linalg.det(matrix)) < 1e-12:
        raise ValueError("Geometry requires a finite invertible affine transform")
    return matrix


def classification(proposal_id: str, detector_id: str, label: str, score: float, *,
                   score_type: str, threshold: float | None = None, provenance=None,
                   source_label: str | None = None) -> NormalizedPrediction:
    return NormalizedPrediction(Proposal(proposal_id=proposal_id, detector_id=detector_id,
        kind="classification", label=canonical_label(label), source_label=source_label or label,
        score=score, score_type=score_type,
        threshold=threshold, provenance=provenance or {}))


def detection(proposal_id: str, detector_id: str, label: str | None, score: float, box_xyxy, *,
              image_size, source_size=None, source_to_query=None, score_type="raw_detection_score",
              threshold=None, provenance=None, source_label: str | None = None) -> NormalizedPrediction:
    source_size = source_size or image_size
    matrix = _matrix(source_size, image_size, source_to_query)
    x0, y0, x1, y1 = map(float, box_xyxy)
    if not (0 <= x0 < x1 <= source_size[0] and 0 <= y0 < y1 <= source_size[1]):
        raise ValueError("Native box is outside its declared source image")
    corners = np.array([[x0, y0, 1], [x1, y0, 1], [x0, y1, 1], [x1, y1, 1]]) @ matrix.T
    box = (corners[:, 0].min()/image_size[0], corners[:, 1].min()/image_size[1],
           corners[:, 0].max()/image_size[0], corners[:, 1].max()/image_size[1])
    return NormalizedPrediction(Proposal(proposal_id=proposal_id, detector_id=detector_id,
        kind="detection", label=canonical_label(label), scope="finding" if label is not None else "anomaly",
        source_label=source_label or label, score=score, score_type=score_type,
        threshold=threshold, box_xyxy_norm=box, box_origin="native",
        source_to_query=tuple(matrix.flatten()), provenance=provenance or {}))


def segmentation(proposal_id: str, detector_id: str, label: str | None, mask, *, image_size,
                 artifact: str, source_to_query=None, score=None, score_type="unscored_mask",
                 scope: Scope | None = None, provenance=None, parent_proposal_id: str | None = None,
                 source_label: str | None = None) -> NormalizedPrediction:
    mask = np.asarray(mask)
    if mask.ndim != 2 or not np.isin(mask, [0, 1]).all() or not mask.any():
        raise ValueError("Segmentation requires a nonempty binary 2-D mask")
    matrix = _matrix((mask.shape[1], mask.shape[0]), image_size, source_to_query)
    aligned = np.asarray(Image.fromarray(mask.astype(np.uint8)*255).transform(
        tuple(image_size), Image.Transform.AFFINE, tuple(np.linalg.inv(matrix).flatten()[:6]),
        resample=Image.Resampling.NEAREST), dtype=np.uint8) > 0
    ys, xs = np.nonzero(aligned)
    if not len(xs):
        raise ValueError("Mask transform leaves no visible pixels on Q0")
    box = (xs.min()/image_size[0], ys.min()/image_size[1],
           (xs.max()+1)/image_size[0], (ys.max()+1)/image_size[1])
    if scope is None:
        scope = "finding" if label is not None else "anomaly" if parent_proposal_id is not None else "unknown"
    return NormalizedPrediction(Proposal(proposal_id=proposal_id, detector_id=detector_id,
        kind="segmentation", label=canonical_label(label), scope=scope, source_label=source_label or label,
        score=score, score_type=score_type, parent_proposal_id=parent_proposal_id,
        box_xyxy_norm=box, box_origin="mask_extent", raster_artifact=artifact,
        source_to_query=tuple(matrix.flatten()), provenance=provenance or {}), aligned.copy())


def anomaly_response(proposal_id: str, detector_id: str, response, *, image_size, artifact: str,
                     score: float, score_type: str, threshold: float | None = None,
                     display_range=None, display_alpha=.28, provenance=None):
    array = np.asarray(response, dtype=np.float32)
    if array.shape != (image_size[1], image_size[0]) or not np.isfinite(array).all():
        raise ValueError("Response map must be finite and aligned to Q0")
    return NormalizedPrediction(Proposal(proposal_id=proposal_id, detector_id=detector_id,
        kind="anomaly_response", label=None, scope="unknown", score=score, score_type=score_type,
        threshold=threshold, raster_artifact=artifact, display_range=display_range,
        display_alpha=display_alpha, provenance=provenance or {}), array.copy())


def fuse_predictions(predictions: list[NormalizedPrediction], image_size) -> UnifiedEvidencePacket:
    proposals = {p.proposal.proposal_id: p.proposal for p in predictions}
    if len(proposals) != len(predictions):
        raise ValueError("Source proposal IDs must be unique")
    grouped: dict[tuple[str, str], list[Proposal]] = {}
    for prediction in predictions:
        p = prediction.proposal
        if p.parent_proposal_id is not None:
            parent = proposals.get(p.parent_proposal_id)
            if parent is None or parent.kind != "detection" or parent.label != p.label:
                raise ValueError("Mask refinement needs a box in this packet with the same finding label")
        # Two unnamed masks/maps do not establish the same finding. Only an
        # actual shared semantic label permits a shared presentation group.
        grouped.setdefault((p.scope, (p.label or p.proposal_id).casefold()), []).append(p)
    candidates = tuple(Candidate(candidate_id=f"C{i:02}", label=group[0].label,
        scope=group[0].scope, proposals=tuple(sorted(group, key=lambda p: p.proposal_id)))
        for i, (_, group) in enumerate(sorted(grouped.items()), 1))
    return UnifiedEvidencePacket(image_size=tuple(image_size), candidates=candidates)


@dataclass(frozen=True)
class _DisplayMark:
    id: str
    text: str
    colour: tuple[int, int, int]


def _display_marks(packet: UnifiedEvidencePacket) -> dict[str, _DisplayMark]:
    palettes = {
        "anomaly_response": ((191, 116, 255), (255, 95, 154), (255, 169, 96)),
        "segmentation": ((255, 190, 51), (255, 136, 75)),
        "detection": ((0, 211, 255), (94, 230, 159)),
    }
    marks: dict[str, _DisplayMark] = {}
    boxes: dict[tuple, _DisplayMark] = {}
    for kind, prefix in (("anomaly_response", "H"), ("segmentation", "M"), ("detection", "B")):
        index = 0
        for candidate in packet.candidates:
            for proposal in candidate.proposals:
                if proposal.kind != kind:
                    continue
                key = (candidate.candidate_id, proposal.box_xyxy_norm)
                if kind == "detection" and key in boxes:
                    # Exact same named box gets one visual mark, with every source in the ledger.
                    marks[proposal.proposal_id] = boxes[key]
                    continue
                mark_id = f"{prefix}{index+1:02}"
                name = proposal.label
                if name is None:
                    name = "Unlabeled region" if kind == "segmentation" and proposal.scope == "unknown" else "Abnormal area"
                palette = palettes[kind]
                mark = _DisplayMark(mark_id, f"{mark_id} {name}", palette[index % len(palette)])
                marks[proposal.proposal_id] = mark
                if kind == "detection":
                    boxes[key] = mark
                index += 1
    return marks


def _raster_on_query(proposal: Proposal, size, rasters):
    raster = rasters.get(proposal.proposal_id)
    if raster is None:
        raise ValueError(f"Missing raster for spatial proposal {proposal.proposal_id}")
    array = np.asarray(raster)
    if array.shape != (size[1], size[0]) or not np.isfinite(array).all():
        raise ValueError("Spatial raster is not aligned to Q0")
    return array


def _paint_contour(image, area, colour, *, dashed: bool):
    padded = np.pad(area, 1, mode="constant", constant_values=False)
    vertical = ~padded[1:-1, :-2] | ~padded[1:-1, 2:]
    horizontal = ~padded[:-2, 1:-1] | ~padded[2:, 1:-1]
    if dashed:
        period = max(4, round(min(image.size) / 75))
        run = period // 2
        vertical &= np.arange(area.shape[0])[:, None] % period < run
        horizontal &= np.arange(area.shape[1])[None, :] % period < run
    edge = area & (vertical | horizontal)
    image.paste(colour, (0, 0, image.width, image.height), Image.fromarray(edge.astype(np.uint8) * 255))


def _paint_heatmaps(image, layers):
    if not layers:
        return image
    # Cap the entire background at 22% opacity even where several maps intersect.
    # The blended pixels are only for display; models retain independent scores.
    total = np.zeros((image.height, image.width), dtype=np.float32)
    opacity = np.zeros_like(total)
    colours = np.zeros((*total.shape, 3), dtype=np.float32)
    for mark, response, requested_alpha in layers:
        weight = response * min(requested_alpha, .22)
        total += weight
        np.maximum(opacity, weight, out=opacity)
        colours += weight[..., None] * np.asarray(mark.colour, dtype=np.float32)
    np.divide(colours, total[..., None], out=colours, where=total[..., None] > 0)
    pixels = np.asarray(image, dtype=np.float32) * (1-opacity[..., None]) + colours * opacity[..., None]
    result = Image.fromarray(np.rint(pixels).astype(np.uint8))
    if len(layers) > 1:
        for mark, response, _ in layers:
            # Three quarters of the declared display scale is used only for legibility.
            _paint_contour(result, response >= .75, mark.colour, dashed=True)
    return result


def _paint_labels(image, labels):
    size = max(10, min(24, round(min(image.size) * .018)))
    try:
        font = ImageFont.load_default(size=size)
    except TypeError:  # Pillow 10.0 has no scale parameter.
        font = ImageFont.load_default()
    draw = ImageDraw.Draw(image)
    placed: list[tuple[float, float, float, float]] = []
    for mark, x, y in labels:
        for wording in (mark.text, mark.id):
            left, top, right, bottom = draw.textbbox((0, 0), wording, font=font, stroke_width=1)
            width, height = right-left, bottom-top
            if width > image.width or height > image.height:
                continue
            start_x = min(max(0, round(x)), image.width-width)
            start_y = min(max(0, round(y)), image.height-height)
            tries = (start_y, start_y-height-2, start_y+height+2,
                     start_y-2*(height+2), start_y+2*(height+2))
            for yy in tries:
                bottom_y = yy+height
                if yy < 0 or bottom_y > image.height or any(
                    start_x < x1 and start_x+width > x0 and yy < y1 and bottom_y > y0
                    for x0, y0, x1, y1 in placed
                ):
                    continue
                draw.text((start_x-left, yy-top), wording, font=font, fill=mark.colour,
                          stroke_fill=(0, 0, 0), stroke_width=1)
                placed.append((start_x, yy, start_x+width, bottom_y))
                break
            else:
                continue
            break


def render_combined_overlay(image, packet: UnifiedEvidencePacket, rasters: dict[str, np.ndarray] | None = None):
    """Preserve Q0 and draw one Q1 in heatmap, dashed mask, solid box order."""
    source = Image.fromarray(image) if isinstance(image, np.ndarray) else image
    if source.size != packet.image_size:
        raise ValueError("Q0 dimensions differ from the evidence packet")
    result = source.convert("RGB").copy()
    marks = _display_marks(packet)
    spatial = [proposal for candidate in packet.candidates for proposal in candidate.proposals
               if proposal.proposal_id in marks]
    layers, contours, labels = [], [], []
    box_marks: set[str] = set()
    rasters = rasters or {}
    for proposal in spatial:
        if proposal.kind == "detection":
            continue
        mark = marks[proposal.proposal_id]
        raster = _raster_on_query(proposal, result.size, rasters)
        if proposal.display_range is not None:
            low, high = proposal.display_range
            if raster.min() < low-1e-6 or raster.max() > high+1e-6:
                raise ValueError("Response map exceeds its declared fixed display range")
            response = np.clip((raster-low)/(high-low), 0, 1).astype(np.float32)
            if response.any():
                layers.append((mark, response, proposal.display_alpha))
                y, x = np.unravel_index(np.argmax(response), response.shape)
                labels.append((mark, int(x)+2, int(y)+2))
        elif proposal.kind == "segmentation" or proposal.threshold is not None:
            area = raster > proposal.threshold if proposal.threshold is not None else raster.astype(bool)
            if area.any():
                contours.append((mark, area, proposal.kind == "segmentation"))
                ys, xs = np.nonzero(area)
                labels.append((mark, int(xs.min())+2, int(ys.min())+2))

    result = _paint_heatmaps(result, layers)
    for mark, area, dashed in contours:
        _paint_contour(result, area, mark.colour, dashed=dashed)

    draw = ImageDraw.Draw(result)
    for proposal in spatial:
        if proposal.kind != "detection":
            continue
        mark = marks[proposal.proposal_id]
        if mark.id in box_marks:
            continue
        box_marks.add(mark.id)
        assert proposal.box_xyxy_norm is not None
        x0, y0, x1, y1 = proposal.box_xyxy_norm
        box = (x0*result.width, y0*result.height, min(result.width-1, x1*result.width), min(result.height-1, y1*result.height))
        draw.rectangle(box, outline=mark.colour, width=2)
        labels.append((mark, box[0]+2, box[1]+2))

    _paint_labels(result, sorted(labels, key=lambda row: row[0].id))
    return result if labels else None


def from_tool_payload(detector_id: str, payload: dict, *, image_size, response=None,
                      masks=None) -> list[NormalizedPrediction]:
    """Explicit output contracts; never promote generic maps or unnamed masks to disease labels."""
    if payload.get("output_type") == "image_level_finding_scores":
        return [classification(f"{detector_id}:{i}", detector_id, row["label"], row["score"],
                score_type=payload.get("detection_score_type", payload.get("score_type", "uncalibrated_sigmoid_score")),
                threshold=row.get("threshold", payload.get("threshold")))
                for i, row in enumerate(payload.get("detections", []))]
    if payload.get("output_type") == "spatial_anomaly_response":
        if response is None:
            raise ValueError("Anomaly response normalization requires its actual aligned array")
        display = payload["map"].get("display_scale", {})
        display_range = (display["minimum"], display["maximum"]) if display else payload["map"].get("score_range")
        if display_range is None or display.get("per_image_minmax", False):
            raise ValueError("Anomaly response requires its declared fixed display scale")
        return [anomaly_response(f"{detector_id}:map", detector_id, response, image_size=image_size,
                artifact=payload["map"]["artifact"], score=payload["anomaly_score"],
                score_type=payload["score_type"], display_range=display_range,
                display_alpha=display.get("alpha", .28))]
    if payload.get("output_type") == "native_detections":
        return [detection(row.get("proposal_id", f"{detector_id}:{i}"), detector_id,
                row.get("label"), row["score"], row["box_xyxy"],
                image_size=image_size, source_size=payload.get("source_size"),
                source_to_query=payload.get("source_to_query"),
                score_type=payload.get("score_type", "raw_detection_score"),
                threshold=row.get("threshold", payload.get("threshold")), source_label=row.get("source_label"))
                for i, row in enumerate(payload.get("detections", []))]
    if payload.get("output_type") == "segmentation_masks":
        if masks is None:
            raise ValueError("Segmentation normalization requires its actual binary masks")
        result = []
        for i, row in enumerate(payload.get("segments", [])):
            label = row.get("label")
            result.append(segmentation(row.get("proposal_id", f"{detector_id}:{i}"), detector_id, label,
                masks[row["mask_index"]], image_size=image_size, artifact=row["artifact"],
                source_to_query=payload.get("source_to_query"), score=row.get("score"),
                score_type=payload.get("score_type", "unscored_mask"),
                scope=row.get("scope"),
                parent_proposal_id=row.get("parent_proposal_id"), source_label=row.get("source_label")))
        return result
    raise ValueError("Unsupported detector output type; add an explicit normalizer")
