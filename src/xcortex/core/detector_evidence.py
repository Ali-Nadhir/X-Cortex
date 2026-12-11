"""Project heterogeneous auxiliary outputs into one ledger and one derived image."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from .messages import Artifact, EvidenceBundle, EvidenceItem
from ..tools.evidence_fusion import (
    NormalizedPrediction, from_tool_payload, fuse_predictions,
    render_combined_overlay, segmentation,
)

SUPPORTED_OUTPUTS = {
    "image_level_finding_scores", "spatial_anomaly_response",
    "native_detections", "segmentation_masks",
}


def _array(item: EvidenceItem, name: str, run_dir: Path) -> np.ndarray:
    """Only read registered, local, non-pickle numeric artifacts."""
    root = run_dir.resolve()
    target = (root / name).resolve()
    if (Path(name).name != name or target.parent != root or target.suffix != ".npy"
            or name not in {artifact.name for artifact in item.artifacts}):
        raise ValueError("Spatial evidence must reference its own local .npy artifact")
    return np.load(target, allow_pickle=False)


def unify_detector_evidence(bundle: EvidenceBundle, run_dir: Path) -> EvidenceItem | None:
    """Keep raw sources for audit; attach their shared representation once.

    Unrecognized outputs remain untouched and retain their original attachments.
    Ground truth is neither needed nor accepted by this interface.
    """
    existing = bundle.by_tool("detector_union")
    if existing is not None:
        return existing
    sources = [item for item in bundle.items if item.payload.get("output_type") in SUPPORTED_OUTPUTS
               or (item.tool == "segmentation" and "structures" in item.payload
                   and (not item.payload["structures"] or any(a.kind == "masks" for a in item.artifacts)))]
    if not sources:
        return None
    if not bundle.normalized_image_path:
        raise ValueError("Unified evidence requires the original normalized query image")
    with Image.open(bundle.normalized_image_path) as source:
        image = source.convert("RGB")
    predictions: list[NormalizedPrediction] = []
    for item in sources:
        payload = item.payload
        if item.tool == "segmentation" and "output_type" not in payload:
            structures = payload["structures"]
            if not structures:
                continue
            mask_artifacts = [a for a in item.artifacts if a.kind == "masks"]
            if len(mask_artifacts) != 1:
                raise ValueError("Unnamed segmentation requires exactly one mask-stack artifact")
            masks = _array(item, mask_artifacts[0].name, run_dir)
            if masks.ndim != 3 or len(masks) != len(structures):
                raise ValueError("Segmentation mask stack does not match its source records")
            for index, (mask, structure) in enumerate(zip(masks, structures)):
                predictions.append(segmentation(
                    f"{item.id}:mask:{index}", item.id, None, mask,
                    image_size=image.size, artifact=mask_artifacts[0].name,
                    scope="unknown", score=structure.get("score"),
                    score_type="predicted_mask_iou", provenance={"tool": item.tool},
                ))
            continue
        kwargs = {}
        if payload["output_type"] == "spatial_anomaly_response":
            kwargs["response"] = _array(item, payload["map"]["artifact"], run_dir)
        elif payload["output_type"] == "segmentation_masks":
            names = {segment["artifact"] for segment in payload.get("segments", [])}
            if not names:
                continue
            if len(names) != 1:
                raise ValueError("A segmentation output requires a single registered mask stack")
            kwargs["masks"] = _array(item, names.pop(), run_dir)
        predictions.extend(from_tool_payload(item.id, payload, image_size=image.size, **kwargs))
    packet = fuse_predictions(predictions, image.size)
    run_dir.mkdir(parents=True, exist_ok=True)
    ledger_path = run_dir / "detector_candidates.json"
    ledger_path.write_text(packet.model_dump_json(indent=2) + "\n", encoding="utf-8")
    artifacts = [Artifact(ledger_path.name, f"/a/{bundle.run_id}/{ledger_path.name}", "json")]
    rasters = {prediction.proposal.proposal_id: prediction.raster for prediction in predictions
               if prediction.raster is not None}
    overlay = render_combined_overlay(image, packet, rasters)
    if overlay is not None:
        name = "overlay_detector_union.png"
        overlay.save(run_dir / name)
        artifacts.append(Artifact(name, f"/a/{bundle.run_id}/{name}", "overlay"))
    ordinal = 1
    while f"DET-{ordinal}" in bundle.ids():
        ordinal += 1
    item = EvidenceItem(
        id=f"DET-{ordinal}", tool="detector_union",
        summary=f"{len(packet.candidates)} candidate groups from {len(sources)} auxiliary sources; all proposals preserved.",
        payload={
            "source_evidence_ids": [source.id for source in sources],
            "candidate_ledger": packet.compact_ledger(),
            "semantics": (
                "Spatial mark IDs link the text to a single annotated copy of Q0. Scores remain source-specific, "
                "not averaged or calibrated. Classifiers have no localization. Unnamed masks and generic "
                "responses do not name a disease. A mask with a parent mark refines that box. "
                "A candidate group may contain multiple locations; "
                "it does not assert a single lesion. Missing proposals do not establish normality."
            ),
        }, artifacts=artifacts,
    )
    bundle.items.append(item)
    return item
