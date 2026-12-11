import json

import numpy as np
import pytest
from pydantic import ValidationError

from xcortex.tools.evidence_fusion import (
    Proposal, anomaly_response, classification, detection, from_tool_payload,
    fuse_predictions, render_combined_overlay, segmentation,
)


def test_classifier_has_no_spatial_geometry_or_fabricated_overlay():
    prediction = classification("x:effusion", "xrv", "Pleural_Effusion", .7,
                                score_type="raw_sigmoid", threshold=.1)
    packet = fuse_predictions([prediction], (24, 20))
    assert packet.candidates[0].label == "Effusion"
    assert packet.candidates[0].proposals[0].box_xyxy_norm is None
    assert render_combined_overlay(np.zeros((20, 24), np.uint8), packet) is None
    with pytest.raises(ValidationError, match="classifier"):
        Proposal(**{**prediction.proposal.model_dump(), "box_xyxy_norm": [0, 0, .5, .5]})


def test_fusion_retains_each_model_and_each_distinct_lesion_without_score_average():
    proposals = [classification("x", "xrv", "Effusion", .9, score_type="sigmoid"),
                 classification("z", "chexzero", "pleural effusion", -.2, score_type="cosine"),
                 detection("b1", "boxes", "Effusion", .3, [2, 2, 5, 5], image_size=(20, 20)),
                 detection("b2", "boxes", "Effusion", .2, [12, 12, 15, 15], image_size=(20, 20))]
    packet = fuse_predictions(proposals, (20, 20))
    assert len(packet.candidates) == 1
    assert {p.proposal_id for p in packet.candidates[0].proposals} == {"x", "z", "b1", "b2"}
    assert {p.score for p in packet.candidates[0].proposals} == {.9, -.2, .3, .2}
    assert fuse_predictions(list(reversed(proposals)), (20, 20)) == packet
    with pytest.raises(ValueError, match="unique"):
        fuse_predictions(proposals + proposals[:1], (20, 20))


def test_boxes_require_explicit_inverse_mapping_for_resized_or_cropped_input():
    with pytest.raises(ValueError, match="explicit"):
        detection("a", "box", "Mass", .7, [2, 1, 6, 5], image_size=(20, 20), source_size=(10, 10))
    p = detection("a", "box", "Mass", .7, [2, 1, 6, 5], image_size=(20, 20), source_size=(10, 10),
                  source_to_query=[[2, 0, 0], [0, 2, 0], [0, 0, 1]])
    assert p.proposal.box_xyxy_norm == pytest.approx((.2, .1, .6, .5))
    with pytest.raises(ValueError, match="Native box"):
        detection("bad", "box", "Mass", .8, [-1, 1, 3, 3], image_size=(20, 20))


def test_segmentation_maps_back_to_q0_and_combines_with_boxes_without_modifying_original():
    original = np.full((20, 20), 100, np.uint8)
    saved = original.copy()
    native_mask = np.zeros((4, 4), np.uint8); native_mask[1:3, 1:3] = 1
    p = segmentation("mask", "segmenter", "Fracture", native_mask, image_size=(20, 20), artifact="mask.npy",
                     source_to_query=[[2, 0, 4], [0, 2, 2], [0, 0, 1]])
    box = detection("box", "detector", "Mass", .7, [12, 12, 18, 18], image_size=(20, 20))
    assert p.proposal.box_xyxy_norm == pytest.approx((.3, .2, .5, .4))
    assert p.proposal.box_origin == "mask_extent"
    packet = fuse_predictions([p, box], (20, 20))
    overlay = render_combined_overlay(original, packet, {"mask": p.raster})
    assert overlay is not None and overlay.size == (20, 20)
    assert not np.array_equal(np.asarray(overlay), np.repeat(original[..., None], 3, axis=2))
    assert np.array_equal(original, saved) and native_mask.sum() == 4
    ledger = packet.compact_ledger()
    text = json.dumps(ledger)
    assert "mask.npy" not in text and "raster_artifact" not in text
    assert "mask_extent" in text and "source_to_query" not in text
    with pytest.raises(ValueError, match="Missing raster"):
        render_combined_overlay(original, packet)


def test_exact_duplicate_display_marks_keep_all_source_proposals():
    one = detection("a", "model-a", "Mass", .8, [2, 2, 8, 8], image_size=(16, 16))
    two = detection("b", "model-b", "Mass", .2, [2, 2, 8, 8], image_size=(16, 16))
    image = np.zeros((16, 16), np.uint8)
    packet = fuse_predictions([one, two], (16, 16))
    assert len(packet.candidates[0].proposals) == 2
    assert np.array_equal(np.asarray(render_combined_overlay(image, packet)),
                          np.asarray(render_combined_overlay(image, fuse_predictions([one], (16, 16)))))


def test_generic_response_is_not_a_named_finding_or_native_box():
    response = np.zeros((16, 16), np.float32); response[4:8, 4:8] = .9
    p = anomaly_response("map", "anomalyclip", response, image_size=(16, 16), artifact="response.npy",
                         score=.8, score_type="patch_response", threshold=.5)
    packet = fuse_predictions([p], (16, 16))
    assert packet.candidates[0].label is None and packet.candidates[0].scope == "unknown"
    assert p.proposal.box_xyxy_norm is None
    assert render_combined_overlay(np.zeros((16, 16), np.uint8), packet, {"map": p.raster}) is not None
    with pytest.raises(ValidationError, match="generic response"):
        Proposal(**{**p.proposal.model_dump(), "label": "Pneumothorax"})
    with pytest.raises(ValueError, match="aligned"):
        anomaly_response("bad", "generic", response[:, :8], image_size=(16, 16), artifact="map.npy", score=.8, score_type="raw")


def test_existing_xrv_payload_normalizes_thresholded_candidates_without_using_medsiglip():
    payload = {"output_type": "image_level_finding_scores", "threshold": .2,
               "pathology_scores": {"Effusion": .6, "Mass": .1},
               "detections": [{"label": "Effusion", "score": .6}]}
    result = from_tool_payload("xrv", payload, image_size=(16, 16))
    assert len(result) == 1 and result[0].proposal.label == "Effusion"
    assert result[0].proposal.threshold == .2 and result[0].proposal.kind == "classification"


def test_anomalyclip_bridge_renders_fixed_scale_without_fabricating_a_lesion_threshold():
    response = np.zeros((16, 16), np.float32)
    response[4:8, 4:8] = 2
    payload = {"output_type": "spatial_anomaly_response", "anomaly_score": .8,
               "score_type": "anomalyclip_normal_abnormal_softmax", "threshold": .5,
               "map": {"artifact": "map.npy", "display_scale": {
                   "minimum": 0, "maximum": 4, "per_image_minmax": False, "alpha": .35}}}
    p = from_tool_payload("anomalyclip", payload, image_size=(16, 16), response=response)[0]
    assert p.proposal.threshold is None and p.proposal.display_range == (0, 4)
    original = np.full((16, 16), 100, np.uint8)
    packet = fuse_predictions([p], (16, 16))
    overlay = render_combined_overlay(original, packet, {p.proposal.proposal_id: p.raster})
    assert overlay is not None
    assert tuple(np.asarray(overlay)[0, 0]) == (100, 100, 100)
    assert tuple(np.asarray(overlay)[5, 5]) != (100, 100, 100)
    assert np.all(original == 100)
    with pytest.raises(ValueError, match="fixed display scale"):
        from_tool_payload("map", {**payload, "map": {"artifact": "map.npy"}}, image_size=(16, 16), response=response)
    with pytest.raises(ValueError, match="declared fixed display range"):
        render_combined_overlay(original, packet, {p.proposal.proposal_id: response*3})


def test_combined_overlay_uses_linked_mark_labels_and_draws_solid_boxes_last(monkeypatch):
    from PIL import ImageDraw

    size = (258, 180)
    original = np.full((size[1], size[0]), 100, np.uint8)
    named_box = detection("yolo:box", "YOLO", "Pleural effusion", .85, [24, 28, 130, 128], image_size=size)
    mask = np.zeros_like(original)
    mask[40:150, 45:170] = 1
    outline = segmentation("medsam:mask", "MedSAM", "Effusion", mask, image_size=size,
                           artifact="mask.npy", parent_proposal_id=named_box.proposal.proposal_id)
    response = np.zeros_like(original, dtype=np.float32)
    response[12:130, 60:190] = .8
    heatmap = anomaly_response("qfae:map", "QFAE", response, image_size=size, artifact="heat.npy",
                               score=.8, score_type="reconstruction", display_range=(0, 1))
    packet = fuse_predictions([heatmap, outline, named_box], size)
    ledger = [row for group in packet.compact_ledger()["candidates"] for row in group["proposals"]]
    by_kind = {row["kind"]: row for row in ledger}
    assert by_kind["detection"]["source_label"] == "Pleural effusion"
    assert by_kind["detection"]["mark_text"] == "B01 Effusion"
    assert by_kind["segmentation"]["mark_text"] == "M01 Effusion"
    assert by_kind["segmentation"]["parent_mark_id"] == "B01"
    assert by_kind["anomaly_response"]["mark_text"] == "H01 Abnormal area"
    assert by_kind["anomaly_response"]["label"] is None

    drawn = []
    write = ImageDraw.ImageDraw.text

    def capture(draw, xy, wording, *args, **kwargs):
        drawn.append(wording)
        return write(draw, xy, wording, *args, **kwargs)

    monkeypatch.setattr(ImageDraw.ImageDraw, "text", capture)
    overlay = render_combined_overlay(original, packet, {"qfae:map": heatmap.raster, "medsam:mask": outline.raster})
    assert overlay is not None
    assert set(drawn) == {row["mark_text"] for row in ledger}
    pixels = np.asarray(overlay)
    assert tuple(pixels[40, 130]) == (0, 211, 255)  # Box above both the heatmap and mask edge.
    assert tuple(pixels[149, 160]) == (255, 190, 51)  # Mask outline dash.
    assert tuple(pixels[149, 162]) == (100, 100, 100)  # Dash gap.
    assert np.all(original == 100)


def test_unnamed_box_and_mask_keep_one_explicit_refinement_chain():
    size = (16, 16)
    area = np.zeros((16, 16), bool)
    area[4:9, 5:10] = 1
    box = detection("box", "detector", None, .86, [2, 2, 13, 13], image_size=size)
    mask = segmentation("mask", "MedSAM", None, area, image_size=size, artifact="mask.npy",
                        parent_proposal_id="box")
    with pytest.raises(ValueError, match="needs a box"):
        fuse_predictions([mask], size)
    packet = fuse_predictions([box, mask], size)
    ledger = [row for group in packet.compact_ledger()["candidates"] for row in group["proposals"]]
    assert {row["mark_text"] for row in ledger} == {"B01 Abnormal area", "M01 Abnormal area"}
    assert next(row for row in ledger if row["kind"] == "segmentation")["parent_mark_id"] == "B01"


def test_multiple_heatmap_sources_have_distinct_mark_ids_and_bounded_fill():
    size = (190, 125)
    image = np.full((size[1], size[0]), 100, np.uint8)
    left, right = np.zeros_like(image, dtype=np.float32), np.zeros_like(image, dtype=np.float32)
    left[10:90, 15:100] = 1
    right[10:90, 70:155] = 1
    predictions = [
        anomaly_response(source, source, response, image_size=size, artifact=f"{source}.npy",
                         score=.5, score_type="response", display_range=(0, 1), display_alpha=.8)
        for source, response in (("left", left), ("right", right))
    ]
    packet = fuse_predictions(predictions, size)
    ledger = [row for group in packet.compact_ledger()["candidates"] for row in group["proposals"]]
    assert {row["mark_text"] for row in ledger} == {"H01 Abnormal area", "H02 Abnormal area"}
    overlay = render_combined_overlay(image, packet, {"left": left, "right": right})
    assert overlay is not None
    pixels = np.asarray(overlay).astype(int)
    assert not np.array_equal(pixels[60, 50], pixels[60, 130])
    assert abs(pixels[60, 85] - 100).max() <= 35  # Faint fill even at an overlap.
    assert np.all(image == 100)


def test_native_detection_and_unnamed_segmentation_contracts_remain_distinct():
    box = from_tool_payload("det", {"output_type": "native_detections", "detections": [
        {"label": "Mass", "score": .9, "box_xyxy": [1, 2, 7, 9]}]}, image_size=(16, 16))[0]
    mask = np.zeros((16, 16), np.uint8)
    mask[2:5, 2:5] = 1
    segment = from_tool_payload("sam", {"output_type": "segmentation_masks", "segments": [
        {"mask_index": 0, "artifact": "masks.npy", "score": .9}]}, image_size=(16, 16), masks=[mask])[0]
    assert box.proposal.box_origin == "native"
    assert segment.proposal.box_origin == "mask_extent"
    assert segment.proposal.label is None and segment.proposal.scope == "unknown"
    packet = fuse_predictions([box, segment], (16, 16))
    assert len(packet.candidates) == 2
    with pytest.raises(ValueError, match="explicit normalizer"):
        from_tool_payload("legacy-sam", {"structures": []}, image_size=(16, 16))
    with pytest.raises(ValueError, match="actual binary masks"):
        from_tool_payload("sam", {"output_type": "segmentation_masks"}, image_size=(16, 16))


def test_unlabelled_sources_do_not_falsely_agree_on_one_candidate():
    mask = np.zeros((16, 16), np.uint8)
    mask[2:5, 2:5] = 1
    one = segmentation("sam:1", "sam", None, mask, image_size=(16, 16),
                       artifact="masks.npy", scope="unknown")
    two = segmentation("sam:2", "sam", None, mask, image_size=(16, 16),
                       artifact="masks.npy", scope="unknown")
    packet = fuse_predictions([one, two], (16, 16))
    assert len(packet.candidates) == 2
    assert all(len(candidate.proposals) == 1 for candidate in packet.candidates)
