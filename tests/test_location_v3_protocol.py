from pathlib import Path
import unittest

from infra.location_v3_protocol import build_messages, fallback_boxes, select_display, top_map_index


class LocationV3ProtocolTests(unittest.TestCase):
    def setUp(self):
        self.spec = {"detectors": {"yolo": {"cut": 0.03}, "glint": {"cut": 0.92}}}

    def test_glint_is_primary_and_yolo_is_only_the_fallback(self):
        self.assertEqual(select_display(0.93, 0.5, self.spec), "glint_map")
        self.assertEqual(select_display(0.92, 0.5, self.spec), "yolo_boxes")
        self.assertEqual(select_display(0.5, 0.03, self.spec), "none")

    def test_fallback_keeps_only_three_highest_scoring_unnamed_boxes(self):
        record = {"details": {"boxes": [
            {"score": 0.04, "box_xyxy_norm": [0, 0, 1, 1]},
            {"score": 0.9, "box_xyxy_norm": [0.1, 0.1, 0.2, 0.2]},
            {"score": 0.8, "box_xyxy_norm": [0.2, 0.2, 0.3, 0.3]},
            {"score": 0.7, "box_xyxy_norm": [0.3, 0.3, 0.4, 0.4]},
            {"score": 0.6, "box_xyxy_norm": [0.4, 0.4, 0.5, 0.5]},
        ]}}
        self.assertEqual(fallback_boxes(record, self.spec),
                         [[0.1, 0.1, 0.2, 0.2], [0.2, 0.2, 0.3, 0.3], [0.3, 0.3, 0.4, 0.4]])

    def test_map_selection_uses_prompt_index_only(self):
        record = {"details": {"prompt_probabilities": {
            "Atelectasis": 0.1, "Calcification": 0.2, "Cardiomegaly": 0.3, "Consolidation": 0.4,
            "Diffuse Nodule": 0.5, "Effusion": 0.6, "Emphysema": 0.7, "Fibrosis": 0.8,
            "Fracture": 0.9, "Mass": 0.1, "Nodule": 0.2, "Pleural Thickening": 0.3, "Pneumothorax": 0.4,
        }}}
        self.assertEqual(top_map_index(record), 8)

    def test_overlay_prompt_has_two_images_and_no_detector_metadata(self):
        baseline = build_messages(Path("q0.png"))
        located = build_messages(Path("q0.png"), Path("q1.png"))
        self.assertEqual(sum(part["type"] == "image" for part in baseline[1]["content"]), 1)
        self.assertEqual(sum(part["type"] == "image" for part in located[1]["content"]), 2)
        marker_text = located[1]["content"][2]["text"]
        for forbidden in ("GLINT", "YOLO", "confidence", "Fracture", "Nodule"):
            self.assertNotIn(forbidden, marker_text)


if __name__ == "__main__":
    unittest.main()
