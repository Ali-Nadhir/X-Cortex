import unittest

from infra.detector_union_frozen import evaluate_frozen
from infra.glint_dev_eval import evaluate_glint_addition, evaluate_glint_subsets, quantile


class GlintDevelopmentEvaluationTests(unittest.TestCase):
    def test_linear_quantile(self):
        values = [float(index) for index in range(20)]
        self.assertAlmostEqual(quantile(values, 0.95), 18.05)
        self.assertEqual(quantile(values, 1.0), 19.0)
        self.assertEqual(quantile(values, 0.0), 0.0)

    def test_frozen_glint_maps_count_only_above_the_cut(self):
        spec = {
            "schema_version": 1, "id": "glint-test", "flag_rule": "score > cut",
            "detectors": {"yolo": {"role": "location", "cut": 0.25},
                          "glint": {"role": "coverage", "cut": 0.5}},
        }
        truth = {"a": "abnormal", "n": "normal"}
        records = [
            {"detector": "yolo", "case_id": "a", "score": 0.0, "details": {"boxes": []}},
            {"detector": "yolo", "case_id": "n", "score": 0.0, "details": {"boxes": []}},
            {"detector": "glint", "case_id": "a", "score": 0.8, "details": {"map_shape": [64, 64]}},
            {"detector": "glint", "case_id": "n", "score": 0.5, "details": {"map_shape": [64, 64]}},
        ]
        result = evaluate_frozen(records, truth, spec)
        self.assertEqual(result["locations"]["abnormal_images_with_maps"], 1)
        self.assertEqual(result["locations"]["normal_images_with_maps"], 0)
        self.assertEqual(result["locations"]["abnormal_images_with_any_location"], 1)
        records[-1]["details"] = {}
        with self.assertRaisesRegex(ValueError, "dense-map"):
            evaluate_frozen(records, truth, spec)

    def test_glint_is_added_without_changing_the_frozen_team(self):
        spec = {
            "schema_version": 1, "id": "test", "flag_rule": "score > cut",
            "detectors": {"yolo": {"role": "location", "cut": 0.25},
                          "densenet": {"role": "coverage", "cut": 1.0}},
        }
        truth = {"a": "abnormal", "b": "abnormal", "n1": "normal", "n2": "normal"}
        boxes = {"a": [0.3], "b": [], "n1": [0.4], "n2": []}
        dense = {"a": 2.0, "b": 0.0, "n1": 0.0, "n2": 0.0}
        base = ([{"detector": "yolo", "case_id": case, "score": max(values, default=0.0),
                  "details": {"boxes": [{"score": score} for score in values]}}
                 for case, values in boxes.items()]
                + [{"detector": "densenet", "case_id": case, "score": score}
                   for case, score in dense.items()])
        glint_scores = {"a": 0.1, "b": 0.8, "n1": 0.1, "n2": 0.2}
        glint = [{"case_id": case, "score": score} for case, score in glint_scores.items()]
        result = evaluate_glint_addition(base, glint, truth, spec)
        self.assertEqual(result["baseline_union"]["missed_abnormal"], ["b"])
        self.assertEqual(result["best_full_coverage"]["policy"], "fixed_0.5")
        self.assertEqual(result["best_full_coverage"]["frozen_plus_glint"]["abnormal_flagged"], 2)
        self.assertEqual(result["best_full_coverage"]["frozen_plus_glint"]["normal_flagged"], 1)
        self.assertAlmostEqual(result["glint_auc"], 0.625)
        self.assertTrue(result["development_only"])
        self.assertFalse(result["holdout_scores_used"])

        subsets = evaluate_glint_subsets(base, glint, truth, spec)
        best = subsets["best_full_coverage"]
        self.assertEqual(best["detectors"], ["densenet", "glint"])
        self.assertEqual(best["abnormal_flagged"], 2)
        self.assertEqual(best["normal_flagged"], 0)
        self.assertFalse(subsets["old_cuts_changed"])


if __name__ == "__main__":
    unittest.main()
