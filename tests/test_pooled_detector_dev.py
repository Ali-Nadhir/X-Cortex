import unittest

from infra.pooled_detector_dev import DETECTORS, evaluate_pooled, merge_cohort


class PooledDevelopmentTests(unittest.TestCase):
    def test_union_is_evaluated_per_cohort_without_calling_it_validation(self):
        truth = {"development:a": "abnormal", "development:n": "normal",
                 "holdout1:a": "abnormal", "holdout1:n": "normal"}
        info = {key: {"cohort": key.split(":")[0], "source_id": key, "source": "test", "gold": []}
                for key in truth}
        scores = {detector: {case: 0.0 for case in truth} for detector in DETECTORS}
        scores["yolo"]["development:a"] = 1.0
        scores["glint"]["holdout1:a"] = 1.0
        records = [{"detector": detector, "case_id": case, "score": score}
                   for detector, rows in scores.items() for case, score in rows.items()]
        result = evaluate_pooled(records, truth, info)
        best = result["best_full_coverage"]
        self.assertEqual(best["detectors"], ["yolo", "glint"])
        self.assertEqual(best["abnormal_flagged"], 2)
        self.assertEqual(best["normal_flagged"], 0)
        self.assertEqual(best["per_cohort"]["development"]["abnormal_flagged"], 1)
        self.assertEqual(best["per_cohort"]["holdout1"]["abnormal_flagged"], 1)
        self.assertTrue(result["development_only"])
        self.assertTrue(result["inspected_holdouts_are_not_validation"])

    def test_merge_prefixes_cohort_and_checks_complete_case_identity(self):
        manifest = {"cases": [{"id": "a.png", "source": "chestxdet", "label": "abnormal", "gold": []}]}
        truth, info, records = {}, {}, []
        merge_cohort("development", manifest,
                     [{"detector": "yolo", "case_id": "a.png", "score": 0.2}], truth, info, records)
        self.assertEqual(truth, {"development:a.png": "abnormal"})
        self.assertEqual(records[0]["case_id"], "development:a.png")
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            merge_cohort("development", manifest, [], truth, info, records)


if __name__ == "__main__":
    unittest.main()
