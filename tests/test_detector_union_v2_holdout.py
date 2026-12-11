import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from infra.detector_union_holdout import HOLDOUT2_SEED, checked_holdout2_manifest


class Holdout2IntegrityTests(unittest.TestCase):
    def test_counts_images_and_disjointness(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "images").mkdir()
            cases = []
            for index in range(60):
                cases.append({"id": f"cd-{index:012x}.png", "source": "chestxdet",
                              "original_id": f"new-{index}.png", "label": "abnormal",
                              "gold": ["Fracture"] if index < 30 else ["Fracture", "Nodule"]})
            for index in range(50):
                cases.append({"id": f"sz-{index:012x}.png", "source": "shenzhen",
                              "original_id": f"normal-{index}.png", "label": "normal", "gold": []})
            for case in cases:
                data = f"pixels:{case['id']}".encode()
                (root / "images" / case["id"]).write_bytes(data)
                case["sha256"] = hashlib.sha256(data).hexdigest()
            manifest = {"state": "complete", "selection_seed": HOLDOUT2_SEED, "cases": cases}
            (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            previous = [{"cases": [{"source": "chestxdet", "original_id": "old.png", "sha256": "old"}]},
                        {"cases": [{"original_id": "legacy-montgomery.png", "sha256": "legacy"}]}]
            self.assertEqual(len(checked_holdout2_manifest(root, previous)["cases"]), 110)
            manifest["cases"][0]["original_id"] = "old.png"
            (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "overlap"):
                checked_holdout2_manifest(root, previous)


if __name__ == "__main__":
    unittest.main()
