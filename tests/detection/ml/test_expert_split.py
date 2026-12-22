import json
import unittest
from pathlib import Path

from src.detection.ml.train.build_expert_split import VALIDATION_SERIES, _role


class ExpertSplitTest(unittest.TestCase):
    def test_validation_is_assigned_by_whole_series(self):
        for series in VALIDATION_SERIES:
            self.assertEqual(_role(f"sht{series}99"), "validation")
        self.assertEqual(_role("sht44338"), "train")
        self.assertEqual(_role("sht46692"), "train")

    def test_current_final_holdout_is_disjoint_from_source_annotations(self):
        if not Path("data/annotations/expert_events_.json").is_file() or not Path("data/holdout").is_dir():
            self.skipTest("Requires local expert annotations and the external holdout directory")
        payload = json.loads(
            Path("data/annotations/expert_events_.json").read_text(encoding="utf-8")
        )
        labeled = {shot["shot_id"].casefold() for shot in payload["shots"]}
        holdout_dir = Path("data/holdout")
        holdout = {path.stem.casefold() for path in holdout_dir.glob("*.SHT")}
        self.assertFalse(labeled & holdout)


if __name__ == "__main__":
    unittest.main()
