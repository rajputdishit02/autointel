"""Verify the public, model-generated fictional scenario dataset."""
import json
import unittest
from pathlib import Path

from src.public_demo import scenario_key


class PublicDemoTests(unittest.TestCase):
    def test_public_grid_is_complete_and_ordered(self):
        root = Path(__file__).resolve().parents[1]
        demo = json.loads((root / "reports/demo_scenarios.json").read_text())
        report = json.loads((root / "reports/model_report.json").read_text())
        self.assertEqual(demo["processed_csv_sha256"], report["processed_csv_sha256"])
        self.assertEqual(demo["collection_year"], 2023)
        self.assertEqual(demo["model"], report["winner"])
        self.assertEqual(len(demo["grid"]), 360)
        for vehicle in demo["vehicles"]:
            for year in vehicle["years"]:
                for km in demo["mileages"]:
                    for state in demo["states"]:
                        prediction, low, high, sparse = demo["grid"][scenario_key(vehicle["id"],year,km,state)]
                        self.assertGreater(prediction, 0)
                        self.assertLessEqual(low, prediction)
                        self.assertGreaterEqual(high, prediction)
                        self.assertIsInstance(sparse, bool)


if __name__ == "__main__":
    unittest.main()
