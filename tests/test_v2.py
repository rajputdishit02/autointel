"""V2 regression tests, using fictional outcomes except published aggregate checks."""
import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.budget_experiment import (band_intervals, calibrate_bands, choose_weight,
                                   predicted_band, training_weights)
from src.clean_data import clean_vehicles
from src.sensitivity import mileage_sensitivity

ROOT = Path(__file__).resolve().parents[1]


class V2Tests(unittest.TestCase):
    def test_newer_snapshot_requires_right_year(self):
        raw = pd.DataFrame([{"Brand": "Ford", "Model": "Focus", "Year": 2025,
                             "Kilometres": 12000, "Price": 25000, "UsedOrNew": "USED",
                             "Transmission": "Manual", "FuelType": "Unleaded", "Location": "VIC"}])
        self.assertTrue(clean_vehicles(raw, max_year=2023)[0].empty)
        included, report = clean_vehicles(raw, max_year=2026)
        self.assertEqual(included.iloc[0]["vehicle_age_years"], 1)
        self.assertEqual(report["collection_year"], 2026)

    def test_budget_selection_obeys_overall_limit(self):
        def row(weight, global_mae, budget_mae):
            return {"weight": weight, "overall": {"mae_aud": global_mae}, "budget": {"mae_aud": budget_mae}}
        self.assertEqual(choose_weight([row(1, 100, 50), row(2, 101, 40), row(4, 103, 20)]), 2)
        np.testing.assert_array_equal(training_weights([9000, 10000], 4), [4, 1])

    def test_prediction_bands_and_sparse_fallback(self):
        predictions = np.linspace(1000, 50000, 150)
        calibration = calibrate_bands(predictions * .8, predictions)
        self.assertTrue(calibration["bands"][0]["fallback"])
        np.testing.assert_array_equal(predicted_band([14999, 15000, 30000]), [0, 1, 2])
        lo, hi = band_intervals(predictions, calibration)
        self.assertTrue(np.all(lo <= predictions))
        self.assertTrue(np.all(hi >= predictions))

    def test_mileage_sensitivity_grid(self):
        demo = json.loads((ROOT / "reports/demo_scenarios.json").read_text())
        points = mileage_sensitivity(demo, "Ford Focus", 2008, 150000, "VIC")
        self.assertEqual(len(points), len(demo["mileages"]))
        self.assertEqual(next(p for p in points if p["odometer_km"] == 150000)["difference_aud"], 0)

    def test_experiment_reuses_report_split(self):
        exp = json.loads((ROOT / "reports/budget_experiment.json").read_text())
        original = json.loads((ROOT / "reports/model_report.json").read_text())
        self.assertEqual(exp["processed_csv_sha256"], original["processed_csv_sha256"])
        self.assertAlmostEqual(exp["test_comparison"]["original"]["overall"]["mae_aud"],
                               original["held_out_test"][original["winner"]]["mae_aud"], places=5)
        self.assertIn("not independent", exp["test_notice"])

    def test_market_context_dated_and_separate(self):
        data = json.loads((ROOT / "reports/recent_market.json").read_text())
        self.assertEqual(data["months"][-1]["month"], data["latest"]["month"])
        self.assertTrue(all(row["url"].startswith("https://www.aada.asn.au/") for row in data["months"]))
        self.assertIn("no live feed", data["notice"])
