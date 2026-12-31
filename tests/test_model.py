"""Tests on fictional listings; never report these as market results."""
import unittest
import numpy as np
import pandas as pd
from src.model import (benchmark, conformal_radius, intervals, listing_groups,
                       prepare_features, select_scope, split_indices, train_models)


def fictional_data():
    rng = np.random.default_rng(42)
    rows = []
    for i in range(130):
        brand, model = [("Toyota", "Corolla"), ("Ford", "Focus"), ("Mazda", "3")][i % 3]
        year, km = 2002 + i % 21, 30000 + i * 1300
        price = max(2500, 23000 + (year - 2010) * 650 - km * 0.055 + rng.normal(0, 500))
        rows.append({"brand": brand, "model": model, "year": year, "kilometres": km,
                     "asking_price_aud": round(price), "transmission": "Automatic",
                     "fuel_type": "Unleaded", "state": "VIC" if i % 2 else "NSW"})
    return pd.DataFrame(rows)


class ModelTests(unittest.TestCase):
    def test_groups_do_not_cross_splits(self):
        frame = fictional_data()
        frame = pd.concat([frame, frame.iloc[:6]], ignore_index=True)
        parts = split_indices(frame)
        groups = listing_groups(frame)
        sets = [set(groups.iloc[i]) for i in parts]
        self.assertFalse(sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])
        self.assertEqual(sum(map(len, parts)), len(frame))

    def test_scope(self):
        frame = fictional_data()
        frame.loc[0, "asking_price_aud"] = 3
        self.assertEqual(len(select_scope(frame)), len(frame) - 1)

    def test_interval_contains_prediction(self):
        preds = np.arange(1000, 11000, 1000)
        radius = conformal_radius(preds * 1.1, preds)
        lo, hi = intervals(preds, radius)
        self.assertTrue(np.all(lo <= preds))
        self.assertTrue(np.all(hi >= preds))

    def test_training_and_unknown_category_inference(self):
        data = fictional_data()
        artifact, report = train_models(data)
        self.assertEqual(sum(report["split_rows"].values()), len(data))
        self.assertIn(report["winner"], report["cv"])
        vehicle = data.iloc[0].to_dict()
        vehicle["model"] = "Unseen Model"
        prediction, lo, hi = benchmark(artifact, vehicle)
        self.assertGreater(prediction, 0)
        self.assertLessEqual(lo, prediction)
        self.assertGreaterEqual(hi, prediction)

    def test_model_key_disambiguation(self):
        self.assertIn(" / ", prepare_features(fictional_data()).iloc[0]["model_key"])


if __name__ == "__main__":
    unittest.main()
