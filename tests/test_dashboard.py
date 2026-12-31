"""Streamlit smoke test: works with or without optional local data/model."""
import unittest
import pandas as pd
from pathlib import Path
from streamlit.testing.v1 import AppTest


class DashboardTests(unittest.TestCase):
    def test_dashboard_starts(self):
        root = Path(__file__).resolve().parents[1]
        app = AppTest.from_file(str(root / "app.py"), default_timeout=60).run()
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(app.title[0].value, "AutoIntel")
        if (root / "data/processed/vehicles.csv").exists():
            self.assertIn("Listings", [m.label for m in app.metric])


    def test_authorised_snapshot_upload_retraining(self):
        root = Path(__file__).resolve().parents[1]
        app = AppTest.from_file(str(root / "app.py"), default_timeout=60).run()
        # All observations here are fictional test fixtures, not market evidence.
        frame = pd.DataFrame([{
            "Brand": "Toyota" if i % 2 else "Ford", "Model": "Corolla" if i % 2 else "Focus",
            "Year": 2024 + i % 2, "Kilometres": 5000 + i * 1100,
            "Price": 32000 - i * 120 + (i % 3) * 200, "UsedOrNew": "USED",
            "Transmission": "Automatic", "FuelType": "Unleaded", "Location": "VIC"
        } for i in range(90)])
        app.get("file_uploader")[0].upload("fictional_snapshot.csv", frame.to_csv(index=False).encode(), "text/csv").run()
        self.assertEqual(len(app.exception), 0)
        year = next(x for x in app.number_input if x.label == "Dataset collection year")
        year.set_value(2025).run()
        self.assertEqual(len(app.exception), 0)
        self.assertIn("90 in-scope listings", [x.value for x in app.success])
        next(x for x in app.button if x.label == "Train & evaluate uploaded dataset").click().run()
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(app.session_state["uploaded_model"][2]["collection_year"], 2025)
        self.assertIn("Historical estimate", [x.label for x in app.metric])
        next(x for x in app.number_input if x.label == "Dataset collection year").set_value(2026).run()
        self.assertEqual(len(app.exception), 0)
        self.assertNotIn("uploaded_model", app.session_state)
        self.assertNotIn("Historical estimate", [x.label for x in app.metric])


if __name__ == "__main__":
    unittest.main()
