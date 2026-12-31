"""Streamlit smoke test: works with or without optional local data/model."""
import unittest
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


if __name__ == "__main__":
    unittest.main()
