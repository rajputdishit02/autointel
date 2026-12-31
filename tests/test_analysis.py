import unittest
from src.analyze import build_analysis
from test_model import fictional_data


class AnalysisTests(unittest.TestCase):
    def test_aggregate_counts(self):
        data = fictional_data()
        report = build_analysis(data)
        self.assertEqual(report["scoped_listings"], len(data))
        self.assertEqual(sum(row["count"] for row in report["state_summary"]), len(data))
        self.assertEqual(report["vic_scoped_listings"], int(data["state"].eq("VIC").sum()))


if __name__ == "__main__":
    unittest.main()
