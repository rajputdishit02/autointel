"""Regression tests using fictional data; not actual market observations."""

import unittest
import pandas as pd

from src.clean_data import clean_vehicles


def listing(**changes):
    row = {
        "Brand": "Ford",
        "Model": "Focus",
        "Year": 2008,
        "Kilometres": "150,000 km",
        "Price": "$4,000",
        "UsedOrNew": "USED",
        "Transmission": "Manual",
        "FuelType": "Petrol",
        "Location": "Footscray, VIC",
    }
    row.update(changes)
    return row


class CleaningTests(unittest.TestCase):
    def test_numeric_parsing_and_age(self):
        data, report = clean_vehicles(pd.DataFrame([listing()]))
        self.assertEqual(len(data), 1)
        self.assertEqual(data.loc[0, "asking_price_aud"], 4000)
        self.assertEqual(data.loc[0, "kilometres"], 150000)
        self.assertEqual(data.loc[0, "vehicle_age_years"], 15)
        self.assertEqual(report["state_counts"], {"VIC": 1})

    def test_invalid_rows_and_duplicate_tracking(self):
        data, report = clean_vehicles(pd.DataFrame([
            listing(), listing(), listing(Price="POA"),
            listing(Year=2024), listing(Kilometres="-50"),
            listing(UsedOrNew="NEW"), listing(Brand="-"),
        ]))
        self.assertEqual(len(data), 1)
        self.assertEqual(sum(report["removed_by_reason"].values()), 6)
        self.assertEqual(report["removed_by_reason"]["duplicate_rows"], 1)

    def test_region_filter(self):
        data, report = clean_vehicles(pd.DataFrame([
            listing(), listing(Location="Sydney, NSW"), listing(Location="-"),
        ]), state="VIC")
        self.assertEqual(len(data), 1)
        self.assertEqual(report["removed_by_reason"]["outside_requested_state"], 2)

    def test_missing_columns(self):
        with self.assertRaisesRegex(ValueError, "Missing required columns"):
            clean_vehicles(pd.DataFrame({"Brand": ["Ford"]}))

    def test_unknown_location_retained_nationally(self):
        data, report = clean_vehicles(pd.DataFrame([listing(Location="-")]))
        self.assertEqual(len(data), 1)
        self.assertEqual(report["state_counts"], {"Unknown": 1})

    def test_infinite_value_rejected(self):
        data, report = clean_vehicles(pd.DataFrame([
            listing(Price="inf"), listing(Kilometres="inf")
        ]))
        self.assertTrue(data.empty)
        self.assertIsNone(report["median_asking_price_aud"])


if __name__ == "__main__":
    unittest.main()
