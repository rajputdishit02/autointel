import unittest
from src.benchmark import closest_listings, listing_comparison
from test_model import fictional_data


class BenchmarkTests(unittest.TestCase):
    def test_compares_same_make_and_model(self):
        data = fictional_data()
        vehicle = data.iloc[0].to_dict()
        result = closest_listings(data, vehicle, limit=5)
        self.assertEqual(len(result), 5)
        self.assertTrue(result["brand"].eq(vehicle["brand"]).all())
        self.assertTrue(result["model"].eq(vehicle["model"]).all())
        self.assertEqual(result.iloc[0]["distance"], 0)

    def test_comparison(self):
        result = listing_comparison(8000, 10000, 7000, 13000)
        self.assertEqual(result["difference_percent"], -20)
        self.assertEqual(result["position"], "Within historical interval")
        self.assertEqual(listing_comparison(14000, 10000, 7000, 13000)["position"], "Above historical interval")


if __name__ == "__main__":
    unittest.main()
