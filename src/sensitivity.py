"""One-factor-at-a-time comparisons for the public hypothetical grid."""
from src.public_demo import scenario_key


def mileage_sensitivity(demo, vehicle_id, year, kilometres, state):
    """Return predictions with mileage changed while make/year/state stay fixed."""
    reference = demo["grid"][scenario_key(vehicle_id, year, kilometres, state)][0]
    return [
        {"odometer_km": km, "estimate_aud": point,
         "lower_aud": lower, "upper_aud": upper,
         "difference_aud": point - reference, "sparse": sparse}
        for km in sorted(demo["mileages"])
        for point, lower, upper, sparse in [demo["grid"][scenario_key(vehicle_id, year, km, state)]]
    ]
