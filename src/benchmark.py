"""Comparable-listing search and historical price comparison."""
import pandas as pd
from src.model import TARGET


def closest_listings(data, vehicle, limit=8):
    """Known same make/model, ranked by model year, kilometres and state.

    This is transparent heuristic distance, not an additional ML model.
    The list contains historical examples, never live offers.
    """
    matches = data[
        data["brand"].eq(vehicle["brand"]) & data["model"].eq(vehicle["model"])
    ].copy()
    if matches.empty:
        return matches
    matches["distance"] = (
        (matches["year"] - vehicle["year"]).abs() / 3
        + (matches["kilometres"] - vehicle["kilometres"]).abs() / 50000
        + (~matches["state"].eq(vehicle["state"]).fillna(False)).astype(int) * .5
    )
    return matches.sort_values("distance").head(limit)


def listing_comparison(asking_price, estimate, lower, upper):
    if estimate <= 0:
        raise ValueError("Estimate must be positive.")
    if asking_price < lower:
        label = "Below historical interval"
    elif asking_price > upper:
        label = "Above historical interval"
    else:
        label = "Within historical interval"
    return {"difference_aud": asking_price - estimate,
            "difference_percent": (asking_price - estimate) / estimate * 100,
            "position": label}
