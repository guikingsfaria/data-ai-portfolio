"""Synthetic supply-chain order generation.

The data are entirely synthetic (seeded, reproducible) and contain no
employer or customer information. Every feature is something that would be
known at the moment a delivery date is promised; anything only known after
delivery (actual delivery date, realised delay) is deliberately excluded
from the feature set to avoid target leakage.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

CATEGORIES = ["laptop", "monitor", "server", "accessory", "workstation"]
REGIONS = ["london", "midlands", "north", "scotland", "wales", "south_west"]
CARRIERS = ["carrier_a", "carrier_b", "carrier_c"]

# Columns the model is allowed to see: all known at promise time.
FEATURES = [
    "product_category",
    "region",
    "carrier",
    "warehouse_load",
    "distance_km",
    "weight_kg",
    "items_count",
    "promised_lead_days",
    "manual_lead_time",
    "stock_available",
    "supplier_delay_days",
    "address_quality_score",
    "weather_risk_forecast",
    "order_weekday",
    "is_peak_season",
]
CATEGORICAL = ["product_category", "region", "carrier"]
NUMERIC = [c for c in FEATURES if c not in CATEGORICAL]
TARGET = "delivered_late"

# Columns that exist in the raw extract but must never reach the model.
LEAKAGE_COLUMNS = ["actual_delivery_date", "realised_delay_days"]


def generate_orders(n: int = 6000, seed: int = 42) -> pd.DataFrame:
    """Generate ``n`` synthetic orders spanning January-June 2025.

    Late delivery is sampled from a logistic model of the promise-time
    features, so the signal is real but noisy: no model can be perfect,
    which is exactly the situation a delivery-promise team faces.
    A mild drift is built in: carrier_b deteriorates in the final two
    months, so a purely random train/test split would flatter the model.
    """
    rng = np.random.default_rng(seed)

    order_date = pd.Timestamp("2025-01-01") + pd.to_timedelta(
        np.sort(rng.integers(0, 181, n)), unit="D"
    )
    category = rng.choice(CATEGORIES, n, p=[0.34, 0.22, 0.12, 0.20, 0.12])
    region = rng.choice(REGIONS, n, p=[0.30, 0.18, 0.18, 0.12, 0.10, 0.12])
    carrier = rng.choice(CARRIERS, n, p=[0.45, 0.35, 0.20])

    warehouse_load = rng.beta(5, 3, n)  # typically busy
    distance_km = np.round(rng.gamma(2.2, 90, n), 1)
    weight_kg = np.round(
        np.where(
            np.isin(category, ["server", "workstation"]),
            rng.gamma(3.0, 6.0, n),
            rng.gamma(2.0, 1.5, n),
        ),
        2,
    )
    items_count = rng.integers(1, 6, n)
    promised_lead_days = rng.choice([2, 3, 4, 5, 7, 10], n,
                                    p=[0.15, 0.25, 0.25, 0.20, 0.10, 0.05])
    manual_lead_time = (rng.random(n) < 0.18).astype(int)
    stock_available = (rng.random(n) < 0.82).astype(int)
    supplier_delay_days = np.where(
        stock_available == 1, 0, rng.integers(1, 9, n)
    )
    address_quality_score = np.round(rng.beta(8, 2, n), 3)
    weather_risk_forecast = np.round(rng.beta(2, 6, n), 3)
    weekday = getattr(order_date, "day_of_week", None)
    order_weekday = (weekday if weekday is not None
                     else order_date.dayofweek).to_numpy()
    is_peak_season = np.isin(order_date.month.to_numpy(), [6]).astype(int)

    # --- latent late-delivery risk (log-odds) ---
    logit = np.full(n, -3.55)
    logit += 1.55 * warehouse_load
    logit += 0.0016 * distance_km
    logit += 0.035 * weight_kg
    logit += 0.10 * (items_count - 1)
    logit -= 0.16 * promised_lead_days          # longer promise, less risk
    logit += 0.55 * manual_lead_time            # hand-set lead times mislead
    logit += 0.28 * supplier_delay_days
    logit -= 1.15 * (address_quality_score - 0.8)
    logit += 0.85 * weather_risk_forecast
    logit += np.where(order_weekday >= 4, 0.30, 0.0)   # Fri/Sat orders
    logit += 0.35 * is_peak_season
    logit += np.select(
        [carrier == "carrier_b", carrier == "carrier_c"], [0.30, -0.15], 0.0
    )
    logit += np.select(
        [region == "scotland", region == "wales"], [0.30, 0.18], 0.0
    )
    logit += np.where(category == "server", 0.30, 0.0)

    # Drift: carrier_b gets worse from May onwards.
    late_period = order_date >= pd.Timestamp("2025-05-01")
    logit += np.where(late_period & (carrier == "carrier_b"), 0.55, 0.0)

    p_late = 1.0 / (1.0 + np.exp(-logit))
    delivered_late = (rng.random(n) < p_late).astype(int)
    realised_delay_days = np.where(
        delivered_late == 1, rng.integers(1, 8, n), -rng.integers(0, 3, n)
    )

    df = pd.DataFrame(
        {
            "order_id": [f"ORD-{i:05d}" for i in range(n)],
            "order_date": order_date,
            "product_category": category,
            "region": region,
            "carrier": carrier,
            "warehouse_load": np.round(warehouse_load, 3),
            "distance_km": distance_km,
            "weight_kg": weight_kg,
            "items_count": items_count,
            "promised_lead_days": promised_lead_days,
            "manual_lead_time": manual_lead_time,
            "stock_available": stock_available,
            "supplier_delay_days": supplier_delay_days,
            "address_quality_score": address_quality_score,
            "weather_risk_forecast": weather_risk_forecast,
            "order_weekday": order_weekday,
            "is_peak_season": is_peak_season,
            "actual_delivery_date": order_date
            + pd.to_timedelta(promised_lead_days + realised_delay_days, unit="D"),
            "realised_delay_days": realised_delay_days,
            TARGET: delivered_late,
        }
    )
    return df.sort_values("order_date").reset_index(drop=True)


def temporal_split(df: pd.DataFrame, test_fraction: float = 0.30):
    """Split by order date: the model is always tested on its future."""
    cut = int(len(df) * (1 - test_fraction))
    train, test = df.iloc[:cut].copy(), df.iloc[cut:].copy()
    assert train["order_date"].max() <= test["order_date"].min()
    return train, test
