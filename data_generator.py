"""
data_generator.py
-----------------
Generates synthetic hourly electricity consumption data for N consumers
over a specified number of months.

Consumer Archetypes:
  0 - Residential   : High evening (17h-21h) and night (21h-1h) peaks
  1 - Commercial     : High morning (9h-13h) and early afternoon (13h-17h) peaks
  2 - Industrial     : Flat 24h consumption with slight variation
  3 - Low-Usage      : Uniformly low (e.g., vacant buildings, small apartments)
"""

import numpy as np
import pandas as pd
from typing import Optional


# ─── Hourly profiles (24 values, index = hour 0..23) ─────────────────────────
# Each profile is a relative weight (will be normalized so sum=1).

ARCHETYPE_PROFILES = {
    "Residential": np.array([
        0.4, 0.3, 0.3, 0.3, 0.3, 0.4,   # 0-5h  (night)
        0.6, 0.9, 1.0, 0.7, 0.6, 0.6,   # 6-11h (early morning / morning)
        0.6, 0.7, 0.7, 0.8, 1.2, 1.8,   # 12-17h (afternoon / late afternoon)
        2.0, 1.8, 1.5, 1.2, 0.9, 0.6,   # 18-23h (evening)
    ]),
    "Commercial": np.array([
        0.2, 0.2, 0.2, 0.2, 0.2, 0.3,
        0.5, 0.9, 1.5, 2.0, 2.0, 1.9,
        1.8, 1.9, 1.9, 1.8, 1.5, 1.0,
        0.6, 0.4, 0.3, 0.2, 0.2, 0.2,
    ]),
    "Industrial": np.array([
        1.2, 1.2, 1.2, 1.2, 1.3, 1.4,
        1.5, 1.6, 1.7, 1.8, 1.8, 1.7,
        1.6, 1.7, 1.8, 1.7, 1.6, 1.5,
        1.4, 1.3, 1.3, 1.2, 1.2, 1.2,
    ]),
    "Low-Usage": np.array([
        0.2, 0.2, 0.2, 0.2, 0.2, 0.3,
        0.4, 0.5, 0.5, 0.4, 0.4, 0.4,
        0.4, 0.4, 0.5, 0.5, 0.6, 0.7,
        0.7, 0.6, 0.5, 0.4, 0.3, 0.2,
    ]),
}

# Base mean daily consumption (kWh) per archetype
ARCHETYPE_BASE_KWH = {
    "Residential": 18.0,
    "Commercial":  60.0,
    "Industrial":  200.0,
    "Low-Usage":    5.0,
}

ARCHETYPE_NAMES = list(ARCHETYPE_PROFILES.keys())


def generate_consumers(
    n_consumers: int = 200,
    n_months: int = 12,
    seed: int = 42,
    archetype_weights: Optional[list] = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Generate synthetic hourly electricity consumption data.

    Parameters
    ----------
    n_consumers : int
        Total number of consumers to simulate.
    n_months : int
        Number of months to simulate (starting from 2024-01-01).
    seed : int
        Random seed for reproducibility.
    archetype_weights : list[float] | None
        Probability of each archetype. Defaults to [0.45, 0.30, 0.15, 0.10].

    Returns
    -------
    df_raw : pd.DataFrame
        Long-format DataFrame with columns:
        [consumer_id, archetype, timestamp, hour, weekday, consumption_kw]
    df_meta : pd.DataFrame
        One row per consumer with [consumer_id, archetype].
    """
    rng = np.random.default_rng(seed)

    if archetype_weights is None:
        archetype_weights = [0.45, 0.30, 0.15, 0.10]

    # Assign archetypes
    archetypes = rng.choice(
        ARCHETYPE_NAMES,
        size=n_consumers,
        p=archetype_weights,
    )

    # Build timestamps
    start = pd.Timestamp("2024-01-01")
    end = start + pd.DateOffset(months=n_months)
    timestamps = pd.date_range(start=start, end=end, freq="h", inclusive="left")
    n_hours = len(timestamps)

    records = []
    consumer_meta = []

    for cid in range(n_consumers):
        archetype = archetypes[cid]
        profile = ARCHETYPE_PROFILES[archetype].copy()
        profile = profile / profile.sum()           # normalize to sum=1
        base_kwh = ARCHETYPE_BASE_KWH[archetype]

        # Per-consumer scaling factor (heterogeneity within archetypes)
        scale = rng.lognormal(mean=0.0, sigma=0.3)

        # Seasonal multiplier (higher in winter/summer)
        month_of_year = timestamps.month.values
        season = 1.0 + 0.2 * np.cos(2 * np.pi * (month_of_year - 1) / 12)

        # Day-of-week multiplier (lower on weekends for commercial)
        day_of_week = timestamps.dayofweek.values   # 0=Mon, 6=Sun
        is_weekend = (day_of_week >= 5).astype(float)
        if archetype == "Commercial":
            dow_factor = 1.0 - 0.4 * is_weekend
        elif archetype == "Residential":
            dow_factor = 1.0 + 0.1 * is_weekend
        else:
            dow_factor = np.ones(n_hours)

        # Hourly profile
        hour_of_day = timestamps.hour.values
        hourly_weight = profile[hour_of_day]

        # Expected kWh per hour = base * scale * seasonal * dow * hourly_weight * 24
        expected = base_kwh * scale * season * dow_factor * hourly_weight * 24

        # Add noise
        noise = rng.gamma(shape=5.0, scale=1.0 / 5.0, size=n_hours)
        consumption = expected * noise
        consumption = np.clip(consumption, 0, None)

        df_c = pd.DataFrame({
            "consumer_id": cid,
            "archetype":   archetype,
            "timestamp":   timestamps,
            "hour":        hour_of_day,
            "weekday":     day_of_week,
            "consumption_kw": consumption,
        })
        records.append(df_c)
        consumer_meta.append({"consumer_id": cid, "archetype": archetype})

    df_raw = pd.concat(records, ignore_index=True)
    df_meta = pd.DataFrame(consumer_meta)

    return df_raw, df_meta


def get_archetype_distribution(df_meta: pd.DataFrame) -> pd.DataFrame:
    """Returns count and percentage of each archetype."""
    dist = df_meta["archetype"].value_counts().reset_index()
    dist.columns = ["Archetype", "Count"]
    dist["Percentage (%)"] = (dist["Count"] / dist["Count"].sum() * 100).round(1)
    return dist
