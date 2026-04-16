"""
feature_extraction.py
---------------------
Extracts 14 consumer-level features from raw hourly consumption data.

Time Segment Definitions (hour boundaries):
  - Early Morning : 07h – 09h
  - Morning       : 09h – 13h
  - Early Afternoon: 13h – 17h
  - Late Afternoon : 17h – 21h
  - Evening        : 21h – 01h  (21,22,23,0)
  - Night          : 01h – 07h  (1,2,3,4,5,6)
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


# ─── Time segment hour sets ────────────────────────────────────────────────────
SEGMENTS = {
    "Early Morning": set(range(7, 9)),     # 07:00 – 08:59
    "Morning":       set(range(9, 13)),    # 09:00 – 12:59
    "Early Afternoon": set(range(13, 17)), # 13:00 – 16:59
    "Late Afternoon":  set(range(17, 21)), # 17:00 – 20:59
    "Evening":       {21, 22, 23, 0},      # 21:00 – 00:59
    "Night":         set(range(1, 7)),     # 01:00 – 06:59
}

SEGMENT_COLS = [
    "pct_early_morning",
    "pct_morning",
    "pct_early_afternoon",
    "pct_late_afternoon",
    "pct_evening",
    "pct_night",
]

ALL_FEATURE_COLS = SEGMENT_COLS + [
    "total_kwh",
    "avg_annual_kwh",
    "avg_monthly_kwh",
    "avg_weekly_kwh",
    "avg_daily_kwh",
    "avg_hourly_kwh",
    "pct_weekend",
    "pct_workday",
]

FEATURE_LABELS = {
    "pct_early_morning":    "% Early Morning (7-9h)",
    "pct_morning":          "% Morning (9-13h)",
    "pct_early_afternoon":  "% Early Afternoon (13-17h)",
    "pct_late_afternoon":   "% Late Afternoon (17-21h)",
    "pct_evening":          "% Evening (21-1h)",
    "pct_night":            "% Night (1-7h)",
    "total_kwh":            "Total kWh",
    "avg_annual_kwh":       "Avg Annual kWh",
    "avg_monthly_kwh":      "Avg Monthly kWh",
    "avg_weekly_kwh":       "Avg Weekly kWh",
    "avg_daily_kwh":        "Avg Daily kWh",
    "avg_hourly_kwh":       "Avg Hourly kWh",
    "pct_weekend":          "% Weekend",
    "pct_workday":          "% Workday",
}


def _segment_mask(hour_series: pd.Series, hours: set) -> pd.Series:
    """Returns boolean mask for rows whose hour is in `hours`."""
    return hour_series.isin(hours)


def extract_features(df_raw: pd.DataFrame) -> pd.DataFrame:
    """
    Extract 14 features per consumer from the raw hourly DataFrame.

    Parameters
    ----------
    df_raw : pd.DataFrame
        Must have columns: [consumer_id, timestamp, hour, weekday, consumption_kw]

    Returns
    -------
    df_features : pd.DataFrame
        One row per consumer, columns = ALL_FEATURE_COLS,
        index = consumer_id.
    """
    results = []

    for cid, group in df_raw.groupby("consumer_id", sort=True):
        total = group["consumption_kw"].sum()
        n_hours = len(group)

        # ── 1-6: Time segment percentages ────────────────────────────────────
        seg_pcts = {}
        for seg_name, hours in SEGMENTS.items():
            mask = _segment_mask(group["hour"], hours)
            seg_sum = group.loc[mask, "consumption_kw"].sum()
            col = "pct_" + seg_name.lower().replace(" ", "_")
            seg_pcts[col] = (seg_sum / total * 100) if total > 0 else 0.0

        # ── 7: Total kWh ──────────────────────────────────────────────────────
        total_kwh = total

        # ── 8-12: Average consumption at different time scales ────────────────
        n_hours_actual = n_hours
        days = n_hours_actual / 24.0
        weeks = days / 7.0
        months = days / 30.4375
        years = days / 365.25

        avg_hourly = total / n_hours_actual
        avg_daily = total / days
        avg_weekly = total / weeks
        avg_monthly = total / months if months > 0 else 0.0
        avg_annual = total / years if years > 0 else 0.0

        # ── 13-14: Weekend vs Workday percentages ─────────────────────────────
        is_weekend = group["weekday"] >= 5
        weekend_sum = group.loc[is_weekend, "consumption_kw"].sum()
        workday_sum = group.loc[~is_weekend, "consumption_kw"].sum()
        pct_weekend = (weekend_sum / total * 100) if total > 0 else 0.0
        pct_workday = (workday_sum / total * 100) if total > 0 else 0.0

        row = {
            "consumer_id": cid,
            **seg_pcts,
            "total_kwh":      total_kwh,
            "avg_annual_kwh": avg_annual,
            "avg_monthly_kwh": avg_monthly,
            "avg_weekly_kwh": avg_weekly,
            "avg_daily_kwh":  avg_daily,
            "avg_hourly_kwh": avg_hourly,
            "pct_weekend":    pct_weekend,
            "pct_workday":    pct_workday,
        }
        results.append(row)

    df_features = pd.DataFrame(results).set_index("consumer_id")

    # Ensure column order
    df_features = df_features[ALL_FEATURE_COLS]

    return df_features


def scale_features(df_features: pd.DataFrame) -> tuple[np.ndarray, StandardScaler]:
    """
    Standardize features using StandardScaler (zero mean, unit variance).

    Returns
    -------
    X_scaled : np.ndarray  shape (n_consumers, n_features)
    scaler   : fitted StandardScaler
    """
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df_features.values)
    return X_scaled, scaler


def get_feature_summary(df_features: pd.DataFrame) -> pd.DataFrame:
    """Returns descriptive statistics for all features."""
    summary = df_features.describe().T
    summary.index = [FEATURE_LABELS.get(i, i) for i in summary.index]
    return summary.round(3)
