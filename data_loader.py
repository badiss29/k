"""
data_loader.py
--------------
Loads real electricity consumption data from the Irish Smart Meter Trial dataset.

Dataset format (CSV, no header, 5 columns):
  col 0: consumer_id  (integer)
  col 1: date         (YYYY-MM-DD, range 2009-07-14 to 2010-12-31)
  col 2: hour         (0–23)
  col 3: consumption  (kW, hourly reading)
  col 4: category     (2 = Residential, ' ' = SME)

Folders:
  data/Residential/Residential/*.csv  — 2260 consumers
  data/SME/SME/*.csv                  — 485  consumers
"""

import os
import glob
import numpy as np
import pandas as pd
from typing import Optional


# ─── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR        = os.path.dirname(__file__)
RES_GLOB        = os.path.join(BASE_DIR, "data", "Residential", "Residential", "*.csv")
SME_GLOB        = os.path.join(BASE_DIR, "data", "SME", "SME", "*.csv")

CATEGORY_LABELS = {
    "Residential": "Residential",
    "SME":         "SME",
}


def list_available_consumers() -> dict[str, list[str]]:
    """Return dict of category -> list of file paths."""
    return {
        "Residential": sorted(glob.glob(RES_GLOB)),
        "SME":         sorted(glob.glob(SME_GLOB)),
    }


def _read_single_csv(path: str, category: str) -> pd.DataFrame:
    """
    Read one consumer CSV.

    Returns DataFrame with columns:
      [consumer_id, category, date, hour, weekday, consumption_kw]
    """
    df = pd.read_csv(path, header=None, names=["consumer_id", "date", "hour", "consumption_kw", "_cat"])
    df = df[["consumer_id", "date", "hour", "consumption_kw"]].copy()

    # Parse date and compute weekday
    df["date"] = pd.to_datetime(df["date"], format="%Y-%m-%d", errors="coerce")
    df = df.dropna(subset=["date", "consumption_kw"])

    # Drop negative or absurd consumption
    df = df[df["consumption_kw"] >= 0]
    df["consumption_kw"] = pd.to_numeric(df["consumption_kw"], errors="coerce")
    df = df.dropna(subset=["consumption_kw"])

    # Build timestamp
    df["timestamp"] = df["date"] + pd.to_timedelta(df["hour"], unit="h")
    df["weekday"]   = df["date"].dt.dayofweek  # 0=Mon, 6=Sun
    df["category"]  = category

    df = df[["consumer_id", "category", "timestamp", "date", "hour", "weekday", "consumption_kw"]]
    df = df.sort_values("timestamp").reset_index(drop=True)
    return df


def load_data(
    categories: list[str] = None,
    max_consumers: Optional[int] = None,
    sample_seed: int = 42,
    date_start: Optional[str] = None,
    date_end:   Optional[str] = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load electricity consumption data from CSV files.

    Parameters
    ----------
    categories     : list of category names to load (default: ['Residential', 'SME'])
    max_consumers  : if set, randomly sample this many consumers per category
    sample_seed    : seed for consumer sampling
    date_start     : filter start date 'YYYY-MM-DD' (inclusive)
    date_end       : filter end date   'YYYY-MM-DD' (inclusive)

    Returns
    -------
    df_raw  : long-format DataFrame  [consumer_id, category, timestamp, date, hour, weekday, consumption_kw]
    df_meta : one row per consumer   [consumer_id, category]
    """
    if categories is None:
        categories = ["Residential", "SME"]

    available = list_available_consumers()
    rng = np.random.default_rng(sample_seed)

    all_dfs   = []
    meta_rows = []

    for cat in categories:
        files = available.get(cat, [])
        if not files:
            continue

        if max_consumers and max_consumers < len(files):
            chosen = rng.choice(files, size=max_consumers, replace=False).tolist()
        else:
            chosen = files

        for fpath in chosen:
            try:
                df_c = _read_single_csv(fpath, cat)
                if df_c.empty:
                    continue

                # Date filtering
                if date_start:
                    df_c = df_c[df_c["date"] >= pd.Timestamp(date_start)]
                if date_end:
                    df_c = df_c[df_c["date"] <= pd.Timestamp(date_end)]

                if df_c.empty:
                    continue

                cid = int(df_c["consumer_id"].iloc[0])
                all_dfs.append(df_c)
                meta_rows.append({"consumer_id": cid, "category": cat})
            except Exception:
                continue

    if not all_dfs:
        raise ValueError("No data loaded. Check data paths.")

    df_raw  = pd.concat(all_dfs, ignore_index=True)
    df_meta = pd.DataFrame(meta_rows)

    return df_raw, df_meta


def get_dataset_stats(df_raw: pd.DataFrame, df_meta: pd.DataFrame) -> dict:
    """Return summary statistics about the loaded dataset."""
    n_consumers = df_meta["consumer_id"].nunique()
    cat_counts  = df_meta["category"].value_counts().to_dict()
    date_min    = df_raw["date"].min()
    date_max    = df_raw["date"].max()
    n_days      = (date_max - date_min).days + 1
    total_rows  = len(df_raw)
    total_kwh   = df_raw["consumption_kw"].sum()

    return {
        "n_consumers": n_consumers,
        "category_counts": cat_counts,
        "date_start": str(date_min.date()),
        "date_end":   str(date_max.date()),
        "n_days":     n_days,
        "total_rows": total_rows,
        "total_kwh":  round(total_kwh, 2),
    }


def get_category_distribution(df_meta: pd.DataFrame) -> pd.DataFrame:
    """Returns count and percentage of each category."""
    dist = df_meta["category"].value_counts().reset_index()
    dist.columns = ["Category", "Count"]
    dist["Percentage (%)"] = (dist["Count"] / dist["Count"].sum() * 100).round(1)
    return dist
