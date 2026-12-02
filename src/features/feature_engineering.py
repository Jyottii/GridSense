
"""Leakage-safe feature engineering for GridSense."""

import numpy as np
import pandas as pd


LAG_PERIODS = [1, 2, 3, 6, 12, 24, 48, 168]
ROLLING_WINDOWS = [6, 12, 24, 168]
HORIZONS = [1, 6, 24]


def build_supervised_dataset(canonical_df, horizon):
    """
    Construct a horizon-specific supervised forecasting dataset.

    Follows the feature engineering procedure in the
    original GridSense development notebook.
    """

    if horizon not in HORIZONS:
        raise ValueError(
            f"Unsupported horizon: {horizon}. "
            f"Expected one of {HORIZONS}."
        )

    required = {"timestamp", "demand_mw"}

    if not required.issubset(canonical_df.columns):
        raise ValueError(
            f"Missing required columns: "
            f"{required - set(canonical_df.columns)}"
        )

    df = canonical_df.copy()

    df["timestamp"] = pd.to_datetime(
        df["timestamp"], utc=True
    )

    df = (
        df.sort_values("timestamp")
        .set_index("timestamp")
    )

    y = df["demand_mw"]

    # Historical demand lag features
    features = pd.DataFrame(index=df.index)

    for lag in LAG_PERIODS:
        features[f"demand_lag_{lag}h"] = y.shift(lag)

    # Shift historical demand before rolling calculations
    historical_demand = y.shift(1)

    for window in ROLLING_WINDOWS:
        features[f"demand_rolling_mean_{window}h"] = (
            historical_demand.rolling(window).mean()
        )

        features[f"demand_rolling_std_{window}h"] = (
            historical_demand.rolling(window).std()
        )

    # Horizon-specific target
    dataset = features.copy()

    target = y.shift(-horizon)

    target_time = (
        dataset.index + pd.Timedelta(hours=horizon)
    )

    local_time = target_time.tz_convert("Europe/Berlin")

    hour = local_time.hour
    weekday = local_time.dayofweek
    month = local_time.month

    # Calendar features
    dataset["target_hour"] = hour
    dataset["target_weekday"] = weekday
    dataset["target_month"] = month
    dataset["target_is_weekend"] = (
        weekday >= 5
    ).astype(int)

    # Cyclical encodings
    dataset["target_hour_sin"] = (
        np.sin(2 * np.pi * hour / 24)
    )
    dataset["target_hour_cos"] = (
        np.cos(2 * np.pi * hour / 24)
    )

    dataset["target_weekday_sin"] = (
        np.sin(2 * np.pi * weekday / 7)
    )
    dataset["target_weekday_cos"] = (
        np.cos(2 * np.pi * weekday / 7)
    )

    dataset["target_month_sin"] = (
        np.sin(2 * np.pi * (month - 1) / 12)
    )
    dataset["target_month_cos"] = (
        np.cos(2 * np.pi * (month - 1) / 12)
    )

    dataset["target_demand_mw"] = target

    # Match original notebook's missing-value handling
    dataset = dataset.dropna()

    return dataset


def save_supervised_dataset(dataset, output_path):
    """Save a supervised dataset without changing its contents."""

    from pathlib import Path

    output_path = Path(output_path)
    output_path.parent.mkdir(
        parents=True, exist_ok=True
    )

    dataset.to_csv(
        output_path,
        index_label="forecast_origin"
    )

    return output_path
