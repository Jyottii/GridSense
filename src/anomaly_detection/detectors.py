
"""Robust residual anomaly detection for GridSense."""

import numpy as np
import pandas as pd


GLOBAL_THRESHOLD = 3.5
EMPIRICAL_QUANTILE = 0.995
ROLLING_WINDOW = 168
ROLLING_MIN_PERIODS = 120
ROLLING_THRESHOLD = 3.5


def detect_residual_anomalies(residual_data):
    """
    Apply the original GridSense validation residual detectors.

    Returns a copy of the input with robust scores, detector
    flags, agreement counts, consensus candidates and
    provisional severity labels.
    """

    df = residual_data.copy()

    required = [
        "target_timestamp",
        "residual_mw",
        "absolute_residual_mw"
    ]

    missing = [
        column for column in required
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required residual columns: {missing}"
        )

    df["target_timestamp"] = pd.to_datetime(
        df["target_timestamp"],
        utc=True
    )

    df = (
        df.sort_values("target_timestamp")
        .reset_index(drop=True)
    )

    if df[required].isna().any().any():
        raise ValueError(
            "Missing residual data detected."
        )

    residual = df["residual_mw"]

    # --------------------------------------------------------
    # 1. Global robust MAD detector
    # --------------------------------------------------------

    median_residual = residual.median()

    mad = np.median(
        np.abs(residual.to_numpy() - median_residual)
    )

    if mad <= 0:
        raise ValueError(
            "MAD is zero; global robust scoring is not reliable."
        )

    df["global_robust_z"] = (
        0.6745 *
        (residual - median_residual) / mad
    )

    df["global_mad_anomaly"] = (
        df["global_robust_z"].abs() > GLOBAL_THRESHOLD
    )

    # --------------------------------------------------------
    # 2. Empirical extreme-error detector
    # --------------------------------------------------------

    empirical_threshold = float(
        df["absolute_residual_mw"].quantile(
            EMPIRICAL_QUANTILE
        )
    )

    df["empirical_tail_anomaly"] = (
        df["absolute_residual_mw"] > empirical_threshold
    )

    # --------------------------------------------------------
    # 3. Rolling robust MAD detector
    # --------------------------------------------------------

    past_residual = residual.shift(1)

    rolling_median = past_residual.rolling(
        window=ROLLING_WINDOW,
        min_periods=ROLLING_MIN_PERIODS
    ).median()

    def rolling_mad_function(values):
        center = np.median(values)
        return np.median(np.abs(values - center))

    rolling_mad = past_residual.rolling(
        window=ROLLING_WINDOW,
        min_periods=ROLLING_MIN_PERIODS
    ).apply(
        rolling_mad_function,
        raw=True
    )

    df["rolling_median_168h"] = rolling_median
    df["rolling_mad_168h"] = rolling_mad

    df["rolling_robust_z"] = (
        0.6745 *
        (residual - rolling_median) /
        rolling_mad.replace(0, np.nan)
    )

    df["rolling_mad_anomaly"] = (
        df["rolling_robust_z"].abs()
        > ROLLING_THRESHOLD
    )

    # --------------------------------------------------------
    # 4. Detector agreement
    # --------------------------------------------------------

    detector_columns = [
        "global_mad_anomaly",
        "empirical_tail_anomaly",
        "rolling_mad_anomaly"
    ]

    df["detector_agreement_count"] = (
        df[detector_columns].sum(axis=1)
    )

    # --------------------------------------------------------
    # 5. Consensus and provisional severity
    # --------------------------------------------------------

    df["consensus_anomaly"] = (
        df["detector_agreement_count"] >= 2
    )

    abs_z = df["global_robust_z"].abs()

    df["provisional_severity"] = np.select(
        [
            df["consensus_anomaly"] & (abs_z >= 7),
            df["consensus_anomaly"] & (abs_z >= 5),
            df["consensus_anomaly"]
        ],
        [
            "Critical",
            "High",
            "Moderate"
        ],
        default="Normal"
    )

    diagnostics = {
        "median_residual_mw": float(median_residual),
        "mad_mw": float(mad),
        "global_threshold": GLOBAL_THRESHOLD,
        "empirical_quantile": EMPIRICAL_QUANTILE,
        "empirical_threshold_mw": empirical_threshold,
        "rolling_window_hours": ROLLING_WINDOW,
        "rolling_min_periods": ROLLING_MIN_PERIODS,
        "rolling_threshold": ROLLING_THRESHOLD,
        "global_mad_count": int(
            df["global_mad_anomaly"].sum()
        ),
        "empirical_tail_count": int(
            df["empirical_tail_anomaly"].sum()
        ),
        "rolling_mad_count": int(
            df["rolling_mad_anomaly"].sum()
        ),
        "consensus_anomaly_count": int(
            df["consensus_anomaly"].sum()
        )
    }

    return df, diagnostics
