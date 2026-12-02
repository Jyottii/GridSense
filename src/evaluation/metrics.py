
"""Forecasting metrics and evaluation utilities for GridSense."""

import numpy as np
import pandas as pd


PREDICTION_COLUMNS = {
    "Random Forest": "random_forest_prediction_mw",
    "HistGradientBoosting":
        "hist_gradient_boosting_prediction_mw",
    "Locked Ensemble":
        "locked_ensemble_prediction_mw",
    "Persistence":
        "persistence_prediction_mw",
    "Daily Seasonal Naive":
        "daily_seasonal_prediction_mw",
    "Weekly Seasonal Naive":
        "weekly_seasonal_prediction_mw",
}


def calculate_metrics(actual, prediction):
    """
    Calculate GridSense forecasting metrics.

    Bias convention: actual minus prediction.
    """

    actual = np.asarray(actual, dtype=float)
    prediction = np.asarray(prediction, dtype=float)

    if actual.ndim != 1 or prediction.ndim != 1:
        raise ValueError("Actual and prediction must be one-dimensional.")

    if len(actual) != len(prediction):
        raise ValueError("Actual and prediction lengths differ.")

    if len(actual) == 0:
        raise ValueError("Cannot evaluate empty arrays.")

    if not np.isfinite(actual).all():
        raise ValueError("Actual values contain non-finite values.")

    if not np.isfinite(prediction).all():
        raise ValueError("Predictions contain non-finite values.")

    if np.any(actual == 0):
        raise ValueError(
            "MAPE cannot be calculated when actual values contain zero."
        )

    error = actual - prediction

    return {
        "observations": int(len(actual)),
        "MAE_MW": float(np.mean(np.abs(error))),
        "RMSE_MW": float(np.sqrt(np.mean(error ** 2))),
        "MAPE_percent": float(
            np.mean(np.abs(error / actual)) * 100
        ),
        "Bias_MW": float(np.mean(error))
    }


def evaluate_prediction_frame(
    prediction_frame,
    actual_column="actual_demand_mw"
):
    """
    Evaluate all recognized prediction columns in a final-test
    prediction DataFrame.
    """

    if actual_column not in prediction_frame.columns:
        raise ValueError(
            f"Missing actual column: {actual_column}"
        )

    actual = prediction_frame[actual_column].to_numpy(
        dtype=float
    )

    results = []

    for model_name, column in PREDICTION_COLUMNS.items():

        if column not in prediction_frame.columns:
            raise ValueError(
                f"Missing prediction column for {model_name}: {column}"
            )

        metrics = calculate_metrics(
            actual,
            prediction_frame[column].to_numpy(dtype=float)
        )

        results.append({
            "model": model_name,
            **metrics
        })

    return pd.DataFrame(results)
