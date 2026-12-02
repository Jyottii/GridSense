import numpy as np
import pandas as pd

from scipy.stats import ks_2samp, wasserstein_distance


def find_column(data, candidates, description):
    for col in candidates:
        if col in data.columns:
            return col
    raise ValueError(
        f"Could not identify {description}. "
        f"Available columns: {list(data.columns)}"
    )


def model_metrics(group, error_col):
    error = group[error_col].dropna()

    return {
        "observations": len(error),
        "MAE_MW": error.abs().mean(),
        "RMSE_MW": np.sqrt((error ** 2).mean()),
        "bias_MW": error.mean()
    }


def compare_groups(data, group_col):
    records = []

    for group_value, group in data.groupby(group_col, sort=True):
        rf = model_metrics(group, "rf_error")
        hgb = model_metrics(group, "hgb_error")

        records.append({
            "group": str(group_value),
            "observations": rf["observations"],
            "RF_MAE_MW": rf["MAE_MW"],
            "HGB_MAE_MW": hgb["MAE_MW"],
            "RF_RMSE_MW": rf["RMSE_MW"],
            "HGB_RMSE_MW": hgb["RMSE_MW"],
            "RF_bias_MW": rf["bias_MW"],
            "HGB_bias_MW": hgb["bias_MW"],
            "MAE_improvement_HGB_percent": (
                (rf["MAE_MW"] - hgb["MAE_MW"])
                / rf["MAE_MW"] * 100
                if rf["MAE_MW"] != 0 else np.nan
            ),
            "MAE_winner": (
                "Random Forest" if rf["MAE_MW"] < hgb["MAE_MW"]
                else "HistGradientBoosting"
                if hgb["MAE_MW"] < rf["MAE_MW"]
                else "Tie"
            )
        })

    return pd.DataFrame(records)


def compare(data, group_col):
    rows = []

    for group, part in data.groupby(group_col):
        row = {
            "group": str(group),
            "observations": len(part)
        }

        for model in ["RF", "HGB", "Ensemble"]:
            mae = part[f"{model}_absolute_error"].mean()
            rmse = np.sqrt(part[f"{model}_squared_error"].mean())

            row[f"{model}_MAE_MW"] = mae
            row[f"{model}_RMSE_MW"] = rmse

        row["Ensemble_MAE_improvement_vs_RF_pct"] = (
            (row["RF_MAE_MW"] - row["Ensemble_MAE_MW"])
            / row["RF_MAE_MW"] * 100
            if row["RF_MAE_MW"] != 0 else np.nan
        )

        row["Ensemble_MAE_improvement_vs_HGB_pct"] = (
            (row["HGB_MAE_MW"] - row["Ensemble_MAE_MW"])
            / row["HGB_MAE_MW"] * 100
            if row["HGB_MAE_MW"] != 0 else np.nan
        )

        row["MAE_winner"] = min(
            ["RF", "HGB", "Ensemble"],
            key=lambda m: row[f"{m}_MAE_MW"]
        )

        rows.append(row)

    return pd.DataFrame(rows)


def distribution_summary(series):
    series = series.dropna()

    return pd.Series({
        "observations": len(series),
        "mean_mw": series.mean(),
        "median_mw": series.median(),
        "std_mw": series.std(),
        "min_mw": series.min(),
        "p05_mw": series.quantile(0.05),
        "p25_mw": series.quantile(0.25),
        "p75_mw": series.quantile(0.75),
        "p95_mw": series.quantile(0.95),
        "max_mw": series.max()
    })


def compare_distributions(reference, comparison):
    reference = np.asarray(reference, dtype=float)
    comparison = np.asarray(comparison, dtype=float)

    reference = reference[np.isfinite(reference)]
    comparison = comparison[np.isfinite(comparison)]

    if len(reference) < 2 or len(comparison) < 2:
        raise ValueError(
            "Each distribution requires at least two finite observations."
        )

    mean_ref = np.mean(reference)
    mean_comp = np.mean(comparison)

    pooled_std = np.sqrt(
        (
            np.var(reference, ddof=1)
            + np.var(comparison, ddof=1)
        ) / 2
    )

    standardized_difference = (
        (mean_comp - mean_ref) / pooled_std
        if pooled_std > 0 else np.nan
    )

    ks = ks_2samp(
        reference,
        comparison,
        alternative="two-sided",
        method="auto"
    )

    return {
        "reference_days": int(len(reference)),
        "comparison_days": int(len(comparison)),
        "reference_mean_mw": float(mean_ref),
        "comparison_mean_mw": float(mean_comp),
        "mean_difference_mw": float(mean_comp - mean_ref),
        "percentage_change": (
            float((mean_comp - mean_ref) / mean_ref * 100)
            if mean_ref != 0 else np.nan
        ),
        "reference_median_mw": float(np.median(reference)),
        "comparison_median_mw": float(np.median(comparison)),
        "standardized_mean_difference": float(standardized_difference),
        "wasserstein_distance_mw": float(
            wasserstein_distance(reference, comparison)
        ),
        "ks_statistic": float(ks.statistic),
        "ks_p_value_descriptive_only": float(ks.pvalue)
    }


def calculate_drift_metrics(
    window_values,
    reference_values,
    reference_mean=None,
    reference_std=None
):
    window_values = np.asarray(window_values, dtype=float)
    reference_values = np.asarray(reference_values, dtype=float)

    window_values = window_values[np.isfinite(window_values)]
    reference_values = reference_values[np.isfinite(reference_values)]

    if len(window_values) == 0 or len(reference_values) == 0:
        raise ValueError("Reference and monitoring windows cannot be empty.")

    if reference_mean is None:
        reference_mean = float(np.mean(reference_values))

    if reference_std is None:
        reference_std = float(np.std(reference_values, ddof=1))

    if reference_std == 0:
        raise ValueError("Reference standard deviation is zero.")

    window_mean = float(np.mean(window_values))
    change = window_mean - reference_mean

    return {
        "window_mean_mw": window_mean,
        "mean_change_mw": change,
        "standardized_mean_difference": change / reference_std,
        "absolute_standardized_difference": abs(
            change / reference_std
        ),
        "wasserstein_distance_mw": float(
            wasserstein_distance(reference_values, window_values)
        )
    }


def add_seasonal_residuals(data, seasonal_lookup):
    result = data.copy()

    keys = pd.MultiIndex.from_arrays(
        [result["month"], result["weekday"]],
        names=["month", "weekday"]
    )

    expected_mean = seasonal_lookup["mean"].reindex(keys).to_numpy()
    expected_std = seasonal_lookup["std"].reindex(keys).to_numpy()

    result["expected_demand_mw"] = expected_mean
    result["seasonal_residual_mw"] = (
        result["demand_mw"] - expected_mean
    )

    result["seasonal_standardized_residual"] = (
        result["seasonal_residual_mw"] / expected_std
    )

    return result
