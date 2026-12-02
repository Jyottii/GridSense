
"""Saved-model inference and locked ensemble forecasting."""

from pathlib import Path
import joblib
import numpy as np
import pandas as pd


HORIZONS = [1, 6, 24]

ENSEMBLE_WEIGHTS = {
    1: {"random_forest": 0.50, "hist_gradient_boosting": 0.50},
    6: {"random_forest": 0.75, "hist_gradient_boosting": 0.25},
    24: {"random_forest": 1.00, "hist_gradient_boosting": 0.00},
}


def load_forecasting_models(model_dir, horizon):
    """Load the saved RF and HGB models for one horizon."""

    if horizon not in HORIZONS:
        raise ValueError(f"Unsupported horizon: {horizon}")

    model_dir = Path(model_dir)

    paths = {
        "random_forest": (
            model_dir / f"random_forest_h{horizon}.joblib"
        ),
        "hist_gradient_boosting": (
            model_dir /
            f"hist_gradient_boosting_h{horizon}.joblib"
        )
    }

    missing = [
        str(path) for path in paths.values()
        if not path.exists()
    ]

    if missing:
        raise FileNotFoundError(
            f"Missing forecasting models: {missing}"
        )

    return {
        name: joblib.load(path)
        for name, path in paths.items()
    }


def predict_horizon(feature_data, models, horizon):
    """
    Generate component and selected ensemble predictions.

    feature_data must contain exactly the 26 trained model features.
    The target column must not be included.
    """

    if horizon not in HORIZONS:
        raise ValueError(f"Unsupported horizon: {horizon}")

    X = feature_data.copy()

    if "target_demand_mw" in X.columns:
        raise ValueError(
            "Target leakage: target_demand_mw must not be a feature."
        )

    weights = ENSEMBLE_WEIGHTS[horizon]

    predictions = {}

    for name in ["random_forest", "hist_gradient_boosting"]:

        if name not in models:
            raise ValueError(f"Missing model: {name}")

        model = models[name]

        expected_features = getattr(
            model, "feature_names_in_", None
        )

        if expected_features is not None:
            expected_features = list(expected_features)

            missing = [
                col for col in expected_features
                if col not in X.columns
            ]

            extra = [
                col for col in X.columns
                if col not in expected_features
            ]

            if missing or extra:
                raise ValueError(
                    f"Feature mismatch for {name}. "
                    f"Missing={missing}, extra={extra}"
                )

            X_model = X[expected_features]

        else:
            expected_count = getattr(
                model, "n_features_in_", None
            )

            if expected_count != X.shape[1]:
                raise ValueError(
                    f"Expected {expected_count} features, "
                    f"received {X.shape[1]}"
                )

            X_model = X

        values = np.asarray(
            model.predict(X_model),
            dtype=float
        )

        if not np.isfinite(values).all():
            raise ValueError(
                f"Non-finite predictions from {name}"
            )

        predictions[name] = values

    selected = (
        weights["random_forest"] *
        predictions["random_forest"]
        +
        weights["hist_gradient_boosting"] *
        predictions["hist_gradient_boosting"]
    )

    return pd.DataFrame(
        {
            "random_forest_prediction_mw":
                predictions["random_forest"],

            "hist_gradient_boosting_prediction_mw":
                predictions["hist_gradient_boosting"],

            "selected_prediction_mw": selected
        },
        index=feature_data.index
    )
