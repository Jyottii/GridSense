# GridSense
### Multi-Horizon Electricity Demand Forecasting and Anomaly Analysis

GridSense is a machine-learning project for forecasting hourly electricity demand in Germany and analysing forecast errors, anomalous observations, and changes in demand behaviour.

## 1. Project Objectives
- Forecast electricity demand at 1-hour, 6-hour, and 24-hour horizons.
- Compare Random Forest and HistGradientBoosting models.
- Evaluate weighted ensembles against individual models and forecasting baselines.
- Analyse residuals and identify candidate anomalous observations.
- Monitor demand distribution and forecast behaviour for potential drift.

## 2. Dataset
- Source: Open Power System Data (OPSD).
- Geographic scope: Germany.
- Historical period: 2015–2020.
- Raw observations: 50,401.
- Raw dataset size: approximately 124.30 MB.

## 3. Forecasting Models
- Random Forest
- HistGradientBoosting
- Locked weighted ensembles

### Ensemble weights
| Horizon | Random Forest | HistGradientBoosting |
|---|---:|---:|
| 1 hour | 0.50 | 0.50 |
| 6 hours | 0.75 | 0.25 |
| 24 hours | 1.00 | 0.00 |

## 4. Final Test Performance
Evaluation period: 1 January 2020 – 30 September 2020.

| Horizon | MAE (MW) | RMSE (MW) | MAPE | Bias (MW) |
|---|---:|---:|---:|---:|
| 1 hour | 786.620 | 1,065.966 | 1.5316% | -192.287 |
| 6 hours | 1,417.198 | 1,981.237 | 2.7617% | -549.366 |
| 24 hours | 1,565.852 | 2,445.919 | 3.1264% | -730.504 |

Saved forecasting metrics were independently reproduced by the evaluation module.

## 5. Baseline Evaluation
- Persistence baseline
- Daily seasonal naive baseline
- Weekly seasonal naive baseline

## 6. Anomaly Detection
The analysis combines global MAD, empirical-tail detection, rolling MAD, and consensus detection.

The saved analysis identified 65 consensus candidate observations grouped into 46 events. These are statistical candidates, not independently confirmed electricity-grid incidents.

## 7. Concept-Drift Monitoring
The project monitors changes in demand and forecast-error behaviour through rolling windows and seasonality-adjusted comparisons. These observations do not establish causation.

## 8. Project Structure
```text
GridSense/
├── data/
│   ├── raw/
│   └── processed/
├── models/
├── results/
│   ├── figures/
│   └── metrics/
├── documentation/
├── notebooks/
│   └── GridSense_Development.ipynb
├── src/
│   ├── analysis/
│   ├── anomaly_detection/
│   ├── data/
│   ├── evaluation/
│   ├── features/
│   └── forecasting/
├── requirements.txt
├── .gitignore
└── README.md
```

## 9. Source Modules
| Module | Responsibility |
|---|---|
| `src/data/` | Canonical dataset processing |
| `src/features/` | Feature engineering |
| `src/forecasting/` | Model inference |
| `src/evaluation/` | Forecast evaluation |
| `src/anomaly_detection/` | Anomaly detection |
| `src/analysis/` | Diagnostic and distribution analysis |

All original notebook function definitions have corresponding source definitions.

## 10. Environment
- Development environment: Python 3.13.18.
- Dependencies: `requirements.txt`.

Install dependencies using:
```bash
pip install -r requirements.txt
```

Large datasets, models, and generated results are excluded from Git by `.gitignore` and must be retained separately for full reproduction.

## 11. Verification
- Canonical dataset reconstruction matched the saved dataset.
- Feature engineering reproduced all three supervised datasets.
- All six saved models loaded and produced finite predictions.
- Saved forecasting metrics were reproduced.
- Anomaly detector outputs matched the saved artifact.
- All eight recovered analysis functions passed synthetic functional tests.
- All original notebook functions were accounted for in source modules.
- End-to-end forecasting smoke tests passed for all three horizons.

## 12. Limitations
- Historical data ends in 2020; this is not a live forecasting service.
- Statistical anomalies do not confirm physical grid incidents.
- Drift indicators do not prove causal relationships.
- Historical accuracy does not guarantee future operational performance.

**GridSense — Historical Electricity Demand Forecasting, Model Evaluation, and Anomaly Analysis.**
