# Demand Forecasting for E-Commerce Inventory Planning

**Business problem:** Inconsistent demand forecasting leads to two expensive outcomes —
stockouts (lost sales) and overstock (tied-up capital, holding costs, markdowns). This
project builds a forecasting model that outperforms the "assume it's like last week"
approach most small e-commerce businesses default to.

## Approach
1. Built a seasonal-naive baseline (mirrors how most businesses forecast today without a model)
2. Engineered lag and rolling-window features to capture trend and seasonality
3. Trained a LightGBM gradient-boosted regressor
4. Compared forecast accuracy and translated the improvement into an estimated dollar impact

## Result

| Metric | Baseline (seasonal-naive) | ML Model |
|---|---|---|
| MAE (units/day) | 30.2 | 17.0 |
| MAPE | 14.8% | 7.8% |

**Forecast error reduced by 47%** vs. the naive baseline, translating to an estimated
**$16,000+/year** in avoided stockout/overstock costs for the simulated business scale used here.

![Actual vs Predicted](results/actual_vs_predicted.png)

## Data note
This case study uses synthetically generated sales data built to replicate realistic
e-commerce demand patterns (trend, weekly/yearly seasonality, promotions, noise) — see the
`generate_sales_data()` function in the notebook for the fully reproducible, seeded logic.
The same pipeline applies directly to a client's real sales-history export.

## Files
- `notebooks/demand_forecasting.ipynb` — full analysis, executed with outputs
- `data/daily_sales.csv` — generated dataset
- `results/` — saved chart images

## Stack
Python, pandas, LightGBM, scikit-learn, matplotlib/seaborn
