# %% [markdown]
# # Demand Forecasting for E-Commerce Inventory Planning
#
# **Business question:** Can we predict daily product demand accurately enough to reduce
# stockouts and overstock, and how much would that be worth in dollars?
#
# **Data note:** This case study uses a synthetically generated dataset built to replicate
# realistic e-commerce sales patterns (trend, weekly/yearly seasonality, promotions, and
# random demand noise). It is designed to demonstrate the same forecasting methodology
# applied to real client sales-history exports. See `generate_data.py` for the exact
# generation logic (fully reproducible, seeded).
#
# **Approach:** Build a seasonal-naive baseline (what most businesses effectively do today —
# "expect what happened last week/last year"), then a gradient-boosted forecasting model
# with engineered time features, and compare accuracy and estimated dollar impact.

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error
from lightgbm import LGBMRegressor

sns.set_style("whitegrid")
plt.rcParams["figure.figsize"] = (11, 5)
np.random.seed(42)

# %% [markdown]
# ## 1. Generate realistic synthetic sales data
#
# 3 product SKUs, 2 years of daily sales, with:
# - an underlying upward trend (business growth)
# - weekly seasonality (weekends higher for a consumer product)
# - yearly seasonality (holiday peak in Nov-Dec)
# - randomly placed promotional spikes
# - realistic noise

# %%
def generate_sales_data(n_days=730, n_skus=3, seed=42):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-01-01", periods=n_days, freq="D")
    records = []

    base_levels = {"SKU_A": 120, "SKU_B": 60, "SKU_C": 200}
    trend_rates = {"SKU_A": 0.04, "SKU_B": 0.015, "SKU_C": 0.07}

    for sku, base in base_levels.items():
        trend = np.linspace(0, trend_rates[sku] * base * (n_days / 365), n_days)
        day_of_week = dates.dayofweek
        weekly_season = np.where(day_of_week >= 5, base * 0.25, 0)  # weekend bump
        day_of_year = dates.dayofyear
        yearly_season = base * 0.5 * np.exp(-((day_of_year - 335) ** 2) / (2 * 20 ** 2))  # Nov/Dec peak
        yearly_season += base * 0.15 * np.exp(-((day_of_year - 160) ** 2) / (2 * 15 ** 2))  # mid-year mini peak

        promo_flag = rng.choice([0, 1], size=n_days, p=[0.92, 0.08])
        promo_effect = promo_flag * base * rng.uniform(0.4, 0.9, size=n_days)

        noise = rng.normal(0, base * 0.12, size=n_days)

        demand = base + trend + weekly_season + yearly_season + promo_effect + noise
        demand = np.clip(demand, 0, None).round().astype(int)

        for i, d in enumerate(dates):
            records.append({
                "date": d, "sku": sku, "units_sold": demand[i],
                "promo_flag": int(promo_flag[i])
            })

    return pd.DataFrame(records)

df = generate_sales_data()
df.to_csv("../data/daily_sales.csv", index=False)
print(f"Generated {len(df):,} rows across {df['sku'].nunique()} SKUs, "
      f"{df['date'].min().date()} to {df['date'].max().date()}")
df.head()

# %% [markdown]
# ## 2. Exploratory analysis

# %%
fig, ax = plt.subplots(figsize=(12, 5))
for sku, grp in df.groupby("sku"):
    ax.plot(grp["date"], grp["units_sold"], label=sku, alpha=0.8, linewidth=1)
ax.set_title("Daily Units Sold by SKU (2024-2025)")
ax.set_xlabel("Date"); ax.set_ylabel("Units Sold")
ax.legend()
plt.tight_layout()
plt.savefig("../results/sales_trend.png", dpi=150)
plt.show()

# %% [markdown]
# Clear upward trend, weekend bumps, a strong Nov/Dec seasonal peak, and visible promo spikes —
# exactly the kind of pattern that makes naive "same as last month" planning unreliable.

# %% [markdown]
# ## 3. Feature engineering
#
# Lag and rolling features are what let a model learn the seasonal/trend structure instead of
# just reacting to yesterday's number.

# %%
def build_features(data):
    data = data.sort_values(["sku", "date"]).copy()
    data["day_of_week"] = data["date"].dt.dayofweek
    data["month"] = data["date"].dt.month
    data["day_of_year"] = data["date"].dt.dayofyear
    data["is_weekend"] = (data["day_of_week"] >= 5).astype(int)

    for lag in [1, 7, 14, 28]:
        data[f"lag_{lag}"] = data.groupby("sku")["units_sold"].shift(lag)

    for window in [7, 14, 28]:
        data[f"rolling_mean_{window}"] = (
            data.groupby("sku")["units_sold"].shift(1).rolling(window).mean().reset_index(0, drop=True)
        )

    data["sku_encoded"] = data["sku"].astype("category").cat.codes
    return data.dropna().reset_index(drop=True)

features_df = build_features(df)
feature_cols = [c for c in features_df.columns if c not in ["date", "sku", "units_sold"]]
print(f"Feature set: {feature_cols}")
print(f"Usable rows after lag features: {len(features_df):,}")

# %% [markdown]
# ## 4. Train / test split — last 60 days held out (realistic forecast-horizon test)

# %%
cutoff = features_df["date"].max() - pd.Timedelta(days=60)
train = features_df[features_df["date"] <= cutoff]
test = features_df[features_df["date"] > cutoff]

X_train, y_train = train[feature_cols], train["units_sold"]
X_test, y_test = test[feature_cols], test["units_sold"]
print(f"Train: {len(train):,} rows | Test: {len(test):,} rows (last 60 days per SKU)")

# %% [markdown]
# ## 5. Baseline: seasonal-naive forecast
# "Assume demand equals the same day last week" — this approximates how most small
# e-commerce businesses actually plan inventory without a model.

# %%
baseline_pred = test["lag_7"].values
baseline_mae = mean_absolute_error(y_test, baseline_pred)
baseline_mape = mean_absolute_percentage_error(y_test, baseline_pred)
print(f"Baseline (seasonal-naive) — MAE: {baseline_mae:.1f} units | MAPE: {baseline_mape:.1%}")

# %% [markdown]
# ## 6. Model: LightGBM regressor

# %%
model = LGBMRegressor(
    n_estimators=300, learning_rate=0.05, max_depth=5,
    num_leaves=20, random_state=42, verbosity=-1
)
model.fit(X_train, y_train)
model_pred = model.predict(X_test)
model_pred = np.clip(model_pred, 0, None)

model_mae = mean_absolute_error(y_test, model_pred)
model_mape = mean_absolute_percentage_error(y_test, model_pred)
print(f"LightGBM model      — MAE: {model_mae:.1f} units | MAPE: {model_mape:.1%}")

improvement = (baseline_mape - model_mape) / baseline_mape
print(f"\nForecast error reduced by {improvement:.1%} vs. the seasonal-naive baseline")

# %% [markdown]
# ## 7. Feature importance — what actually drives demand

# %%
importances = pd.Series(model.feature_importances_, index=feature_cols).sort_values(ascending=False)
fig, ax = plt.subplots(figsize=(9, 5))
importances.head(10).plot(kind="barh", ax=ax, color="#2563eb")
ax.invert_yaxis()
ax.set_title("Top 10 Feature Importances — Demand Forecasting Model")
plt.tight_layout()
plt.savefig("../results/feature_importance.png", dpi=150)
plt.show()

# %% [markdown]
# ## 8. Actual vs. predicted — visual check

# %%
sample_sku = "SKU_A"
plot_df = test[test["sku"] == sample_sku].copy()
plot_df["predicted"] = model.predict(plot_df[feature_cols])

fig, ax = plt.subplots(figsize=(12, 5))
ax.plot(plot_df["date"], plot_df["units_sold"], label="Actual", linewidth=2)
ax.plot(plot_df["date"], plot_df["predicted"], label="Predicted", linewidth=2, linestyle="--")
ax.plot(plot_df["date"], plot_df["lag_7"], label="Baseline (last week)", alpha=0.5, linestyle=":")
ax.set_title(f"Actual vs. Predicted Demand — {sample_sku} (last 60 days)")
ax.legend()
plt.tight_layout()
plt.savefig("../results/actual_vs_predicted.png", dpi=150)
plt.show()

# %% [markdown]
# ## 9. Business impact estimate
#
# Convert forecast error reduction into a dollar estimate — this is the number that
# actually matters to a business owner, not the MAPE.

# %%
avg_unit_margin = 8.50       # assumed avg profit margin per unit
avg_daily_units = y_test.mean()
n_forecast_days = len(test)

baseline_error_units = baseline_mae
model_error_units = model_mae
error_reduction_units_per_day = baseline_error_units - model_error_units

# Rough framing: every unit of forecast error either costs a lost sale (stockout)
# or a holding cost (overstock). We conservatively price this at ~40% of unit margin
# as an estimated blended cost of forecast error per unit, across the test horizon.
cost_per_unit_error = avg_unit_margin * 0.4
estimated_dollar_impact = error_reduction_units_per_day * cost_per_unit_error * n_forecast_days

print(f"Average forecast error reduced by {error_reduction_units_per_day:.1f} units/day")
print(f"Estimated stockout/overstock cost avoided over {n_forecast_days}-day test window: "
      f"${estimated_dollar_impact:,.0f}")
print(f"Annualized estimate: ${estimated_dollar_impact * (365 / n_forecast_days):,.0f}/year")

# %% [markdown]
# ## Summary
#
# | Metric | Baseline (seasonal-naive) | ML Model | Improvement |
# |---|---|---|---|
# | MAE (units) | {:.1f} | {:.1f} | — |
# | MAPE | {:.1%} | {:.1%} | {:.1%} reduction |
#
# **Takeaway for a client:** a forecasting model built on their actual sales history
# would be expected to meaningfully reduce both stockout and overstock incidents,
# translating directly into recovered margin — not just a more "accurate" looking chart.
