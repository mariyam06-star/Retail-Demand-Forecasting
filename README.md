# Retail Demand Forecasting — Rossmann Store Sales

Forecasting daily sales for 1,115 Rossmann drug stores using statistical time-series
models (SARIMA, Prophet) and a gradient-boosted ML model (LightGBM), compared with
proper time-series validation and translated into estimated business impact.

Includes a **live, in-browser prediction tool** — a real trained model exported to
JSON and run client-side, no backend required.

---

## Results at a Glance

| Model | MAPE | Notes |
|---|---|---|
| Naive (lag-7) | ~33% | Predicts same value as 7 days ago |
| Seasonal Naive (lag-365) | ~38% | Predicts same value as last year |
| 30-day Rolling Mean | ~30% | Simple smoothing baseline |
| SARIMA | ~17.7% | One model per store, seasonal order (1,1,1,7) |
| Prophet | ~15.6% | One model per store, with promo/holiday regressors |
| **LightGBM** | **~8.0%** | One model across all stores, pooled learning |

**Takeaway:** LightGBM wins by a wide margin — mainly because it pools data across
all 1,115 stores and uses richer features (promo, holiday, competition, store
segment) that single-series models like SARIMA/Prophet can't incorporate natively.

Full metrics, charts, and discussion are in the notebook and dashboard.

---

## Files

| File | Description |
|---|---|
| `rossmann_sales_forecasting.ipynb` | Full analysis notebook — EDA, feature engineering, all models, SHAP interpretation, error analysis, business impact |
| `rossmann_sales_dashboard.html` | Self-contained interactive dashboard (open directly in a browser, no install needed) |
| `train.csv` | Raw daily sales data (Kaggle Rossmann Store Sales competition) |
| `store.csv` | Store metadata (type, assortment, competition, promo participation) |

---

## Notebook Contents

1. **Data loading & cleaning** — merges store metadata, handles missing values,
   removes closed-store and zero-sales anomalies
2. **EDA** — trend/seasonality plots, STL decomposition, ADF/KPSS stationarity
   tests, ACF/PACF
3. **Store segmentation** — k-means clustering (k=4) on sales profile, used as a
   model feature
4. **Feature engineering** — lags (1/7/14/365 days), rolling stats, calendar and
   competition features, computed leak-safe per store
5. **Validation strategy** — chronological walk-forward split (last 6 weeks held
   out), not random k-fold
6. **Models** — naive baselines → SARIMA & Prophet (16-store representative
   sample) → LightGBM (trained once across all stores)
7. **Interpretation** — SHAP values and gain-based feature importance
8. **Error analysis** — MAPE broken down by day-of-week, promo status, and store
   cluster
9. **Business impact** — forecast error translated into estimated stockout/overstock
   cost, compared against the naive baseline

### Running the notebook

```bash
pip install pandas numpy matplotlib seaborn statsmodels pmdarima lightgbm prophet shap scikit-learn --break-system-packages
jupyter notebook rossmann_sales_forecasting.ipynb
```

Make sure `train.csv` and `store.csv` are in the same directory as the notebook.

---

## Dashboard

`rossmann_sales_dashboard.html` is a single file with all data and charts baked
in — just open it in a browser. No server, no build step, no internet connection
required after download.

Sections:
1. Weekly sales trend (all stores)
2. Seasonality (by weekday / month)
3. Model leaderboard, ranked by error
4. Sample-store forecast — actual vs. LightGBM / SARIMA / Prophet
5. Store cluster scatter plot
6. Feature importance
7. Error diagnostics (by weekday / promo / cluster)
8. Business impact ($ savings vs. naive baseline)
9. **Live "what-if" forecast** — pick a store, a date, and promo/holiday flags,
   and get a real prediction from a LightGBM model running entirely client-side

### How the live prediction works

A separate, smaller LightGBM model (120 trees, ~150 KB as JSON) was trained
specifically for this feature and exported via `booster.dump_model()`. The
dashboard includes a small JavaScript tree-walker that reproduces LightGBM's
inference logic exactly — verified against the native Python predictions
(max difference ~0.007 units, from float rounding only).

Because there's no backend, lag and rolling-average features are held at each
store's last known values from the dataset — so this is a **single-day scenario
check**, not a recursive multi-week forecast. The compact model also trades some
accuracy for file size (~10.4% MAPE vs. ~8% for the full model used everywhere
else in the dashboard).

---

## Methodology Notes

- **No random k-fold on time series.** All validation is chronological
  (train on the past, test on a fixed future window) to avoid leaking future
  information into training — a common mistake in forecasting projects.
- **Rolling/lag features are computed per store**, using `groupby().transform()`
  rather than a flat `.rolling()` call, to avoid windows bleeding across store
  boundaries or misaligning indices on assignment.
- **SARIMA and Prophet are fit per store** (on a 16-store representative sample,
  stratified by cluster) since fitting 1,115 individual models isn't necessary
  to demonstrate the method. LightGBM is trained once across all stores, which
  is also the main reason it outperforms — shared learning across stores.
- **Business impact figures use illustrative unit-cost assumptions**
  (stockout cost = 30% of lost sales value, overstock cost = 12% of excess
  inventory value). Swap in real figures for a production analysis.

---

## Possible Extensions

- Hyperparameter tuning (Optuna) for the LightGBM model
- Store-embedding neural network instead of one-hot/categorical store IDs
- Quantile forecasts (LightGBM quantile objective) for safety-stock planning
- Cluster-specific models to close the error gap seen in the diagnostics section
- Deploy the full model behind a real API for production what-if forecasting

---

## Data Source

[Rossmann Store Sales](https://www.kaggle.com/c/rossmann-store-sales) — Kaggle
competition dataset, 1,115 stores, daily sales from January 2013 to July 2015.
