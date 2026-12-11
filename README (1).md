# Walmart Sales Forecasting

A capstone data-science project that analyses weekly sales data for 45 Walmart stores, explains what drives sales (unemployment, holidays, temperature, CPI, fuel price), and builds machine-learning models to predict weekly sales.

![Python](https://img.shields.io/badge/Python-3.x-blue) ![Notebook](https://img.shields.io/badge/Jupyter-Notebook-orange) ![Models](https://img.shields.io/badge/Models-DT%20%7C%20RF%20%7C%20XGBoost-green)

---

## Table of Contents

1. [Problem Statement](#1-problem-statement)
2. [Dataset](#2-dataset)
3. [Tech Stack](#3-tech-stack)
4. [Project Workflow](#4-project-workflow)
5. [Key Insights](#5-key-insights)
6. [Predictive Modeling](#6-predictive-modeling)
7. [Results](#7-results)
8. [Limitations and Known Issues](#8-limitations-and-known-issues)
9. [Future Work](#9-future-work)
10. [How to Run](#10-how-to-run)
11. [Repository Structure](#11-repository-structure)

---

## 1. Problem Statement

A retail company with multiple outlets across the country struggles to manage inventory, that is, to match supply with demand. The goal is to use exploratory analysis and predictive modeling on weekly sales data to answer:

| # | Business question |
|---|-------------------|
| a | Are weekly sales affected by the unemployment rate? If yes, which stores suffer most? |
| b | Do weekly sales show a seasonal trend? When, and why? |
| c | Does temperature affect weekly sales? |
| d | How does the Consumer Price Index (CPI) affect sales across stores? |
| e | Which stores perform best historically? |
| f | Which stores perform worst, and how significant is the gap between best and worst? |
| g | Forecast weekly sales for each store for the next 12 weeks. |

## 2. Dataset

**File:** `Walmart.csv` - 6,435 rows x 8 columns (45 stores, weekly records from Feb 2010 to Oct 2012). No missing values and no duplicates.

| Feature | Description |
|---------|-------------|
| `Store` | Store number (1-45) |
| `Date` | Week of sales |
| `Weekly_Sales` | Sales for the store in that week (target variable) |
| `Holiday_Flag` | 1 if it is a holiday week, otherwise 0 |
| `Temperature` | Temperature on the day of sale |
| `Fuel_Price` | Fuel cost in the region |
| `CPI` | Consumer Price Index |
| `Unemployment` | Unemployment rate |

## 3. Tech Stack

- **Data handling:** pandas, NumPy
- **Visualisation:** Matplotlib, Seaborn, Plotly
- **Statistics:** statsmodels (OLS, seasonal decomposition, VIF)
- **Machine learning:** scikit-learn (pipelines, `GridSearchCV`), XGBoost

## 4. Project Workflow

1. **Load and inspect** the data (`head`, `tail`, `shape`, `info`, `describe`).
2. **Clean and type-cast:** `Date` to datetime, `Store` and `Holiday_Flag` to category; add `Year`, `Month`, `Week` columns for analysis.
3. **Check quality:** no null values, no duplicates.
4. **Outlier treatment:** IQR rule on `Weekly_Sales` (keep values within Q1 - 1.5xIQR and Q3 + 1.5xIQR). This removed 34 rows, leaving **6,401**.
5. **EDA and insights:** correlations, regression plots, per-store plots, yearly store rankings, distribution of each numeric feature.
6. **Statistical checks:** skewness, Variance Inflation Factor (VIF) and an OLS regression.
7. **Feature engineering:** `Year`, `Month`, `Week` dropped before modeling because they showed severe multicollinearity (VIF between 145 and 691) and were not in the original data.
8. **Modeling:** three tree-based models with hyper-parameter tuning.
9. **Time-series decomposition** to inspect trend, seasonality and residuals.

![Correlation heatmap](images/correlation_heatmap.png)

## 5. Key Insights

**Unemployment vs. sales.** Weekly sales and unemployment have a weak negative correlation of **-0.104**. Using per-store correlations, **Store 38** has the strongest negative relationship with unemployment, making it the most exposed store.

**Seasonality and holidays.** Sales show seasonal peaks around holiday weeks, which the box plot of `Holiday_Flag` vs `Weekly_Sales` and the date-wise sales line chart illustrate.

![Sales over time](images/sales_over_time.png)

**Temperature.** Temperature shows only a slight relationship with sales; the project's conclusion notes sales tend to be higher in colder months, which coincides with the year-end holiday season.

**CPI and fuel price.** The CPI effect varies from store to store (45 per-store regression plots). Fuel price shows an influence, but the relationship is not straightforward.

**Top and bottom stores.** Ranking by yearly sales:

| Year | Top store | Yearly sales |
|------|-----------|--------------|
| 2010 | Store 14 | about 95.96 M |
| 2011 | Store 14 | about 102.73 M |
| 2012 | Store 4 | about 92.77 M |

Differences between stores are large. In 2010, yearly sales had a range of about 83.2 M, a mean of about 49.5 M and a coefficient of variation of about 49.6 %. The 2011 coefficient of variation was about 50.3 %.

![Weekly sales by store and year](images/sales_by_store_year.png)

## 6. Predictive Modeling

**Preprocessing** (`ColumnTransformer` inside a `Pipeline`):

| Columns | Transformation | Reason |
|---------|----------------|--------|
| `Unemployment` | `log1p` (FunctionTransformer) | right-skewed (skew about 1.19) |
| `Temperature`, `Fuel_Price` | PowerTransformer | reduce skew |
| `Store`, `Holiday_Flag`, `CPI` | passthrough | no change needed |

**Models and tuning.** An 80/20 train-test split (`random_state=1`) and 5-fold `GridSearchCV` scored on R². Tree-based models were chosen because they cope well with multicollinearity.

| Model | Grid searched | Best parameters |
|-------|---------------|-----------------|
| Decision Tree | `max_depth` in {None, 5, 10, 15} | `max_depth=10` |
| Random Forest | `n_estimators` in {10, 50, 100}, `max_depth` in {None, 5, 10} | `n_estimators=100`, `max_depth=None` |
| XGBoost | `n_estimators` in {50, 100, 200}, `max_depth` in {3, 5, 7} | `n_estimators=200`, `max_depth=5` |

## 7. Results

R² on the held-out test set:

| Model | Test R² |
|-------|---------|
| Decision Tree | 0.920 |
| Random Forest | 0.943 |
| **XGBoost** | **0.964** |

**XGBoost is the best model.** The plots below compare actual and predicted weekly sales on the test set (XGBoost shown).

![XGBoost actual vs predicted](images/pred_xgboost.png)

## 8. Limitations and Known Issues

Documenting these honestly will help anyone reusing the notebook:

- **The 12-week per-store forecast is not implemented yet.** The notebook includes a seasonal decomposition (period = 52), but no model currently produces future forecasts. The models predict on a random test split.
- **Random split on time-ordered data.** A random train/test split lets the model see weeks from the same period it is tested on, so test R² is likely optimistic. A chronological split or time-series cross-validation would be more realistic.
- **Date parsing.** The source dates are `dd-mm-yyyy`, but `pd.to_datetime` without `dayfirst=True` mis-reads some (for example `05-02-2010` becomes 2 May 2010). This affects the derived `Month`/`Week` columns and the date-based plots. Use `pd.to_datetime(df['Date'], dayfirst=True)`.
- **Outlier removal drops real peaks.** The IQR filter removes 34 high-sales weeks, many likely genuine holiday peaks.
- **Cross-validation label.** The notebook prints a value labelled "Mean Squared Error", but it is the negated mean cross-validated R² (about 0.92, 0.95 and 0.96).
- **Deprecated APIs.** `Series.dt.week`, `DataFrame.append` and `sns.distplot` are removed or deprecated in recent library versions.
- **Environment.** The notebook reads the CSV from Google Drive (`/content/drive/MyDrive/...`), so the path must be changed to run it elsewhere.

## 9. Future Work

- Add real 12-week forecasts per store (SARIMA, Prophet, or gradient boosting with lag features).
- Use time-aware validation and fix the date parsing.
- Add features such as promotions, regional data and holiday type.
- Tune further with Bayesian optimisation.
- Build a dashboard for predicted vs. actual sales and an inventory-planning workflow.
- Explore geospatial and customer-segmentation analyses.

## 10. How to Run

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>

# 2. (Optional) create a virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install pandas numpy matplotlib seaborn plotly statsmodels scikit-learn xgboost jupyter

# 4. Launch the notebook
jupyter notebook Problem_Statement_1.ipynb
```

Place `Walmart.csv` next to the notebook and change the read line to:

```python
df = pd.read_csv('Walmart.csv')
```

## 11. Repository Structure

```
.
├── Problem_Statement_1.ipynb   # Full analysis and modeling notebook
├── Walmart.csv                 # Dataset (add this file)
├── README.md                   # This documentation
├── Project_Documentation.pdf   # PDF version of this document
└── images/                     # Figures used in this document
```

---

*Capstone project - Sales Forecasting for a multi-outlet retail chain.*
