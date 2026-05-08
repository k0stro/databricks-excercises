# Databricks notebook source
# MAGIC %md
# MAGIC # Day 3 — EDA in pandas
# MAGIC
# MAGIC **Goal.** Understand the Telco data well enough to make modeling decisions.
# MAGIC
# MAGIC **Cert topics.** Summary statistics, distributions, missingness, outliers, correlations.
# MAGIC
# MAGIC **Dataset.** A (Telco Churn).

# COMMAND ----------

# MAGIC %md
# MAGIC ## Setup cell — Telco loaded and lightly cleaned

# COMMAND ----------

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

df = spark.table("main.bronze.telco_churn").toPandas()
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df["Churn"] = (df["Churn"] == "Yes").astype(int)

print(df.shape)
df.head()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Task 1 — `describe(include="all")` with interpretation
# MAGIC
# MAGIC Run it, then write 3 sentences in a markdown cell as if for a client:
# MAGIC - What's the class balance? Is it imbalanced enough to worry about?
# MAGIC - Any numeric ranges that look suspicious?
# MAGIC - Any types you'd expect numeric that came in as object?

# COMMAND ----------

df.describe(include="all").T

# COMMAND ----------

# MAGIC %md
# MAGIC ### Your interpretation
# MAGIC
# MAGIC -
# MAGIC -
# MAGIC -

# COMMAND ----------

# MAGIC %md
# MAGIC ## Task 2 — Distributions
# MAGIC
# MAGIC First with Databricks' built-in `display()` (auto-charts in the UI), then with matplotlib so you can practice both.

# COMMAND ----------

display(df)  # use the chart icon to plot histograms / bars

# COMMAND ----------

numeric_cols = df.select_dtypes(include=[np.number]).columns.drop("Churn")
fig, axes = plt.subplots(1, len(numeric_cols), figsize=(5 * len(numeric_cols), 4))
for ax, col in zip(axes, numeric_cols):
    ax.hist(df[col].dropna(), bins=30)
    ax.set_title(col)
plt.tight_layout()
plt.show()

# COMMAND ----------

# TODO: bar chart the top 5 values for each categorical column.
# hint: df.select_dtypes(include="object").columns

# COMMAND ----------

# MAGIC %md
# MAGIC ## Task 3 — Missingness
# MAGIC
# MAGIC Quantify per column. For `TotalCharges`, **investigate why** values are missing (look at `tenure == 0`).

# COMMAND ----------

df.isna().sum().sort_values(ascending=False)

# COMMAND ----------

# TODO: subset df to rows with TotalCharges NaN and inspect their tenure values.

# COMMAND ----------

# MAGIC %md
# MAGIC ### Your imputation decision
# MAGIC
# MAGIC Given what you found, what's the right strategy and why?
# MAGIC
# MAGIC -

# COMMAND ----------

# MAGIC %md
# MAGIC ## Task 4 — Outliers (IQR vs. z-score)

# COMMAND ----------

def iqr_outliers(s, k=1.5):
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    lo, hi = q1 - k * (q3 - q1), q3 + k * (q3 - q1)
    return (s < lo) | (s > hi)

def zscore_outliers(s, z=3):
    return ((s - s.mean()).abs() / s.std()) > z

for col in ["MonthlyCharges", "TotalCharges"]:
    s = df[col].dropna()
    print(f"{col}: IQR={iqr_outliers(s).sum()}, z>{3}={zscore_outliers(s).sum()}")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Cert micro-quiz
# MAGIC
# MAGIC *Should outlier removal happen before or after the train/test split, and why?*
# MAGIC
# MAGIC Your answer:

# COMMAND ----------

# MAGIC %md
# MAGIC ## Task 5 — Correlations

# COMMAND ----------

corr = df.select_dtypes(include=[np.number]).corr()
display(corr)

# COMMAND ----------

# TODO: visualize the correlation matrix as a heatmap (matplotlib imshow + colorbar + xticks/yticks).
# Flag any |corr| > 0.7 between *features* (multicollinearity risk) — not feature-vs-target.
