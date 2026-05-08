# Databricks notebook source
# MAGIC %md
# MAGIC # Day 9 — Evaluation metrics and cross-validation
# MAGIC
# MAGIC **Goal.** Pick the right metric and the right CV strategy for the problem.
# MAGIC
# MAGIC **Cert topics.** Classification metrics, regression metrics, k-fold, stratified k-fold, time-based splits.
# MAGIC
# MAGIC **Datasets.** A (Telco) and B (Bike Sharing).

# COMMAND ----------

# MAGIC %md
# MAGIC ## Setup cell — Telco silver + Bike Sharing bronze

# COMMAND ----------

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

# Telco — classification
telco_train = spark.table("main.silver.telco_train").toPandas()
telco_val   = spark.table("main.silver.telco_val").toPandas()
telco_test  = spark.table("main.silver.telco_test").toPandas()
for d in (telco_train, telco_val, telco_test):
    d.drop(columns=[c for c in ["tenure_bucket", "Contract_te"] if c in d.columns], inplace=True)

# Bike — regression with a date column
bike = spark.table("main.bronze.bike_sharing").toPandas()
bike["dteday"] = pd.to_datetime(bike["dteday"])
bike = bike.sort_values("dteday").reset_index(drop=True)
print(bike.shape, bike["dteday"].min(), "→", bike["dteday"].max())

# COMMAND ----------

# MAGIC %md
# MAGIC ## Task 1 — Classification metrics on Telco
# MAGIC
# MAGIC Train a quick RF and report accuracy / precision / recall / F1 / ROC-AUC / PR-AUC / log loss. Then in a markdown cell pick the one you'd report to the client.

# COMMAND ----------

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, average_precision_score, log_loss)

X_tr, y_tr = telco_train.drop(columns=["Churn"]), telco_train["Churn"]
X_val, y_val = telco_val.drop(columns=["Churn"]), telco_val["Churn"]

num = X_tr.select_dtypes(include=[np.number]).columns.tolist()
cat = X_tr.select_dtypes(include="object").columns.tolist()

clf = Pipeline([
    ("pre", ColumnTransformer([
        ("n", Pipeline([("i", SimpleImputer(strategy="median")), ("s", StandardScaler())]), num),
        ("c", Pipeline([("i", SimpleImputer(strategy="most_frequent")),
                        ("o", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat),
    ])),
    ("rf", RandomForestClassifier(n_estimators=200, random_state=42)),
])
clf.fit(X_tr, y_tr)

proba = clf.predict_proba(X_val)[:, 1]
preds = (proba >= 0.5).astype(int)

print(f"Accuracy:  {accuracy_score(y_val, preds):.4f}")
print(f"Precision: {precision_score(y_val, preds):.4f}")
print(f"Recall:    {recall_score(y_val, preds):.4f}")
print(f"F1:        {f1_score(y_val, preds):.4f}")
print(f"ROC-AUC:   {roc_auc_score(y_val, proba):.4f}")
print(f"PR-AUC:    {average_precision_score(y_val, proba):.4f}")
print(f"Log loss:  {log_loss(y_val, proba):.4f}")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Which metric do you report to the client and why?
# MAGIC
# MAGIC -

# COMMAND ----------

# MAGIC %md
# MAGIC ## Task 2 — `StratifiedKFold` on the *combined* train+val
# MAGIC
# MAGIC Compare mean ± std AUC across folds to your single-split val AUC.

# COMMAND ----------

from sklearn.model_selection import StratifiedKFold, cross_val_score

X_all = pd.concat([X_tr, X_val], ignore_index=True)
y_all = pd.concat([y_tr, y_val], ignore_index=True)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_val_score(clf, X_all, y_all, cv=cv, scoring="roc_auc", n_jobs=-1)
print(f"AUC: {scores.mean():.4f} ± {scores.std():.4f}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Task 3 — Regression on Bike Sharing

# COMMAND ----------

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, mean_absolute_percentage_error, r2_score

feature_cols = ["season", "yr", "mnth", "holiday", "weekday", "workingday",
                "weathersit", "temp", "atemp", "hum", "windspeed"]

# Time-respecting split: first 80% by date for train, last 20% for test
cutoff = int(len(bike) * 0.8)
bike_tr, bike_te = bike.iloc[:cutoff], bike.iloc[cutoff:]

reg = RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1)
reg.fit(bike_tr[feature_cols], bike_tr["cnt"])

pred = reg.predict(bike_te[feature_cols])
print(f"MAE:  {mean_absolute_error(bike_te['cnt'], pred):.2f}")
print(f"RMSE: {mean_squared_error(bike_te['cnt'], pred) ** 0.5:.2f}")
print(f"MAPE: {mean_absolute_percentage_error(bike_te['cnt'], pred):.4f}")
print(f"R²:   {r2_score(bike_te['cnt'], pred):.4f}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Task 4 — `TimeSeriesSplit` vs. naive `KFold` on Bike Sharing

# COMMAND ----------

from sklearn.model_selection import TimeSeriesSplit, KFold

tss = TimeSeriesSplit(n_splits=5)
kf  = KFold(n_splits=5, shuffle=True, random_state=42)

X_bike, y_bike = bike[feature_cols], bike["cnt"]

ts_scores = cross_val_score(reg, X_bike, y_bike, cv=tss,
                            scoring="neg_root_mean_squared_error", n_jobs=-1)
kf_scores = cross_val_score(reg, X_bike, y_bike, cv=kf,
                            scoring="neg_root_mean_squared_error", n_jobs=-1)

print(f"TimeSeriesSplit RMSE: {-ts_scores.mean():.2f} ± {ts_scores.std():.2f}")
print(f"Naive KFold RMSE:     {-kf_scores.mean():.2f} ± {kf_scores.std():.2f}")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Why is naive KFold optimistic for time-series?
# MAGIC
# MAGIC -

# COMMAND ----------

# MAGIC %md
# MAGIC ## Task 5 — Threshold tuning practice question
# MAGIC
# MAGIC *Your client cares about catching all churners and is OK with false positives. Which metric do you tune the threshold to maximize, and how do you actually do it?*
# MAGIC
# MAGIC Sketch the code (you don't need to fully implement it), then write the answer:
