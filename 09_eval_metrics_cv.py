# Databricks notebook source

# MAGIC %md
# MAGIC # Day 9 — Evaluation metrics and cross-validation
# MAGIC
# MAGIC **Goal.** Pick the right metric and CV strategy.
# MAGIC
# MAGIC **Cert topics.** Classification metrics, regression metrics, KFold,
# MAGIC StratifiedKFold, time-based splits.

# COMMAND ----------

# === Setup cell — silver tables for Telco classification ===
import pandas as pd
train_df = spark.table("silver.telco_train").toPandas()
val_df   = spark.table("silver.telco_val").toPandas()
test_df  = spark.table("silver.telco_test").toPandas()

target = "Churn"
drop_for_x = [target, "tenure_bucket", "Contract_te"]
X = pd.get_dummies(pd.concat([train_df, val_df]).drop(columns=drop_for_x),
                   drop_first=True).fillna(0)
y = pd.concat([train_df, val_df])[target].values

# COMMAND ----------

# MAGIC %md
# MAGIC ## Task 1 — Full classification metric panel

# COMMAND ----------

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, average_precision_score,
                             log_loss, confusion_matrix)

X_tr, X_va, y_tr, y_va = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
rf = RandomForestClassifier(n_estimators=200, random_state=42).fit(X_tr, y_tr)
proba = rf.predict_proba(X_va)[:, 1]
pred  = (proba >= 0.5).astype(int)

print("accuracy :", accuracy_score(y_va, pred))
print("precision:", precision_score(y_va, pred))
print("recall   :", recall_score(y_va, pred))
print("f1       :", f1_score(y_va, pred))
print("ROC-AUC  :", roc_auc_score(y_va, proba))
print("PR-AUC   :", average_precision_score(y_va, proba))
print("log_loss :", log_loss(y_va, proba))
print("confusion:")
print(confusion_matrix(y_va, pred))

# COMMAND ----------

# MAGIC %md
# MAGIC Which metric would you report to a client and why?
# MAGIC
# MAGIC > ...

# COMMAND ----------

# MAGIC %md
# MAGIC ## Task 2 — StratifiedKFold cross-validation

# COMMAND ----------

from sklearn.model_selection import StratifiedKFold, cross_val_score
import numpy as np

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_val_score(RandomForestClassifier(n_estimators=200, random_state=42),
                         X, y, cv=skf, scoring="roc_auc", n_jobs=-1)
print(f"CV AUC: {scores.mean():.4f} ± {scores.std():.4f}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Task 3 — Bike Sharing regression

# COMMAND ----------

bike = spark.table("bronze.bike_sharing").toPandas().sort_values("dteday").reset_index(drop=True)
Xb = bike.drop(columns=["dteday", "cnt", "casual", "registered", "instant"])
yb = bike["cnt"].values

# COMMAND ----------

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, mean_absolute_percentage_error

Xb_tr, Xb_va = Xb.iloc[:600], Xb.iloc[600:]
yb_tr, yb_va = yb[:600], yb[600:]
reg = RandomForestRegressor(n_estimators=300, random_state=42).fit(Xb_tr, yb_tr)
pred = reg.predict(Xb_va)

print("MAE  :", mean_absolute_error(yb_va, pred))
print("RMSE :", mean_squared_error(yb_va, pred) ** 0.5)
print("MAPE :", mean_absolute_percentage_error(yb_va, pred))
print("R2   :", r2_score(yb_va, pred))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Task 4 — TimeSeriesSplit vs naive KFold
# MAGIC
# MAGIC Compare cross-validated scores using both. Why does naive KFold leak?

# COMMAND ----------

from sklearn.model_selection import KFold, TimeSeriesSplit

kf  = KFold(n_splits=5, shuffle=True, random_state=42)
tss = TimeSeriesSplit(n_splits=5)

s_kf  = cross_val_score(RandomForestRegressor(n_estimators=200, random_state=42),
                        Xb, yb, cv=kf,  scoring="neg_root_mean_squared_error", n_jobs=-1)
s_tss = cross_val_score(RandomForestRegressor(n_estimators=200, random_state=42),
                        Xb, yb, cv=tss, scoring="neg_root_mean_squared_error", n_jobs=-1)

print("KFold  RMSE:", -s_kf.mean().round(2),  "(suspiciously good)")
print("TSSplit RMSE:", -s_tss.mean().round(2), "(realistic)")

# COMMAND ----------

# MAGIC %md
# MAGIC Write the why:
# MAGIC
# MAGIC > ...
