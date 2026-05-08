# Databricks notebook source

# MAGIC %md
# MAGIC # Day 8 — Baseline sklearn + MLflow tracking
# MAGIC
# MAGIC **Goal.** Train your first tracked model and explore the MLflow UI.
# MAGIC
# MAGIC **Cert topics.** MLflow Tracking, autolog, runs, experiments, params, metrics,
# MAGIC artifacts, signatures.

# COMMAND ----------

# === Setup cell — read silver tables from Day 6 ===
import pandas as pd

train_df = spark.table("silver.telco_train").toPandas()
val_df   = spark.table("silver.telco_val").toPandas()
test_df  = spark.table("silver.telco_test").toPandas()

target = "Churn"
drop_for_x = [target, "tenure_bucket", "Contract_te"]  # keep the simple set
X_train = pd.get_dummies(train_df.drop(columns=drop_for_x), drop_first=True).fillna(0)
X_val   = pd.get_dummies(val_df.drop(columns=drop_for_x),   drop_first=True).fillna(0)
X_test  = pd.get_dummies(test_df.drop(columns=drop_for_x),  drop_first=True).fillna(0)

# align columns across splits
X_val  = X_val.reindex(columns=X_train.columns, fill_value=0)
X_test = X_test.reindex(columns=X_train.columns, fill_value=0)

y_train = train_df[target].values
y_val   = val_df[target].values
y_test  = test_df[target].values
print(X_train.shape, X_val.shape, X_test.shape)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Task 1 — Set the experiment and turn on autolog

# COMMAND ----------

import mlflow
import mlflow.sklearn

mlflow.set_experiment("/Users/<you>/dbx_ml_assoc/telco_churn")  # adjust
mlflow.sklearn.autolog(log_input_examples=True, log_model_signatures=True)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Task 2 — Three baselines, each in its own run

# COMMAND ----------

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay

def evaluate(model, name):
    with mlflow.start_run(run_name=name) as run:
        model.fit(X_train, y_train)
        val_proba = model.predict_proba(X_val)[:, 1]
        val_auc = roc_auc_score(y_val, val_proba)
        val_pr  = average_precision_score(y_val, val_proba)
        mlflow.log_metric("val_auc", val_auc)
        mlflow.log_metric("val_pr_auc", val_pr)
        mlflow.set_tag("model_type", name)

        fig, ax = plt.subplots()
        ConfusionMatrixDisplay.from_estimator(model, X_val, y_val, ax=ax)
        mlflow.log_figure(fig, "confusion_matrix.png")
        plt.close(fig)

        print(f"{name}: AUC={val_auc:.4f} PR-AUC={val_pr:.4f} run={run.info.run_id}")
        return run.info.run_id

rid_lr  = evaluate(LogisticRegression(max_iter=1000), "lr")
rid_rf  = evaluate(RandomForestClassifier(n_estimators=200, random_state=42), "rf")
rid_gbt = evaluate(GradientBoostingClassifier(random_state=42), "gbt")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Task 3 — Search runs from code

# COMMAND ----------

runs = mlflow.search_runs(
    filter_string='metrics.val_auc > 0.8 and tags.model_type = "rf"',
    order_by=["metrics.val_auc DESC"],
)
runs[["run_id", "metrics.val_auc", "metrics.val_pr_auc", "tags.model_type"]].head()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Task 4 — Load best run's model and score test

# COMMAND ----------

best = mlflow.search_runs(order_by=["metrics.val_auc DESC"]).iloc[0]
best_run_id = best.run_id
print("best run:", best_run_id, "val_auc:", best["metrics.val_auc"])

model = mlflow.pyfunc.load_model(f"runs:/{best_run_id}/model")
preds = model.predict(X_test)
print("test preds shape:", preds.shape)

# COMMAND ----------

# MAGIC %md
# MAGIC **Cert tip.** Know the difference between `mlflow.<flavor>.log_model` (writes
# MAGIC a flavor-specific model) and `mlflow.pyfunc.load_model` (loads any flavor as
# MAGIC a Python function). Autolog captures params, metrics, model, signature, and
# MAGIC input example for sklearn — the exact set varies by flavor.
