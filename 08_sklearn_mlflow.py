# Databricks notebook source
# MAGIC %md
# MAGIC # Day 8 — Baseline sklearn + MLflow tracking
# MAGIC
# MAGIC **Goal.** Train your first tracked models and explore the MLflow UI thoroughly.
# MAGIC
# MAGIC **Cert topics.** MLflow Tracking, autolog, runs, experiments, parameters, metrics, artifacts, signatures.
# MAGIC
# MAGIC **Dataset.** A.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Setup cell — load Silver tables from Day 6

# COMMAND ----------

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

train_df = spark.table("main.silver.telco_train").toPandas()
val_df   = spark.table("main.silver.telco_val").toPandas()
test_df  = spark.table("main.silver.telco_test").toPandas()

# Drop helper columns that won't generalize as-is
for d in (train_df, val_df, test_df):
    d.drop(columns=[c for c in ["tenure_bucket", "Contract_te"] if c in d.columns], inplace=True)

X_train, y_train = train_df.drop(columns=["Churn"]), train_df["Churn"]
X_val,   y_val   = val_df.drop(columns=["Churn"]),   val_df["Churn"]
X_test,  y_test  = test_df.drop(columns=["Churn"]),  test_df["Churn"]

print(X_train.shape, X_val.shape, X_test.shape)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Task 1 — Set the experiment explicitly
# MAGIC
# MAGIC Always set the experiment path. Default-experiment runs are a real-world headache.

# COMMAND ----------

import mlflow

EXPERIMENT = "/Users/<you>/dbx_ml_assoc/telco_churn"  # adjust to your username
mlflow.set_experiment(EXPERIMENT)
mlflow.sklearn.autolog(log_models=True, log_input_examples=True, log_model_signatures=True)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Task 2 — Three baselines, one MLflow run each

# COMMAND ----------

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

num = X_train.select_dtypes(include=[np.number]).columns.tolist()
cat = X_train.select_dtypes(include="object").columns.tolist()

def make_pipe(estimator):
    return Pipeline([
        ("pre", ColumnTransformer([
            ("n", Pipeline([("i", SimpleImputer(strategy="median")),
                            ("s", StandardScaler())]), num),
            ("c", Pipeline([("i", SimpleImputer(strategy="most_frequent")),
                            ("o", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat),
        ])),
        ("clf", estimator),
    ])

candidates = {
    "logreg":  make_pipe(LogisticRegression(max_iter=1000, C=1.0)),
    "rf":      make_pipe(RandomForestClassifier(n_estimators=200, random_state=42)),
    "gbm":     make_pipe(GradientBoostingClassifier(n_estimators=200, random_state=42)),
}

from sklearn.metrics import roc_auc_score, average_precision_score

run_ids = {}
for name, pipe in candidates.items():
    with mlflow.start_run(run_name=f"baseline_{name}") as run:
        mlflow.set_tag("model_type", name)
        pipe.fit(X_train, y_train)
        proba = pipe.predict_proba(X_val)[:, 1]
        val_auc = roc_auc_score(y_val, proba)
        val_pr  = average_precision_score(y_val, proba)
        # Manually log a metric autolog won't catch by default
        mlflow.log_metric("val_auc", val_auc)
        mlflow.log_metric("val_pr_auc", val_pr)
        print(f"{name}: val_auc={val_auc:.4f}, pr_auc={val_pr:.4f}")
        run_ids[name] = run.info.run_id

# COMMAND ----------

# MAGIC %md
# MAGIC ## Task 3 — One run with manual extras
# MAGIC
# MAGIC Pick the best baseline and re-train logging:
# MAGIC - a confusion matrix figure as an artifact
# MAGIC - a model signature inferred from val data
# MAGIC - an input example

# COMMAND ----------

from sklearn.metrics import ConfusionMatrixDisplay
from mlflow.models import infer_signature

best_name = max(run_ids, key=lambda k: mlflow.get_run(run_ids[k]).data.metrics["val_auc"])
print("Best baseline:", best_name)

mlflow.sklearn.autolog(disable=True)  # we'll log manually here

with mlflow.start_run(run_name=f"manual_{best_name}"):
    pipe = make_pipe(candidates[best_name].steps[-1][1].__class__(**candidates[best_name].steps[-1][1].get_params()))
    pipe.fit(X_train, y_train)
    proba = pipe.predict_proba(X_val)[:, 1]
    preds = (proba >= 0.5).astype(int)

    val_auc = roc_auc_score(y_val, proba)
    mlflow.log_metric("val_auc", val_auc)

    fig, ax = plt.subplots()
    ConfusionMatrixDisplay.from_predictions(y_val, preds, ax=ax)
    fig.savefig("/tmp/cm.png", dpi=120, bbox_inches="tight")
    mlflow.log_artifact("/tmp/cm.png")

    sig = infer_signature(X_val, proba)
    mlflow.sklearn.log_model(
        pipe, name="model",
        signature=sig,
        input_example=X_val.head(3),
    )

# COMMAND ----------

# MAGIC %md
# MAGIC ## Task 4 — MLflow UI exploration
# MAGIC
# MAGIC Open the experiment in the UI (Experiments tab on the left). Practice:
# MAGIC - Sort runs by `val_auc` desc.
# MAGIC - Compare the three baselines side-by-side.
# MAGIC - Use the **search box**: `metrics.val_auc > 0.8 and tags.model_type = "rf"`.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Task 5 — Load best run's model with pyfunc and score test

# COMMAND ----------

best_run_id = max(run_ids.values(),
                  key=lambda rid: mlflow.get_run(rid).data.metrics["val_auc"])

loaded = mlflow.pyfunc.load_model(f"runs:/{best_run_id}/model")
test_proba = loaded.predict(X_test)
# Note: pyfunc's predict returns whatever the underlying flavor returns — for sklearn classifiers,
# that's typically class predictions, not probabilities. Use mlflow.sklearn.load_model
# if you need predict_proba.
print("Test predictions, first 10:", test_proba[:10])

# COMMAND ----------

# MAGIC %md
# MAGIC ## Cert tip
# MAGIC
# MAGIC - `mlflow.<flavor>.autolog()` logs params + metrics + model. Some flavors also auto-log signatures and input examples.
# MAGIC - `mlflow.pyfunc.load_model` returns a generic interface (`predict`); flavor-specific loaders give you the native object back.
# MAGIC - `runs:/<run_id>/<artifact_path>` references a run's artifact; `models:/<name>/<version_or_alias>` references a registered model.
