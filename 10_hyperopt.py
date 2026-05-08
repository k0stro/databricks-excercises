# Databricks notebook source
# MAGIC %md
# MAGIC # Day 10 — Hyperparameter tuning with Hyperopt
# MAGIC
# MAGIC **Goal.** Tune a model with TPE and learn the Hyperopt mental model.
# MAGIC
# MAGIC **Cert topics.** Hyperopt (`fmin`, `space_eval`, `Trials`, `tpe`, distribution choices).
# MAGIC
# MAGIC **Dataset.** A.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Setup cell — Telco silver loaded into pandas

# COMMAND ----------

import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
import mlflow

train_df = spark.table("main.silver.telco_train").toPandas()
val_df   = spark.table("main.silver.telco_val").toPandas()
for d in (train_df, val_df):
    d.drop(columns=[c for c in ["tenure_bucket", "Contract_te"] if c in d.columns], inplace=True)

X_tr, y_tr = train_df.drop(columns=["Churn"]), train_df["Churn"]
X_val, y_val = val_df.drop(columns=["Churn"]), val_df["Churn"]

num = X_tr.select_dtypes(include=[np.number]).columns.tolist()
cat = X_tr.select_dtypes(include="object").columns.tolist()

def make_pipe(rf_kwargs):
    return Pipeline([
        ("pre", ColumnTransformer([
            ("n", Pipeline([("i", SimpleImputer(strategy="median")),
                            ("s", StandardScaler())]), num),
            ("c", Pipeline([("i", SimpleImputer(strategy="most_frequent")),
                            ("o", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat),
        ])),
        ("rf", RandomForestClassifier(random_state=42, n_jobs=-1, **rf_kwargs)),
    ])

mlflow.set_experiment("/Users/<you>/dbx_ml_assoc/telco_churn")  # adjust

# COMMAND ----------

# MAGIC %md
# MAGIC ## Task 1 — Define the search space

# COMMAND ----------

from hyperopt import hp, fmin, tpe, Trials, STATUS_OK, space_eval

space = {
    "n_estimators":      hp.quniform("n_estimators", 50, 400, 25),
    "max_depth":         hp.quniform("max_depth", 3, 20, 1),
    "min_samples_leaf":  hp.quniform("min_samples_leaf", 1, 20, 1),
    "max_features":      hp.choice("max_features", ["sqrt", "log2", 0.5]),
}

# COMMAND ----------

# MAGIC %md
# MAGIC ## Task 2 — Objective function (logs each trial as a nested run)

# COMMAND ----------

def objective(params):
    # Hyperopt's quniform returns floats — RF wants ints.
    rf_kwargs = {
        "n_estimators":     int(params["n_estimators"]),
        "max_depth":        int(params["max_depth"]),
        "min_samples_leaf": int(params["min_samples_leaf"]),
        "max_features":     params["max_features"],
    }

    with mlflow.start_run(nested=True):
        mlflow.log_params(rf_kwargs)
        pipe = make_pipe(rf_kwargs)
        pipe.fit(X_tr, y_tr)
        proba = pipe.predict_proba(X_val)[:, 1]
        auc = roc_auc_score(y_val, proba)
        mlflow.log_metric("val_auc", auc)
        # Hyperopt minimizes — return negative AUC as the loss
        return {"loss": -auc, "status": STATUS_OK}

# COMMAND ----------

# MAGIC %md
# MAGIC ## Task 3 — Run `fmin` with TPE

# COMMAND ----------

with mlflow.start_run(run_name="hyperopt_rf_tpe") as parent:
    trials = Trials()
    best = fmin(
        fn=objective,
        space=space,
        algo=tpe.suggest,
        max_evals=30,
        trials=trials,
    )
    best_resolved = space_eval(space, best)
    print("Best params (resolved):", best_resolved)
    mlflow.log_params({f"best_{k}": v for k, v in best_resolved.items()})
    mlflow.log_metric("best_val_auc", -min(t["result"]["loss"] for t in trials.trials))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Task 4 — Inspect the trials and the parent run in the UI
# MAGIC
# MAGIC In the Experiments UI:
# MAGIC - Confirm there's one parent run with 30 nested children.
# MAGIC - Sort the children by `val_auc` desc.
# MAGIC - Use the "parallel coordinates" plot to see which hyperparams correlate with high AUC.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Task 5 — TPE vs. random vs. grid (markdown)
# MAGIC
# MAGIC Answer in 4–6 sentences:
# MAGIC - When does TPE pay off vs. random search?
# MAGIC - When is grid search the right call?
# MAGIC - Why does `space_eval` exist? (hint: `hp.choice`)
# MAGIC - What's the role of `max_evals`?
# MAGIC
# MAGIC Your answer:

# COMMAND ----------

# MAGIC %md
# MAGIC ## Cert tip
# MAGIC
# MAGIC Distribution primitives you should be able to recognize:
# MAGIC - `hp.uniform(label, lo, hi)` — continuous
# MAGIC - `hp.loguniform(label, log_lo, log_hi)` — log-scale continuous (e.g., learning rates)
# MAGIC - `hp.quniform(label, lo, hi, q)` — quantized continuous (returns floats! cast to int)
# MAGIC - `hp.choice(label, options)` — discrete; `fmin` returns the **index**, hence `space_eval`
