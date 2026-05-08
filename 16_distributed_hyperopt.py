# Databricks notebook source

# MAGIC %md
# MAGIC # Day 16 — Distributed Hyperopt with SparkTrials
# MAGIC
# MAGIC **Goal.** Tune a single-node sklearn model in parallel using the cluster
# MAGIC as workers.
# MAGIC
# MAGIC **Cert topics.** SparkTrials, parallelism, when to use Hyperopt vs. CrossValidator.

# COMMAND ----------

# === Setup cell ===
import pandas as pd
train_df = spark.table("silver.telco_train").toPandas()
val_df   = spark.table("silver.telco_val").toPandas()

target = "Churn"
drop_for_x = [target, "tenure_bucket", "Contract_te"]
X_train = pd.get_dummies(train_df.drop(columns=drop_for_x), drop_first=True).fillna(0)
X_val   = pd.get_dummies(val_df.drop(columns=drop_for_x),   drop_first=True).fillna(0)
X_val   = X_val.reindex(columns=X_train.columns, fill_value=0)
y_train = train_df[target].values
y_val   = val_df[target].values

# COMMAND ----------

# MAGIC %md
# MAGIC ## Task 1 — Same Day-10 objective, swap Trials for SparkTrials

# COMMAND ----------

import time
import mlflow
from hyperopt import hp, fmin, tpe, STATUS_OK, space_eval
from hyperopt import Trials, SparkTrials
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

mlflow.set_experiment("/Users/<you>/dbx_ml_assoc/telco_churn")  # adjust

space = {
    "n_estimators":     hp.quniform("n_estimators", 50, 400, 25),
    "max_depth":        hp.quniform("max_depth", 3, 20, 1),
    "min_samples_leaf": hp.quniform("min_samples_leaf", 1, 20, 1),
    "max_features":     hp.choice("max_features", ["sqrt", "log2", 0.5]),
}

def objective(params):
    params = {
        "n_estimators":     int(params["n_estimators"]),
        "max_depth":        int(params["max_depth"]),
        "min_samples_leaf": int(params["min_samples_leaf"]),
        "max_features":     params["max_features"],
        "random_state":     42,
        "n_jobs":           1,   # let SparkTrials parallelize across trials
    }
    model = RandomForestClassifier(**params).fit(X_train, y_train)
    proba = model.predict_proba(X_val)[:, 1]
    auc = roc_auc_score(y_val, proba)
    return {"loss": -auc, "status": STATUS_OK}

# COMMAND ----------

# MAGIC %md
# MAGIC ## Task 2 — Time the difference

# COMMAND ----------

# Sequential
t0 = time.time()
fmin(objective, space, algo=tpe.suggest, max_evals=20, trials=Trials())
print("sequential:", round(time.time() - t0, 1), "s")

# COMMAND ----------

# Distributed
t0 = time.time()
spark_trials = SparkTrials(parallelism=4)
with mlflow.start_run(run_name="hyperopt_spark_trials"):
    fmin(objective, space, algo=tpe.suggest, max_evals=20, trials=spark_trials)
print("SparkTrials(parallelism=4):", round(time.time() - t0, 1), "s")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Task 3 — Decision tree
# MAGIC
# MAGIC Fill in: when do you reach for **SparkTrials** vs. Spark ML's **CrossValidator**?
# MAGIC
# MAGIC - SparkTrials → ...
# MAGIC - CrossValidator → ...
# MAGIC
# MAGIC > ...
# MAGIC
# MAGIC **Cert tip.** TPE is *sequential* by nature — each suggestion uses prior trials.
# MAGIC Setting `parallelism` very high reduces TPE's quality. A common rule is
# MAGIC `parallelism ≈ sqrt(max_evals)`.
