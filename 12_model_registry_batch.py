# Databricks notebook source

# MAGIC %md
# MAGIC # Day 12 — MLflow Model Registry + batch inference
# MAGIC
# MAGIC **Goal.** Promote a model and use it for batch scoring.
# MAGIC
# MAGIC **Cert topics.** Model Registry (UC aliases / legacy stages), `models:/...` URIs,
# MAGIC batch inference patterns.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Task 1 — Register the best model
# MAGIC
# MAGIC Two paths depending on workspace setup. Use the one that matches yours.

# COMMAND ----------

import mlflow

BEST_RUN_ID = "<paste a run id from Day 8 or 10>"

# ---- UC Model Registry path (preferred) ----
UC_MODEL = "main.default.telco_churn"
mlflow.set_registry_uri("databricks-uc")
result = mlflow.register_model(f"runs:/{BEST_RUN_ID}/model", UC_MODEL)
print("UC version:", result.version)

from mlflow import MlflowClient
client = MlflowClient(registry_uri="databricks-uc")
client.set_registered_model_alias(UC_MODEL, "champion", result.version)

# COMMAND ----------

# ---- Legacy workspace registry path (only run one of these) ----
# mlflow.set_registry_uri("databricks")  # default
# result = mlflow.register_model(f"runs:/{BEST_RUN_ID}/model", "telco_churn")
# client = MlflowClient()
# client.transition_model_version_stage(
#     name="telco_churn",
#     version=result.version,
#     stage="Production",
#     archive_existing_versions=True,
# )

# COMMAND ----------

# MAGIC %md
# MAGIC ## Task 2 — Load the production model

# COMMAND ----------

# UC alias path
model = mlflow.pyfunc.load_model("models:/main.default.telco_churn@champion")

# Legacy path:
# model = mlflow.pyfunc.load_model("models:/telco_churn/Production")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Task 3 — Batch inference notebook

# COMMAND ----------

from pyspark.sql.functions import current_timestamp, lit
import pandas as pd

new_data_pdf = spark.table("silver.telco_test").toPandas()
target = "Churn"
drop_for_x = [target, "tenure_bucket", "Contract_te"]
X = pd.get_dummies(new_data_pdf.drop(columns=drop_for_x), drop_first=True).fillna(0)

# align columns to what the model was trained on (this is brittle by design —
# in real life you'd use a Pipeline that bakes preprocessing into the model)
train_cols = pd.get_dummies(spark.table("silver.telco_train").toPandas()
                            .drop(columns=drop_for_x), drop_first=True).columns
X = X.reindex(columns=train_cols, fill_value=0)

preds = model.predict(X)
out = new_data_pdf[["MonthlyCharges", "tenure"]].copy()
out["churn_prob"] = preds
out["scored_at"] = pd.Timestamp.utcnow()

spark.sql("CREATE SCHEMA IF NOT EXISTS gold")
spark.createDataFrame(out).write.mode("overwrite").saveAsTable("gold.telco_predictions")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Task 4 — Schedule as a Job (UI)
# MAGIC
# MAGIC - [ ] Wrap this notebook into a Job that runs daily.
# MAGIC - [ ] Use a job cluster.
# MAGIC - [ ] Add an email-on-failure notification.
# MAGIC
# MAGIC ## Task 5 — Roll back
# MAGIC
# MAGIC Register a deliberately worse model version (e.g., a `DummyClassifier`),
# MAGIC point `champion` at it, then roll back by re-pointing the alias to the
# MAGIC previous version.
# MAGIC
# MAGIC **Cert tip.** UC Model Registry uses **aliases** (mutable pointers like
# MAGIC `@champion`, `@challenger`) and **versions**. Legacy workspace registry uses
# MAGIC **stages** (`None` / `Staging` / `Production` / `Archived`). The cert may
# MAGIC test either — be ready for both URIs.
