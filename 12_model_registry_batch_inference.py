# Databricks notebook source
# MAGIC %md
# MAGIC # Day 12 — MLflow Model Registry + batch inference
# MAGIC
# MAGIC **Goal.** Promote a model and use it for batch scoring.
# MAGIC
# MAGIC **Cert topics.** Model Registry (UC aliases or workspace stages), `models:/...` URIs, batch inference patterns.
# MAGIC
# MAGIC **Dataset.** A.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Setup cell — pick the best run from Days 8–11

# COMMAND ----------

import mlflow
from mlflow.tracking import MlflowClient

EXPERIMENT = "/Users/<you>/dbx_ml_assoc/telco_churn"  # adjust
mlflow.set_experiment(EXPERIMENT)

client = MlflowClient()
exp = client.get_experiment_by_name(EXPERIMENT)

best = client.search_runs(
    [exp.experiment_id],
    order_by=["metrics.val_auc DESC"],
    max_results=1,
)[0]

best_run_id = best.info.run_id
print("Best run:", best_run_id)
print("AUC:", best.data.metrics.get("val_auc"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Task 1 — Register the model
# MAGIC
# MAGIC **UC route (modern, preferred):** Register under a 3-level name `<catalog>.<schema>.<model>`.
# MAGIC
# MAGIC **Legacy workspace route:** Register under a single name and use stages.

# COMMAND ----------

# UC route — make sure mlflow points at the UC registry
mlflow.set_registry_uri("databricks-uc")

MODEL_NAME = "main.default.telco_churn"

result = mlflow.register_model(
    model_uri=f"runs:/{best_run_id}/model",
    name=MODEL_NAME,
)
print("Registered version:", result.version)

# COMMAND ----------

# Assign the @champion alias to this version
client.set_registered_model_alias(
    name=MODEL_NAME,
    alias="champion",
    version=result.version,
)

# COMMAND ----------

# MAGIC %md
# MAGIC ### Legacy workspace registry equivalent (don't run if you used UC above)
# MAGIC
# MAGIC ```python
# MAGIC mlflow.set_registry_uri("databricks")  # default workspace registry
# MAGIC result = mlflow.register_model(model_uri=f"runs:/{best_run_id}/model", name="telco_churn")
# MAGIC client.transition_model_version_stage(
# MAGIC     name="telco_churn",
# MAGIC     version=result.version,
# MAGIC     stage="Production",
# MAGIC     archive_existing_versions=True,
# MAGIC )
# MAGIC ```

# COMMAND ----------

# MAGIC %md
# MAGIC ## Task 2 — Load via the registry URI and score test

# COMMAND ----------

# UC: alias-based reference
loaded = mlflow.pyfunc.load_model(f"models:/{MODEL_NAME}@champion")

test_sdf = spark.table("main.silver.telco_test")
test_pdf = test_sdf.toPandas().drop(columns=[c for c in ["tenure_bucket", "Contract_te", "Churn"]
                                              if c in test_sdf.columns])

predictions = loaded.predict(test_pdf)
print("First 10 predictions:", predictions[:10])

# COMMAND ----------

# MAGIC %md
# MAGIC ## Task 3 — Build a batch inference notebook
# MAGIC
# MAGIC In a real client engagement this would be a separate notebook scheduled as a Job. Here we'll do it inline so you see the pattern.

# COMMAND ----------

from pyspark.sql import functions as F

# Create the gold schema if not exists
spark.sql("CREATE SCHEMA IF NOT EXISTS main.gold")

# Pretend test_sdf is "today's batch of new customers"
new_data = test_sdf.drop("Churn")
if "tenure_bucket" in new_data.columns:
    new_data = new_data.drop("tenure_bucket")
if "Contract_te" in new_data.columns:
    new_data = new_data.drop("Contract_te")

# Spark UDF for distributed inference. mlflow.pyfunc.spark_udf is the right tool here.
predict_udf = mlflow.pyfunc.spark_udf(
    spark, model_uri=f"models:/{MODEL_NAME}@champion",
)

scored = (new_data
          .withColumn("prediction", predict_udf(F.struct(*new_data.columns)))
          .withColumn("scored_at", F.current_timestamp()))

(scored
 .write.mode("overwrite")
 .saveAsTable("main.gold.telco_predictions"))

display(spark.table("main.gold.telco_predictions").limit(10))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Task 4 — Schedule it as a daily Job
# MAGIC
# MAGIC UI: Workflows → Create Job → Notebook task → schedule daily. You don't need it to actually run — just configure it. Note the option to use a **job cluster** rather than your interactive cluster.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Task 5 — Register a worse v2 and practice rollback
# MAGIC
# MAGIC Train a deliberately worse model (e.g., `LogisticRegression(C=0.001)`), register it as v2 of the same model, point `@champion` at v2, score, then roll back by re-pointing `@champion` to v1.

# COMMAND ----------

# TODO: train a worse model in a new MLflow run, register as v2, set @champion to v2,
# score test, observe degraded metric, then set @champion back to v1.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Cert tip
# MAGIC
# MAGIC - **UC Model Registry** uses **aliases** (`@champion`, `@challenger`) and **versions**. Aliases are mutable pointers — rollbacks are alias re-points.
# MAGIC - **Legacy workspace registry** uses **stages** (`None`/`Staging`/`Production`/`Archived`).
# MAGIC - `mlflow.pyfunc.spark_udf` is the canonical way to do **distributed batch inference** with a registered model.
# MAGIC - Models logged from a `feature_engineering.create_training_set(...)` have feature dependencies baked in — you can call `fe.score_batch()` and it'll auto-join features at inference time.
