# Databricks notebook source
# MAGIC %md
# MAGIC # Day 11 — AutoML (classification, regression, forecasting)
# MAGIC
# MAGIC **Goal.** Run AutoML, read the generated notebooks, understand what AutoML is and isn't.
# MAGIC
# MAGIC **Cert topics.** AutoML for classification, regression, forecasting; data exploration notebook; best-trial notebook.
# MAGIC
# MAGIC **Datasets.** A (classification), B (regression and forecasting).

# COMMAND ----------

# MAGIC %md
# MAGIC ## Task 1 — Classification AutoML on Telco
# MAGIC
# MAGIC **UI route (recommended for first time):**
# MAGIC 1. Left nav → Experiments → Create AutoML Experiment.
# MAGIC 2. Problem type: **Classification**.
# MAGIC 3. Cluster: your ML cluster.
# MAGIC 4. Dataset: `main.silver.telco_train` (or browse to it).
# MAGIC 5. Prediction target: `Churn`.
# MAGIC 6. Set timeout: 15–20 minutes, ~30 trials.
# MAGIC 7. Click Start.
# MAGIC
# MAGIC **API route (do at least once for the cert):**

# COMMAND ----------

# Uncomment when you actually want to run it. Eats ~15 minutes of cluster time.
#
# from databricks import automl
#
# train_sdf = spark.table("main.silver.telco_train")
# summary = automl.classify(
#     dataset=train_sdf,
#     target_col="Churn",
#     timeout_minutes=15,
#     primary_metric="roc_auc",
# )
# print("Experiment URL:", summary.experiment.artifact_location)
# print("Best trial run ID:", summary.best_trial.mlflow_run_id)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Task 2 — Read the data exploration notebook
# MAGIC
# MAGIC AutoML produces a "Data Exploration" notebook in the experiment artifacts. Open it and note:
# MAGIC - What summary statistics it computes.
# MAGIC - How it visualizes class balance.
# MAGIC - How it detects skew / cardinality / missingness.
# MAGIC
# MAGIC This is essentially a free EDA cheat sheet. Bookmark it.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Task 3 — Read the "Best Trial" notebook
# MAGIC
# MAGIC Open the best-trial notebook attached to the experiment. Identify:
# MAGIC - Imputation strategy
# MAGIC - Encoding strategy
# MAGIC - Cross-validation strategy
# MAGIC - Final estimator
# MAGIC
# MAGIC Write your findings here:
# MAGIC
# MAGIC | Aspect | What AutoML chose |
# MAGIC |---|---|
# MAGIC | Imputation (numeric) | |
# MAGIC | Imputation (categorical) | |
# MAGIC | Encoding | |
# MAGIC | CV | |
# MAGIC | Final estimator | |

# COMMAND ----------

# MAGIC %md
# MAGIC ## Task 4 — Regression AutoML on Bike Sharing
# MAGIC
# MAGIC Same flow, but problem type **Regression**. Target column `cnt`. Drop columns that leak it: `casual`, `registered`, `instant`, `dteday`.

# COMMAND ----------

# Uncomment to run.
#
# from databricks import automl
#
# bike_sdf = spark.table("main.bronze.bike_sharing").drop("casual", "registered", "instant", "dteday")
# summary = automl.regress(
#     dataset=bike_sdf,
#     target_col="cnt",
#     timeout_minutes=10,
#     primary_metric="rmse",
# )

# COMMAND ----------

# MAGIC %md
# MAGIC ## Task 5 — Forecasting AutoML on Bike Sharing

# COMMAND ----------

# Uncomment to run. Forecasting AutoML uses Prophet/ARIMA-family models.
#
# from databricks import automl
# from pyspark.sql import functions as F
#
# bike_ts = (spark.table("main.bronze.bike_sharing")
#            .select(F.col("dteday").cast("date").alias("ds"), F.col("cnt").alias("y")))
#
# summary = automl.forecast(
#     dataset=bike_ts,
#     target_col="y",
#     time_col="ds",
#     horizon=30,
#     frequency="d",
#     timeout_minutes=10,
# )

# COMMAND ----------

# MAGIC %md
# MAGIC ## Cert tip
# MAGIC
# MAGIC AutoML is a **glass-box** tool:
# MAGIC - Every trial is an MLflow run.
# MAGIC - The best trial is a runnable notebook you can edit.
# MAGIC - You can register the best model directly to the Model Registry.
# MAGIC - Forecasting uses Prophet / ARIMA / similar.
# MAGIC - The data exploration notebook is auto-generated and a great EDA template.
