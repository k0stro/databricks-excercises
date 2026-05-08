# Databricks notebook source

# MAGIC %md
# MAGIC # Day 20 — Mock exam + targeted review
# MAGIC
# MAGIC **Goal.** Find and patch your weak spots. Then schedule the real exam.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 1 — Take a timed practice exam (~60–90 min)
# MAGIC
# MAGIC Suggested sources:
# MAGIC - Databricks Academy practice exam (official, free)
# MAGIC - Skillcertpro / Whizlabs / ExamTopics question banks
# MAGIC
# MAGIC Track every miss in this table:
# MAGIC
# MAGIC | # | Domain | Topic | Why I missed |
# MAGIC |---|---|---|---|
# MAGIC | 1 |  |  |  |
# MAGIC | 2 |  |  |  |
# MAGIC | ... |  |  |  |

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 2 — Domain tally
# MAGIC
# MAGIC Count misses by domain. Identify the **single weakest** and re-read that
# MAGIC week's notebooks for ~30 minutes.
# MAGIC
# MAGIC | Domain | Misses |
# MAGIC |---|---|
# MAGIC | Databricks ML (clusters, Repos, AutoML, Feature Store, MLflow) | |
# MAGIC | ML Workflows (EDA, FE, tuning, eval) | |
# MAGIC | Spark ML (pipelines, distributed training) | |
# MAGIC | Scaling (LR, trees, bagging/boosting, UDFs, pyspark.pandas) | |

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 3 — One-page cheat sheet
# MAGIC
# MAGIC Fill in (or print and pin):
# MAGIC
# MAGIC ### MLflow
# MAGIC - Autolog: which flavors? what gets logged?
# MAGIC - `runs:/<id>/model` vs. `models:/<name>@<alias>` vs. `models:/<name>/<stage>`
# MAGIC - Search syntax: `metrics.x > 0.8 and tags.y = "z"`
# MAGIC
# MAGIC ### Estimator vs Transformer
# MAGIC - Estimator → `fit()` → produces Transformer (Model)
# MAGIC - Transformer → `transform()` only
# MAGIC - `Pipeline` = Estimator; `PipelineModel` = Transformer
# MAGIC
# MAGIC ### Hyperopt
# MAGIC - Distributions: `uniform` / `loguniform` / `quniform` / `choice`
# MAGIC - `hp.choice` returns indices → use `space_eval`
# MAGIC - Trials: `Trials` (sequential), `SparkTrials` (parallel single-node models)
# MAGIC - TPE is sequential by nature → `parallelism ≈ sqrt(max_evals)`
# MAGIC
# MAGIC ### Pandas UDFs / Pandas Function APIs / Pandas API on Spark
# MAGIC - Scalar `pandas_udf`: Series → Series, per row
# MAGIC - Iterator `pandas_udf`: lazy, expensive setup once per executor
# MAGIC - `applyInPandas`: grouped map, define output schema
# MAGIC - `mapInPandas`: stream chunks, no group key
# MAGIC - `pyspark.pandas`: pandas API, distributed execution
# MAGIC
# MAGIC ### Model Registry
# MAGIC - UC: aliases (`@champion`, `@challenger`) + versions
# MAGIC - Legacy: stages (None / Staging / Production / Archived)
# MAGIC
# MAGIC ### Spark ML evaluators
# MAGIC - `BinaryClassificationEvaluator(metricName="areaUnderROC" | "areaUnderPR")`
# MAGIC - `MulticlassClassificationEvaluator(metricName="f1" | "accuracy" | ...)`
# MAGIC - `RegressionEvaluator(metricName="rmse" | "mae" | "r2" | ...)`
# MAGIC
# MAGIC ### AutoML
# MAGIC - Modes: `classify`, `regress`, `forecast`
# MAGIC - Forecasting needs `time_col`, `horizon`, `frequency`
# MAGIC - Glass-box: every trial = MLflow run, best trial has runnable notebook

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 4 — Schedule the real exam
# MAGIC
# MAGIC - [ ] Exam booked
# MAGIC - [ ] ID handy
# MAGIC - [ ] Quiet room confirmed (online proctor)
# MAGIC - [ ] Notes from this study plan archived to your Repo
