# Databricks notebook source
# MAGIC %md
# MAGIC # Day 1 — Workspace, clusters, runtime, Repos, Jobs
# MAGIC
# MAGIC **Goal.** Get fluent with the Databricks ML environment so the rest of the plan moves fast.
# MAGIC
# MAGIC **Cert topics.** Clusters, Databricks Runtime for ML, Repos, Jobs, notebooks, magic commands.
# MAGIC
# MAGIC **Dataset.** None (environment day).

# COMMAND ----------

# MAGIC %md
# MAGIC ## Task 1 — Inspect the ML runtime
# MAGIC
# MAGIC Confirm you're on a **Databricks Runtime for ML** (not standard). The ML runtime ships MLflow, scikit-learn, XGBoost, LightGBM, Hyperopt, etc. preinstalled.

# COMMAND ----------

# MAGIC %pip list | grep -i -E "mlflow|scikit-learn|xgboost|lightgbm|hyperopt|pyspark"

# COMMAND ----------

# MAGIC %md
# MAGIC Write your runtime version and the versions of the libraries above as a markdown bullet list here:
# MAGIC
# MAGIC - DBR version:
# MAGIC - MLflow:
# MAGIC - scikit-learn:
# MAGIC - XGBoost:
# MAGIC - Hyperopt:

# COMMAND ----------

# MAGIC %md
# MAGIC ## Task 2 — Repos
# MAGIC
# MAGIC 1. Connect a Databricks Repo to a private Git repo (UI → Repos → Add Repo).
# MAGIC 2. Move this notebook into the Repo.
# MAGIC 3. Create a feature branch, commit a trivial change, push, then pull.
# MAGIC
# MAGIC No code here — just confirm you did it. Drop the URL of your repo below for your records.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Task 3 — Multi-task Job
# MAGIC
# MAGIC Create a Job (UI → Workflows → Create Job) with two tasks:
# MAGIC - Task A: this notebook
# MAGIC - Task B: a notebook that just prints "hello"
# MAGIC
# MAGIC Chain them sequentially. Run once. Inspect the run history. Note the difference between **all-purpose clusters** (interactive) and **job clusters** (ephemeral, cheaper).

# COMMAND ----------

# MAGIC %md
# MAGIC ## Task 4 — Magic commands
# MAGIC
# MAGIC Try each of the magics below in cells of their own. They're cert-tested.

# COMMAND ----------

# MAGIC %md
# MAGIC This is a `%md` (markdown) cell.

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT current_user(), current_database();

# COMMAND ----------

# MAGIC %sh
# MAGIC echo "shell available on the driver only"
# MAGIC pwd

# COMMAND ----------

# MAGIC %md
# MAGIC ### `%run` — call another notebook
# MAGIC
# MAGIC Create a sibling notebook called `_common` with a single function:
# MAGIC
# MAGIC ```python
# MAGIC def banner(text):
# MAGIC     print("=" * 40)
# MAGIC     print(text)
# MAGIC     print("=" * 40)
# MAGIC ```
# MAGIC
# MAGIC Then `%run` it from this notebook and call `banner("hi")`.

# COMMAND ----------

# MAGIC %run ./_common

# COMMAND ----------

# banner("Day 1 complete")  # uncomment after you create _common

# COMMAND ----------

# MAGIC %md
# MAGIC ## Task 5 — Volumes vs. DBFS
# MAGIC
# MAGIC If your workspace has Unity Catalog, create a Volume to hold raw datasets:
# MAGIC
# MAGIC ```sql
# MAGIC CREATE CATALOG IF NOT EXISTS main;
# MAGIC CREATE SCHEMA IF NOT EXISTS main.default;
# MAGIC CREATE VOLUME IF NOT EXISTS main.default.raw;
# MAGIC ```
# MAGIC
# MAGIC Otherwise use `/FileStore/datasets/` on legacy DBFS.
# MAGIC
# MAGIC Either way, list the contents to confirm you can read/write.

# COMMAND ----------

dbutils.fs.ls("/Volumes/main/default/raw/")  # adjust if you use DBFS

# COMMAND ----------

# MAGIC %md
# MAGIC ## Reference checks before bed
# MAGIC
# MAGIC Be able to recite, in your own words:
# MAGIC - Single-node vs. multi-node clusters
# MAGIC - All-purpose vs. job clusters
# MAGIC - Autoscaling
# MAGIC - DBR ML vs. DBR standard (what's preinstalled)
