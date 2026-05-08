# Databricks notebook source

# MAGIC %md
# MAGIC # Day 19 — Distributed ML concepts
# MAGIC
# MAGIC **Goal.** Understand bagging/boosting at scale and what makes a model distributable.
# MAGIC
# MAGIC **Cert topics.** Distributed Linear Regression, Distributed Decision Trees,
# MAGIC bagging vs. boosting.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Task 1 — Conceptual write-up
# MAGIC
# MAGIC Fill in each section in 5–10 sentences.
# MAGIC
# MAGIC ### Distributed Linear Regression
# MAGIC Why does Spark ML's `LinearRegression` use an iterative solver (LBFGS) by default?
# MAGIC What's the alternative (normal equations) and what's its limit?
# MAGIC
# MAGIC > ...
# MAGIC
# MAGIC ### Distributed Decision Trees
# MAGIC Why do tree learners need to aggregate split-finding statistics across executors?
# MAGIC What role does histogram binning play?
# MAGIC
# MAGIC > ...
# MAGIC
# MAGIC ### Bagging vs. Boosting at scale
# MAGIC Why is bagging (RF) embarrassingly parallel and boosting (GBT) sequential?
# MAGIC What's the practical implication for training time?
# MAGIC
# MAGIC > ...

# COMMAND ----------

# === Setup cell — Telco as Spark DataFrame ===
from pyspark.sql import functions as F

spark_df = spark.read.table("bronze.telco_churn")
spark_df = (
    spark_df
    .withColumn("TotalCharges", F.col("TotalCharges").cast("double"))
    .where("TotalCharges IS NOT NULL")
    .withColumn("label", (F.col("Churn") == "Yes").cast("int"))
    .drop("Churn", "customerID")
)

train, test = spark_df.randomSplit([0.8, 0.2], seed=42)
print("train:", train.count(), "test:", test.count())

# COMMAND ----------

from pyspark.ml.feature import StringIndexer, OneHotEncoder, VectorAssembler
from pyspark.ml import Pipeline
from pyspark.ml.classification import RandomForestClassifier, GBTClassifier
from pyspark.ml.evaluation import BinaryClassificationEvaluator

numeric_cols = ["tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen"]
categorical_cols = [c for c, t in spark_df.dtypes
                    if c not in numeric_cols + ["label"] and t == "string"]
indexers = [StringIndexer(inputCol=c, outputCol=c + "_idx", handleInvalid="keep") for c in categorical_cols]
encoders = [OneHotEncoder(inputCol=c + "_idx", outputCol=c + "_ohe") for c in categorical_cols]
assembler = VectorAssembler(
    inputCols=numeric_cols + [c + "_ohe" for c in categorical_cols],
    outputCol="features", handleInvalid="keep",
)
fe_stages = indexers + encoders + [assembler]
evaluator = BinaryClassificationEvaluator(labelCol="label", metricName="areaUnderROC")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Task 2 — Empirical: RF vs GBT training time

# COMMAND ----------

import time

rf  = RandomForestClassifier(featuresCol="features", labelCol="label",
                             numTrees=100, maxDepth=8, seed=42)
gbt = GBTClassifier(featuresCol="features", labelCol="label",
                    maxIter=100, maxDepth=5, seed=42)

t0 = time.time(); rf_m  = Pipeline(stages=fe_stages + [rf]).fit(train);  rf_t  = time.time() - t0
t0 = time.time(); gbt_m = Pipeline(stages=fe_stages + [gbt]).fit(train); gbt_t = time.time() - t0

print(f"RF  trained in {rf_t:.1f}s  AUC={evaluator.evaluate(rf_m.transform(test)):.4f}")
print(f"GBT trained in {gbt_t:.1f}s  AUC={evaluator.evaluate(gbt_m.transform(test)):.4f}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Task 3 — Decision question
# MAGIC
# MAGIC Given a 500 GB dataset and a tight latency budget, which would you reach for?
# MAGIC 1. `sklearn.ensemble.RandomForestClassifier` with `SparkTrials`
# MAGIC 2. Spark ML `RandomForestClassifier`
# MAGIC 3. `xgboost.spark.SparkXGBClassifier`
# MAGIC
# MAGIC Justify in 4 sentences.
# MAGIC
# MAGIC > ...
# MAGIC
# MAGIC **Cert tip.** Distributed XGBoost (`xgboost.spark`) often outperforms Spark ML's
# MAGIC GBT for raw accuracy and is parallelizable. But for the Associate cert, focus
# MAGIC on Spark ML's own RF/GBT and the conceptual differences.
