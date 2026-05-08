# Databricks notebook source

# MAGIC %md
# MAGIC # Day 15 — Spark ML hyperparameter tuning
# MAGIC
# MAGIC **Goal.** Tune Spark ML models with native CV/TVS tooling.
# MAGIC
# MAGIC **Cert topics.** ParamGridBuilder, CrossValidator, TrainValidationSplit, parallelism.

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
from pyspark.ml.classification import RandomForestClassifier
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

rf = RandomForestClassifier(featuresCol="features", labelCol="label", seed=42)
pipeline = Pipeline(stages=indexers + encoders + [assembler, rf])
evaluator = BinaryClassificationEvaluator(labelCol="label", metricName="areaUnderROC")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Task 1 — ParamGrid + CrossValidator

# COMMAND ----------

from pyspark.ml.tuning import ParamGridBuilder, CrossValidator
import time

grid = (ParamGridBuilder()
        .addGrid(rf.numTrees, [50, 100, 200])
        .addGrid(rf.maxDepth, [3, 6, 10])
        .build())

cv = CrossValidator(
    estimator=pipeline,
    estimatorParamMaps=grid,
    evaluator=evaluator,
    numFolds=3,
    parallelism=4,
    seed=42,
)

t0 = time.time()
cv_model = cv.fit(train)
print("CV time:", round(time.time() - t0, 1), "s")
print("test AUC:", evaluator.evaluate(cv_model.transform(test)))

# COMMAND ----------

# tie metric to params
for params, metric in zip(grid, cv_model.avgMetrics):
    cleaned = {k.name: v for k, v in params.items()}
    print(f"AUC={metric:.4f} | {cleaned}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Task 2 — TrainValidationSplit

# COMMAND ----------

from pyspark.ml.tuning import TrainValidationSplit
import time

tvs = TrainValidationSplit(
    estimator=pipeline,
    estimatorParamMaps=grid,
    evaluator=evaluator,
    trainRatio=0.8,
    parallelism=4,
    seed=42,
)
t0 = time.time()
tvs_model = tvs.fit(train)
print("TVS time:", round(time.time() - t0, 1), "s")
print("test AUC:", evaluator.evaluate(tvs_model.transform(test)))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Task 3 — Reflect
# MAGIC
# MAGIC - Within `CrossValidator`, are the k-fold splits done before or after the
# MAGIC   pipeline's transformers are fit? Why does that prevent leakage?
# MAGIC - When would TVS be a smarter pick than CV?
# MAGIC
# MAGIC > ...
