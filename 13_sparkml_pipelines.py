# Databricks notebook source

# MAGIC %md
# MAGIC # Day 13 — Spark ML pipelines: transformers and estimators
# MAGIC
# MAGIC **Goal.** Build the Spark ML equivalent of your sklearn pipeline.
# MAGIC
# MAGIC **Cert topics.** Transformer vs. Estimator, fit vs. transform, Pipeline,
# MAGIC VectorAssembler, StringIndexer, OneHotEncoder.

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

# MAGIC %md
# MAGIC ## Task 1 — Identify column types

# COMMAND ----------

numeric_cols = ["tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen"]
categorical_cols = [c for c, t in spark_df.dtypes
                    if c not in numeric_cols + ["label"] and t == "string"]
print("categorical:", categorical_cols)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Task 2 — Build Pipeline stages

# COMMAND ----------

from pyspark.ml.feature import StringIndexer, OneHotEncoder, VectorAssembler
from pyspark.ml import Pipeline

indexers = [
    StringIndexer(inputCol=c, outputCol=c + "_idx", handleInvalid="keep")
    for c in categorical_cols
]
encoders = [
    OneHotEncoder(inputCol=c + "_idx", outputCol=c + "_ohe")
    for c in categorical_cols
]
assembler = VectorAssembler(
    inputCols=numeric_cols + [c + "_ohe" for c in categorical_cols],
    outputCol="features",
    handleInvalid="keep",
)

pipeline = Pipeline(stages=indexers + encoders + [assembler])
pipeline_model = pipeline.fit(train)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Task 3 — Inspect transformed schema

# COMMAND ----------

transformed = pipeline_model.transform(test)
transformed.select("label", "features").show(3, truncate=False)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Task 4 — Estimator vs. Transformer
# MAGIC
# MAGIC Answer in this markdown cell:
# MAGIC
# MAGIC - Is `Pipeline` an Estimator or a Transformer?
# MAGIC - Is `PipelineModel` an Estimator or a Transformer?
# MAGIC - Is `VectorAssembler` an Estimator or a Transformer?
# MAGIC - Is `StringIndexer` an Estimator? What does it produce?
# MAGIC
# MAGIC > ...
# MAGIC
# MAGIC **Cert tip.** Estimator → has `fit()` → produces a Transformer (Model).
# MAGIC Transformer → has `transform()` only.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Task 5 — handleInvalid failure mode

# COMMAND ----------

from pyspark.sql import Row

fake = spark.createDataFrame([
    Row(**{**train.first().asDict(), "Contract": "Lifetime"})
])

strict_indexer = StringIndexer(inputCol="Contract", outputCol="x", handleInvalid="error")
try:
    strict_indexer.fit(train).transform(fake).show()
except Exception as e:
    print("expected error:", type(e).__name__)
