# Databricks notebook source

# MAGIC %md
# MAGIC # Day 14 — Spark ML training: linear and tree models
# MAGIC
# MAGIC **Goal.** Train and evaluate Spark ML models inside the pipeline from Day 13.
# MAGIC
# MAGIC **Cert topics.** LogisticRegression, RandomForestClassifier, GBTClassifier,
# MAGIC LinearRegression, GBTRegressor, evaluators.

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

# COMMAND ----------

# MAGIC %md
# MAGIC ## Task 1 — Logistic regression

# COMMAND ----------

from pyspark.ml.classification import LogisticRegression
from pyspark.ml.evaluation import BinaryClassificationEvaluator

lr = LogisticRegression(featuresCol="features", labelCol="label", maxIter=20)
pipeline = Pipeline(stages=fe_stages + [lr])
model = pipeline.fit(train)

evaluator = BinaryClassificationEvaluator(labelCol="label", metricName="areaUnderROC")
auc = evaluator.evaluate(model.transform(test))
print("LR AUC:", auc)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Task 2 — Random Forest and GBT

# COMMAND ----------

from pyspark.ml.classification import RandomForestClassifier, GBTClassifier

rf = RandomForestClassifier(featuresCol="features", labelCol="label", numTrees=100, maxDepth=8, seed=42)
rf_model = Pipeline(stages=fe_stages + [rf]).fit(train)
print("RF AUC:", evaluator.evaluate(rf_model.transform(test)))

gbt = GBTClassifier(featuresCol="features", labelCol="label", maxIter=50, maxDepth=5, seed=42)
gbt_model = Pipeline(stages=fe_stages + [gbt]).fit(train)
print("GBT AUC:", evaluator.evaluate(gbt_model.transform(test)))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Task 3 — Feature importances

# COMMAND ----------

rf_stage = rf_model.stages[-1]
importances = rf_stage.featureImportances
print("top features:")
for i in importances.indices[:10]:
    print(f"  index {i}: {importances[i]:.4f}")

# Map index back to name (advanced — uses metadata on the assembled column)
attrs = model.transform(train).schema["features"].metadata.get("ml_attr", {}).get("attrs", {})
print("hint: attrs has 'numeric' and 'binary' lists with name/idx pairs")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Task 4 — Regression on NYC Taxi

# COMMAND ----------

# === Setup cell — NYC Taxi 200k Spark DataFrame ===
from pyspark.sql import functions as F

raw = (
    spark.read.format("parquet")
    .load("/databricks-datasets/nyctaxi/tripdata/yellow/yellow_tripdata_2019-01.parquet")
)

taxi = (
    raw.select(
        "passenger_count", "trip_distance", "PULocationID", "DOLocationID",
        "payment_type", "fare_amount", "tip_amount", "total_amount",
        "tpep_pickup_datetime", "tpep_dropoff_datetime",
    )
    .where("fare_amount BETWEEN 2.5 AND 200")
    .where("trip_distance BETWEEN 0.1 AND 100")
    .sample(False, 0.02, seed=42)
    .limit(200_000)
    .cache()
)

print("rows:", taxi.count())
taxi.printSchema()

# COMMAND ----------

from pyspark.ml.regression import LinearRegression, GBTRegressor
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.feature import VectorAssembler

taxi_train, taxi_test = taxi.randomSplit([0.8, 0.2], seed=42)

feat = VectorAssembler(
    inputCols=["passenger_count", "trip_distance", "PULocationID", "DOLocationID"],
    outputCol="features", handleInvalid="skip",
)

lr = LinearRegression(featuresCol="features", labelCol="total_amount")
pipe = Pipeline(stages=[feat, lr]).fit(taxi_train)
rmse_eval = RegressionEvaluator(labelCol="total_amount", metricName="rmse")
print("LR RMSE:", rmse_eval.evaluate(pipe.transform(taxi_test)))

gbtr = GBTRegressor(featuresCol="features", labelCol="total_amount", maxIter=30, maxDepth=5)
pipe2 = Pipeline(stages=[feat, gbtr]).fit(taxi_train)
print("GBTR RMSE:", rmse_eval.evaluate(pipe2.transform(taxi_test)))
