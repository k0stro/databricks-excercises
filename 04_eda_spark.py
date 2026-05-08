# Databricks notebook source
# MAGIC %md
# MAGIC # Day 4 — EDA in Spark and Pandas API on Spark
# MAGIC
# MAGIC **Goal.** Repeat the EDA at scale using Spark, then with the Pandas API on Spark.
# MAGIC
# MAGIC **Cert topics.** Pandas API on Spark; differences vs. pandas; `display()`; when to use what.
# MAGIC
# MAGIC **Dataset.** C (NYC Taxi 200k sample).

# COMMAND ----------

# MAGIC %md
# MAGIC ## Setup cell — NYC Taxi as Spark DataFrame

# COMMAND ----------

from pyspark.sql import functions as F

# If 2019-01 isn't there, list /databricks-datasets/nyctaxi/tripdata/yellow/ and pick any month.
raw = (spark.read.format("parquet")
       .load("/databricks-datasets/nyctaxi/tripdata/yellow/yellow_tripdata_2019-01.parquet"))

taxi = (raw
        .select("passenger_count", "trip_distance", "PULocationID", "DOLocationID",
                "payment_type", "fare_amount", "tip_amount", "total_amount",
                "tpep_pickup_datetime", "tpep_dropoff_datetime")
        .where("fare_amount BETWEEN 2.5 AND 200")
        .where("trip_distance BETWEEN 0.1 AND 100")
        .sample(False, 0.02, seed=42)
        .limit(200_000)
        .cache())

print(taxi.count())

# COMMAND ----------

# MAGIC %md
# MAGIC ## Task 1 — Summary with `display()` and `summary()`

# COMMAND ----------

display(taxi.summary())

# COMMAND ----------

display(taxi.limit(1000))  # use the chart icon to make a histogram of trip_distance

# COMMAND ----------

# MAGIC %md
# MAGIC ## Task 2 — EDA with the Spark DataFrame API only
# MAGIC
# MAGIC Re-implement Day 3's tasks with `groupBy`, `agg`, `approxQuantile`. No pandas allowed in this section.

# COMMAND ----------

# Per-payment_type stats
display(taxi.groupBy("payment_type").agg(
    F.count("*").alias("n"),
    F.avg("fare_amount").alias("avg_fare"),
    F.avg("tip_amount").alias("avg_tip"),
))

# COMMAND ----------

# Approximate quartiles for IQR-style outlier flagging
q1, q3 = taxi.approxQuantile("fare_amount", [0.25, 0.75], 0.001)
iqr = q3 - q1
print(f"q1={q1}, q3={q3}, IQR={iqr}")
print(f"IQR bounds: [{q1 - 1.5*iqr}, {q3 + 1.5*iqr}]")

n_out = taxi.where((F.col("fare_amount") < q1 - 1.5*iqr) |
                   (F.col("fare_amount") > q3 + 1.5*iqr)).count()
print(f"IQR outliers: {n_out}")

# COMMAND ----------

# TODO: missingness across all columns in one pass.
# hint: F.sum(F.col(c).isNull().cast("int")).alias(c) for each c

# COMMAND ----------

# MAGIC %md
# MAGIC ## Task 3 — Same EDA via Pandas API on Spark
# MAGIC
# MAGIC Note: this is **not** `.toPandas()` — `pyspark.pandas` keeps the data distributed but exposes a pandas-style API.

# COMMAND ----------

import pyspark.pandas as ps

ps.set_option("compute.default_index_type", "distributed")  # avoid the slow sequential index
psdf = taxi.pandas_api()  # convert Spark DF -> pyspark.pandas DataFrame

print(type(psdf))
psdf.describe()

# COMMAND ----------

# Same operations, pandas style
psdf.isnull().sum()

# COMMAND ----------

psdf.groupby("payment_type")[["fare_amount", "tip_amount"]].mean()

# COMMAND ----------

psdf[["passenger_count", "trip_distance", "fare_amount"]].corr()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Task 4 — When to use what
# MAGIC
# MAGIC Imagine a 200 GB dataset on a small cluster. For each option, write what would happen:
# MAGIC
# MAGIC | Option | Behavior on 200 GB |
# MAGIC |---|---|
# MAGIC | `df.toPandas()` followed by `pandas` ops | |
# MAGIC | `pyspark.pandas` (`df.pandas_api()`) | |
# MAGIC | Plain Spark DataFrame API | |
# MAGIC
# MAGIC Cert tip: `pyspark.pandas` is the right answer when the **data doesn't fit in driver memory** but the team thinks in pandas.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Reference
# MAGIC - `display()` is a Databricks utility — not part of open-source PySpark.
# MAGIC - `pyspark.pandas` was formerly Koalas and was merged into Spark 3.2.
# MAGIC - The default `pyspark.pandas` index is sequential (slow); use `compute.default_index_type=distributed`.
