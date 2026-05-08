# Databricks notebook source

# MAGIC %md
# MAGIC # Day 18 — Pandas API on Spark
# MAGIC
# MAGIC **Goal.** Pandas-style code that runs on Spark.
# MAGIC
# MAGIC **Cert topics.** `pyspark.pandas`; when it helps; gotchas.

# COMMAND ----------

import pyspark.pandas as ps

psdf = ps.read_parquet("/databricks-datasets/nyctaxi/tripdata/yellow/yellow_tripdata_2019-01.parquet")
psdf = psdf[(psdf["fare_amount"].between(2.5, 200)) &
            (psdf["trip_distance"].between(0.1, 100))].sample(frac=0.02, random_state=42).head(200_000)
print(type(psdf))
psdf.shape

# COMMAND ----------

# MAGIC %md
# MAGIC ## Task 1 — Pandas operations on a distributed DataFrame

# COMMAND ----------

psdf.describe()

# COMMAND ----------

(psdf.groupby("payment_type")
     .agg(n=("fare_amount", "count"),
          avg_fare=("fare_amount", "mean"),
          med_fare=("fare_amount", "median")))

# COMMAND ----------

psdf.dropna().shape

# COMMAND ----------

# MAGIC %md
# MAGIC ## Task 2 — Conversion gotchas

# COMMAND ----------

# to native pandas: brings ALL data to driver — only safe for small results
small_summary = psdf.describe().to_pandas()
print(type(small_summary))

# back to pyspark.pandas
psdf2 = ps.from_pandas(small_summary)

# COMMAND ----------

# MAGIC %md
# MAGIC Discuss in markdown: when is `.to_pandas()` dangerous? (Driver OOM is the headline.)
# MAGIC
# MAGIC > ...

# COMMAND ----------

# MAGIC %md
# MAGIC ## Task 3 — Distributed default index

# COMMAND ----------

ps.set_option("compute.default_index_type", "distributed")
# repeat an op and notice it's faster on large DFs

# Why? The default 'sequence' index requires a single partition for ordering.
# 'distributed' uses a per-partition incremental index — fast at scale, but
# not guaranteed sequential.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Task 4 — 3-way benchmark

# COMMAND ----------

import time
from pyspark.sql import functions as F

spark_df = spark.read.parquet("/databricks-datasets/nyctaxi/tripdata/yellow/yellow_tripdata_2019-01.parquet")
spark_df = (spark_df
            .where("fare_amount BETWEEN 2.5 AND 200")
            .where("trip_distance BETWEEN 0.1 AND 100")
            .sample(False, 0.02, seed=42)
            .limit(200_000))

# 1. Pandas API on Spark
t0 = time.time()
out1 = (spark_df.pandas_api()
        .groupby("payment_type")
        .agg(n=("fare_amount", "count"),
             avg_fare=("fare_amount", "mean")))
print("pyspark.pandas:", round(time.time() - t0, 2), "s")
print(out1)

# 2. Spark DataFrame API
t0 = time.time()
out2 = (spark_df.groupBy("payment_type")
                .agg(F.count("*").alias("n"),
                     F.avg("fare_amount").alias("avg_fare")))
out2.collect()
print("spark df:", round(time.time() - t0, 2), "s")

# 3. Pure pandas (toPandas first)
t0 = time.time()
pdf = spark_df.toPandas()
out3 = pdf.groupby("payment_type").agg(n=("fare_amount", "count"),
                                       avg_fare=("fare_amount", "mean"))
print("toPandas + pandas:", round(time.time() - t0, 2), "s")

# COMMAND ----------

# MAGIC %md
# MAGIC Pick one operation that has different default behavior than pandas
# MAGIC (e.g., NaN handling in groupby, or sorted output) and document it.
# MAGIC
# MAGIC > ...
