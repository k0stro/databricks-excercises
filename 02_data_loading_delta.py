# Databricks notebook source

# MAGIC %md
# MAGIC # Day 2 — Data loading and Delta tables
# MAGIC
# MAGIC **Goal.** Land Telco Churn and Bike Sharing as Delta tables (Bronze layer).
# MAGIC
# MAGIC **Cert topics.** Reading data, schemas, Delta basics.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Task 1 — Read with inferred vs. explicit schema

# COMMAND ----------

RAW_TELCO = "/Volumes/main/default/raw/telco_churn.csv"  # adjust to your path

import time
t0 = time.time()
df_inferred = spark.read.csv(RAW_TELCO, header=True, inferSchema=True)
print("inferSchema took:", round(time.time() - t0, 2), "s")
df_inferred.printSchema()

# COMMAND ----------

from pyspark.sql.types import StructType, StructField, StringType, IntegerType, DoubleType

schema = StructType([
    StructField("customerID", StringType(), True),
    StructField("gender", StringType(), True),
    StructField("SeniorCitizen", IntegerType(), True),
    StructField("Partner", StringType(), True),
    StructField("Dependents", StringType(), True),
    StructField("tenure", IntegerType(), True),
    StructField("PhoneService", StringType(), True),
    StructField("MultipleLines", StringType(), True),
    StructField("InternetService", StringType(), True),
    StructField("OnlineSecurity", StringType(), True),
    StructField("OnlineBackup", StringType(), True),
    StructField("DeviceProtection", StringType(), True),
    StructField("TechSupport", StringType(), True),
    StructField("StreamingTV", StringType(), True),
    StructField("StreamingMovies", StringType(), True),
    StructField("Contract", StringType(), True),
    StructField("PaperlessBilling", StringType(), True),
    StructField("PaymentMethod", StringType(), True),
    StructField("MonthlyCharges", DoubleType(), True),
    # TotalCharges is read as String first because of blank values; we'll fix later
    StructField("TotalCharges", StringType(), True),
    StructField("Churn", StringType(), True),
])

t0 = time.time()
df_typed = spark.read.csv(RAW_TELCO, header=True, schema=schema)
print("explicit schema took:", round(time.time() - t0, 2), "s")

# COMMAND ----------

# MAGIC %md
# MAGIC **Reflect.** Which is faster? Why does explicit schema matter for production
# MAGIC pipelines (hint: schema drift, data type bugs, performance)?

# COMMAND ----------

# MAGIC %md
# MAGIC ## Task 2 — Write a managed Delta table

# COMMAND ----------

spark.sql("CREATE SCHEMA IF NOT EXISTS bronze")
df_typed.write.mode("overwrite").saveAsTable("bronze.telco_churn")

# COMMAND ----------

%sql DESCRIBE EXTENDED bronze.telco_churn

# COMMAND ----------

%sql DESCRIBE HISTORY bronze.telco_churn

# COMMAND ----------

# MAGIC %md
# MAGIC ## Task 3 — Time travel + MERGE dedup
# MAGIC
# MAGIC Append the same data again so the table contains duplicates, then recover
# MAGIC using time travel and clean up with MERGE.

# COMMAND ----------

df_typed.write.mode("append").saveAsTable("bronze.telco_churn")
print("after append:", spark.table("bronze.telco_churn").count())

# COMMAND ----------

%sql DESCRIBE HISTORY bronze.telco_churn

# COMMAND ----------

# Read the previous version
prev = spark.read.format("delta").option("versionAsOf", 0).table("bronze.telco_churn")
print("v0 rows:", prev.count())

# Overwrite with the deduplicated version
prev.write.mode("overwrite").saveAsTable("bronze.telco_churn")
print("after restore:", spark.table("bronze.telco_churn").count())

# COMMAND ----------

# MAGIC %md
# MAGIC ## Task 4 — Repeat for Bike Sharing

# COMMAND ----------

RAW_BIKE = "/Volumes/main/default/raw/bike_sharing_day.csv"  # adjust to your path

bike = spark.read.csv(RAW_BIKE, header=True, inferSchema=True)
bike.write.mode("overwrite").saveAsTable("bronze.bike_sharing")

# COMMAND ----------

%sql SELECT COUNT(*) AS n, MIN(dteday) AS first_day, MAX(dteday) AS last_day FROM bronze.bike_sharing

# COMMAND ----------

# MAGIC %md
# MAGIC **Done?** You now have `bronze.telco_churn` and `bronze.bike_sharing` ready
# MAGIC to use from any later notebook.
