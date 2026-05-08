# Databricks notebook source
# MAGIC %md
# MAGIC # Day 2 — Data loading and Delta tables
# MAGIC
# MAGIC **Goal.** Land Telco Churn and Bike Sharing as Delta tables — your "Bronze" layer.
# MAGIC
# MAGIC **Cert topics.** Reading data, schemas, Delta basics.
# MAGIC
# MAGIC **Datasets.** A (Telco Churn), B (Bike Sharing).

# COMMAND ----------

# MAGIC %md
# MAGIC ## Setup — paths
# MAGIC
# MAGIC Adjust these to your own paths.

# COMMAND ----------

TELCO_CSV = "/Volumes/main/default/raw/telco_churn.csv"
BIKE_CSV  = "/Volumes/main/default/raw/bike_day.csv"

CATALOG = "main"
SCHEMA  = "bronze"

spark.sql(f"CREATE SCHEMA IF NOT EXISTS {CATALOG}.{SCHEMA}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Task 1 — Read with `inferSchema=True` and time it

# COMMAND ----------

import time

t0 = time.time()
df_inferred = (spark.read
               .option("header", True)
               .option("inferSchema", True)
               .csv(TELCO_CSV))
df_inferred.cache().count()
print(f"inferSchema took {time.time() - t0:.2f}s")
df_inferred.printSchema()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Task 2 — Read with an explicit schema and time it
# MAGIC
# MAGIC Why this matters: `inferSchema=True` triggers a full pass over the file before the "real" read. On a 1 GB file you'll feel it. In production we always pass an explicit schema.

# COMMAND ----------

from pyspark.sql.types import StructType, StructField, StringType, DoubleType, IntegerType

telco_schema = StructType([
    StructField("customerID",        StringType()),
    StructField("gender",            StringType()),
    StructField("SeniorCitizen",     IntegerType()),
    StructField("Partner",           StringType()),
    StructField("Dependents",        StringType()),
    StructField("tenure",            IntegerType()),
    StructField("PhoneService",      StringType()),
    StructField("MultipleLines",     StringType()),
    StructField("InternetService",   StringType()),
    StructField("OnlineSecurity",    StringType()),
    StructField("OnlineBackup",      StringType()),
    StructField("DeviceProtection",  StringType()),
    StructField("TechSupport",       StringType()),
    StructField("StreamingTV",       StringType()),
    StructField("StreamingMovies",   StringType()),
    StructField("Contract",          StringType()),
    StructField("PaperlessBilling",  StringType()),
    StructField("PaymentMethod",     StringType()),
    StructField("MonthlyCharges",    DoubleType()),
    StructField("TotalCharges",      StringType()),  # has stray spaces, parse later
    StructField("Churn",             StringType()),
])

t0 = time.time()
df_telco = (spark.read
            .option("header", True)
            .schema(telco_schema)
            .csv(TELCO_CSV))
df_telco.cache().count()
print(f"explicit schema took {time.time() - t0:.2f}s")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Task 3 — Write Telco as a managed Delta table and inspect

# COMMAND ----------

(df_telco.write
 .mode("overwrite")
 .saveAsTable(f"{CATALOG}.{SCHEMA}.telco_churn"))

# COMMAND ----------

# MAGIC %sql
# MAGIC DESCRIBE EXTENDED main.bronze.telco_churn;

# COMMAND ----------

# MAGIC %sql
# MAGIC DESCRIBE HISTORY main.bronze.telco_churn;

# COMMAND ----------

# MAGIC %md
# MAGIC ## Task 4 — Append and time-travel
# MAGIC
# MAGIC Append the same data so you have duplicates. Then use `VERSION AS OF` to read the pre-append state. Then `MERGE` on `customerID` to dedupe.

# COMMAND ----------

# Append
(df_telco.write.mode("append").saveAsTable(f"{CATALOG}.{SCHEMA}.telco_churn"))
print("Row count after append:", spark.table(f"{CATALOG}.{SCHEMA}.telco_churn").count())

# COMMAND ----------

# MAGIC %sql
# MAGIC -- Read the pre-append version
# MAGIC SELECT count(*) FROM main.bronze.telco_churn VERSION AS OF 0;

# COMMAND ----------

# MAGIC %md
# MAGIC ### Dedupe via MERGE
# MAGIC
# MAGIC Roll back by overwriting the table with the deduplicated content. (For a real client we'd use `RESTORE TABLE ... TO VERSION AS OF`.)

# COMMAND ----------

deduped = spark.table(f"{CATALOG}.{SCHEMA}.telco_churn").dropDuplicates(["customerID"])
(deduped.write
 .mode("overwrite")
 .option("overwriteSchema", "true")
 .saveAsTable(f"{CATALOG}.{SCHEMA}.telco_churn"))
print("After dedupe:", spark.table(f"{CATALOG}.{SCHEMA}.telco_churn").count())

# COMMAND ----------

# MAGIC %md
# MAGIC ## Task 5 — Repeat for Bike Sharing

# COMMAND ----------

# TODO: define an explicit schema for day.csv (16 columns).
# Columns: instant, dteday, season, yr, mnth, holiday, weekday, workingday,
# weathersit, temp, atemp, hum, windspeed, casual, registered, cnt.
#
# Then read, write to main.bronze.bike_sharing, and confirm with a SQL SELECT.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Reference
# MAGIC - Managed vs. external table — know the difference (UC: location not specified = managed).
# MAGIC - `mode("overwrite")` vs. `mode("append")` vs. `mode("error")` (default) vs. `mode("ignore")`.
# MAGIC - Time travel: `VERSION AS OF n`, `TIMESTAMP AS OF '...'`.
