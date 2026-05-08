# Databricks notebook source

# MAGIC %md
# MAGIC # Day 17 — Pandas UDFs and Pandas Function APIs
# MAGIC
# MAGIC **Goal.** Apply a single-node model across a huge Spark DataFrame.
# MAGIC
# MAGIC **Cert topics.** `pandas_udf` (scalar, iterator), `applyInPandas`, `mapInPandas`.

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

# MAGIC %md
# MAGIC ## Task 1 — Scalar pandas UDF

# COMMAND ----------

from pyspark.sql.functions import pandas_udf
from pyspark.sql.types import DoubleType
import pandas as pd

@pandas_udf(DoubleType())
def tip_rate(tip: pd.Series, total: pd.Series) -> pd.Series:
    return (tip / total).fillna(0.0)

scored = taxi.withColumn("tip_rate", tip_rate("tip_amount", "total_amount"))
scored.select("tip_amount", "total_amount", "tip_rate").show(5)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Task 2 — Iterator pandas UDF with cached model
# MAGIC
# MAGIC The iterator form lets you load a model **once per executor**, not once per batch.

# COMMAND ----------

# First train and save a small sklearn model we can broadcast
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
import mlflow.sklearn

sample = taxi.sample(False, 0.1, seed=42).toPandas()
feats = ["passenger_count", "trip_distance", "PULocationID", "DOLocationID"]
rf = RandomForestRegressor(n_estimators=50, max_depth=8, random_state=42, n_jobs=-1)
rf.fit(sample[feats], sample["total_amount"])

mlflow.set_experiment("/Users/<you>/dbx_ml_assoc/telco_churn")  # adjust
with mlflow.start_run(run_name="taxi_rf_for_udf") as r:
    mlflow.sklearn.log_model(rf, "model")
    TAXI_RF_URI = f"runs:/{r.info.run_id}/model"
print(TAXI_RF_URI)

# COMMAND ----------

from typing import Iterator
from pyspark.sql.functions import pandas_udf
from pyspark.sql.types import DoubleType
import mlflow.pyfunc

broadcast_uri = spark.sparkContext.broadcast(TAXI_RF_URI)

@pandas_udf(DoubleType())
def predict_total(it: Iterator[pd.DataFrame]) -> Iterator[pd.Series]:
    # Loaded ONCE per executor task
    model = mlflow.pyfunc.load_model(broadcast_uri.value)
    for batch in it:
        yield pd.Series(model.predict(batch))

feats = ["passenger_count", "trip_distance", "PULocationID", "DOLocationID"]
scored = taxi.withColumn("pred_total", predict_total(*[taxi[c] for c in feats]))
scored.select("total_amount", "pred_total").show(5)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Task 3 — applyInPandas (grouped map)
# MAGIC
# MAGIC Compute, *per `PULocationID`*, the median fare and the ride count.

# COMMAND ----------

from pyspark.sql.types import StructType, StructField, IntegerType, LongType, DoubleType

out_schema = StructType([
    StructField("PULocationID", IntegerType()),
    StructField("n_rides",      LongType()),
    StructField("median_fare",  DoubleType()),
])

def per_zone(pdf: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "PULocationID": [pdf["PULocationID"].iloc[0]],
        "n_rides":      [len(pdf)],
        "median_fare":  [pdf["fare_amount"].median()],
    })

zone_stats = (taxi.groupBy("PULocationID")
                   .applyInPandas(per_zone, schema=out_schema))
zone_stats.orderBy("n_rides", ascending=False).show(5)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Task 4 — mapInPandas
# MAGIC
# MAGIC Stream the whole DataFrame in pandas chunks (no group key).

# COMMAND ----------

out_schema = "PULocationID int, fare_amount double, fare_log double"

def heavy_preprocess(it):
    for pdf in it:
        pdf["fare_log"] = np.log1p(pdf["fare_amount"])
        yield pdf[["PULocationID", "fare_amount", "fare_log"]]

taxi.mapInPandas(heavy_preprocess, schema=out_schema).show(5)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Task 5 — Decision table
# MAGIC
# MAGIC | Situation | Best API |
# MAGIC |---|---|
# MAGIC | Predict per row, simple expression | scalar `pandas_udf` |
# MAGIC | Predict per row, expensive setup (load model) | iterator `pandas_udf` |
# MAGIC | Aggregate / model per group, return any-shape DataFrame | `applyInPandas` |
# MAGIC | Stream the whole DataFrame, transform in pandas chunks | `mapInPandas` |
