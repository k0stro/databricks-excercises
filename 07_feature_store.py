# Databricks notebook source
# MAGIC %md
# MAGIC # Day 7 — Feature Store / Feature Engineering in Unity Catalog
# MAGIC
# MAGIC **Goal.** Create a feature table, write features once, consume them at training time.
# MAGIC
# MAGIC **Cert topics.** Feature Store basics: feature tables, primary keys, training set creation, point-in-time joins.
# MAGIC
# MAGIC **Dataset.** A (Telco) — pretend `customerID` is the entity key.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Setup cell — re-load raw Telco

# COMMAND ----------

import pandas as pd
from pyspark.sql import functions as F

raw = spark.table("main.bronze.telco_churn")

features_sdf = (raw
                .withColumn("TotalCharges", F.col("TotalCharges").cast("double"))
                .where("TotalCharges IS NOT NULL")
                .drop("Churn"))

labels_sdf = (raw
              .withColumn("label", (F.col("Churn") == "Yes").cast("int"))
              .select("customerID", "label"))

# Add a couple of derived features
features_sdf = features_sdf.withColumn(
    "charges_per_tenure",
    F.when(F.col("tenure") > 0, F.col("TotalCharges") / F.col("tenure")).otherwise(0.0),
)

display(features_sdf.limit(5))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Task 1 — Create the feature table
# MAGIC
# MAGIC Use the Unity Catalog client. (If you're on a non-UC workspace, swap to `databricks.feature_store.FeatureStoreClient` — same idea.)

# COMMAND ----------

from databricks.feature_engineering import FeatureEngineeringClient

fe = FeatureEngineeringClient()

FT_NAME = "main.default.telco_features"

# Drop and recreate so re-runs are idempotent during practice
spark.sql(f"DROP TABLE IF EXISTS {FT_NAME}")

fe.create_table(
    name=FT_NAME,
    primary_keys=["customerID"],
    df=features_sdf,
    description="Telco customer features keyed on customerID",
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Task 2 — Add a new derived feature and `write_table` (merge semantics)

# COMMAND ----------

bins = (features_sdf
        .withColumn("tenure_bucket",
            F.when(F.col("tenure") < 12, "lt_12")
             .when(F.col("tenure") < 24, "12_24")
             .when(F.col("tenure") < 48, "24_48")
             .otherwise("48_plus"))
        .select("customerID", "tenure_bucket"))

# Join the new feature back so we write a single coherent row per customer
updated = features_sdf.join(bins, on="customerID", how="left")

fe.write_table(name=FT_NAME, df=updated, mode="merge")

display(spark.table(FT_NAME).limit(5))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Task 3 — Build a `TrainingSet` joining features to labels

# COMMAND ----------

from databricks.feature_engineering import FeatureLookup

feature_lookups = [
    FeatureLookup(
        table_name=FT_NAME,
        lookup_key="customerID",
        # leave feature_names=None to pull all features
    )
]

training_set = fe.create_training_set(
    df=labels_sdf,
    feature_lookups=feature_lookups,
    label="label",
    exclude_columns=["customerID"],
)

train_df = training_set.load_df().toPandas()
print(train_df.shape)
train_df.head()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Task 4 — Quick sklearn fit on the training set

# COMMAND ----------

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
import numpy as np

y = train_df.pop("label")
X = train_df

X_tr, X_val, y_tr, y_val = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

num = X_tr.select_dtypes(include=[np.number]).columns.tolist()
cat = X_tr.select_dtypes(include="object").columns.tolist()

pre = ColumnTransformer([
    ("n", Pipeline([("i", SimpleImputer(strategy="median")), ("s", StandardScaler())]), num),
    ("c", Pipeline([("i", SimpleImputer(strategy="most_frequent")),
                    ("o", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat),
])

model = Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=1000))])
model.fit(X_tr, y_tr)
print("Val AUC:", roc_auc_score(y_val, model.predict_proba(X_val)[:, 1]))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Task 5 — Reflection
# MAGIC
# MAGIC Write 5 sentences comparing **offline feature lookup** to recomputing features in the training notebook. Specifically:
# MAGIC
# MAGIC - When does the Feature Store actively help? (multiple consumers, point-in-time correctness, online serving)
# MAGIC - When does it add overhead? (single-use features, rapid iteration)
# MAGIC - What does the primary key actually do at lookup time?
# MAGIC - What happens to feature lineage when a model is logged from a `TrainingSet`?
# MAGIC - When would a point-in-time join matter for *this* dataset?
# MAGIC
# MAGIC Your answer:
