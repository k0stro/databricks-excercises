# Databricks notebook source
# MAGIC %md
# MAGIC # Day 6 — Feature engineering: scaling, transforms, target encoding
# MAGIC
# MAGIC **Goal.** Round out the feature engineering toolbox and persist Silver tables.
# MAGIC
# MAGIC **Cert topics.** Scaling, log transforms, encoding choices.
# MAGIC
# MAGIC **Dataset.** A (Telco).

# COMMAND ----------

# MAGIC %md
# MAGIC ## Setup cell — re-create train/val/test (same seeds as Day 5)

# COMMAND ----------

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

df = spark.table("main.bronze.telco_churn").toPandas()
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df = df.drop(columns=["customerID"])
df["Churn"] = (df["Churn"] == "Yes").astype(int)

train_df, test_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df["Churn"])
train_df, val_df  = train_test_split(train_df, test_size=0.2, random_state=42, stratify=train_df["Churn"])

print(train_df.shape, val_df.shape, test_df.shape)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Task 1 — Add `StandardScaler` to the numeric pipeline

# COMMAND ----------

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

numeric_cols = train_df.select_dtypes(include=[np.number]).columns.drop("Churn").tolist()
categorical_cols = train_df.select_dtypes(include="object").columns.tolist()

numeric_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])

categorical_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
])

preprocessor = ColumnTransformer([
    ("num", numeric_pipe, numeric_cols),
    ("cat", categorical_pipe, categorical_cols),
])

X_train = train_df.drop(columns=["Churn"])
preprocessor.fit(X_train)

# Inspect a couple of pre/post-scaled rows
sample = X_train[numeric_cols].head(3)
print("Pre-scaling:")
print(sample)
print("\nPost-scaling:")
print(pd.DataFrame(
    preprocessor.named_transformers_["num"].transform(sample),
    columns=numeric_cols,
))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Task 2 — Log-transform skewed numerics

# COMMAND ----------

fig, axes = plt.subplots(2, 2, figsize=(10, 8))
for ax, col in zip(axes[0], ["MonthlyCharges", "TotalCharges"]):
    ax.hist(train_df[col].dropna(), bins=40)
    ax.set_title(f"{col} (raw)")
for ax, col in zip(axes[1], ["MonthlyCharges", "TotalCharges"]):
    ax.hist(np.log1p(train_df[col].dropna()), bins=40)
    ax.set_title(f"log1p({col})")
plt.tight_layout()
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ### Decision
# MAGIC
# MAGIC Is the log transform worth applying? Why or why not?
# MAGIC
# MAGIC -

# COMMAND ----------

# MAGIC %md
# MAGIC ## Task 3 — Bucketize `tenure` and OHE the buckets

# COMMAND ----------

bins = [-0.1, 12, 24, 48, np.inf]
labels = ["lt_12", "12_24", "24_48", "48_plus"]

train_df["tenure_bucket"] = pd.cut(train_df["tenure"], bins=bins, labels=labels)
val_df["tenure_bucket"]   = pd.cut(val_df["tenure"],   bins=bins, labels=labels)
test_df["tenure_bucket"]  = pd.cut(test_df["tenure"],  bins=bins, labels=labels)

train_df["tenure_bucket"].value_counts()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Task 4 — Manual target (mean) encoding for `Contract`
# MAGIC
# MAGIC Compute the mean churn rate per `Contract` value **using `train_df` only**, then map it to all three splits. Discuss the leakage risk if you forgot the "train only" rule.

# COMMAND ----------

contract_means = train_df.groupby("Contract")["Churn"].mean()
print(contract_means)

train_df["Contract_te"] = train_df["Contract"].map(contract_means)
val_df["Contract_te"]   = val_df["Contract"].map(contract_means)
test_df["Contract_te"]  = test_df["Contract"].map(contract_means)

# COMMAND ----------

# MAGIC %md
# MAGIC ### Why is `category_encoders.TargetEncoder` safer?
# MAGIC
# MAGIC -

# COMMAND ----------

# MAGIC %md
# MAGIC ## Task 5 — Persist Silver tables for downstream days

# COMMAND ----------

spark.sql("CREATE SCHEMA IF NOT EXISTS main.silver")

(spark.createDataFrame(train_df)
 .write.mode("overwrite").saveAsTable("main.silver.telco_train"))
(spark.createDataFrame(val_df)
 .write.mode("overwrite").saveAsTable("main.silver.telco_val"))
(spark.createDataFrame(test_df)
 .write.mode("overwrite").saveAsTable("main.silver.telco_test"))

print("Saved silver tables.")
