# Databricks notebook source
# MAGIC %md
# MAGIC # Day 5 — Feature engineering: imputation, encoding, splits
# MAGIC
# MAGIC **Goal.** Build the feature engineering for Telco correctly — including the leakage pitfall.
# MAGIC
# MAGIC **Cert topics.** Missing value imputation, one-hot encoding, train/test split timing, leakage.
# MAGIC
# MAGIC **Dataset.** A (Telco Churn).

# COMMAND ----------

# MAGIC %md
# MAGIC ## Setup cell — load and split, no FE yet

# COMMAND ----------

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

df = spark.table("main.bronze.telco_churn").toPandas()
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df = df.drop(columns=["customerID"])
df["Churn"] = (df["Churn"] == "Yes").astype(int)

train_df, test_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df["Churn"])
train_df, val_df  = train_test_split(train_df, test_size=0.2, random_state=42, stratify=train_df["Churn"])

X_train, y_train = train_df.drop(columns=["Churn"]), train_df["Churn"]
X_val,   y_val   = val_df.drop(columns=["Churn"]),   val_df["Churn"]
X_test,  y_test  = test_df.drop(columns=["Churn"]),  test_df["Churn"]

print(X_train.shape, X_val.shape, X_test.shape)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Task 1 — `ColumnTransformer` with imputation + OHE

# COMMAND ----------

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder

numeric_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()
categorical_cols = X_train.select_dtypes(include="object").columns.tolist()

print("numeric:    ", numeric_cols)
print("categorical:", categorical_cols)

numeric_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
])

categorical_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
])

preprocessor = ColumnTransformer([
    ("num", numeric_pipe, numeric_cols),
    ("cat", categorical_pipe, categorical_cols),
])

# COMMAND ----------

# MAGIC %md
# MAGIC ## Task 2 — Fit on train, transform val and test

# COMMAND ----------

preprocessor.fit(X_train)

X_train_t = preprocessor.transform(X_train)
X_val_t   = preprocessor.transform(X_val)
X_test_t  = preprocessor.transform(X_test)

feature_names = preprocessor.get_feature_names_out()
print("Output shape (train):", X_train_t.shape)
print("Output features:", feature_names[:8], "...")

# Sanity check: same number of columns across splits
assert X_train_t.shape[1] == X_val_t.shape[1] == X_test_t.shape[1]

# COMMAND ----------

# MAGIC %md
# MAGIC ## Task 3 — Demonstrate the leakage failure
# MAGIC
# MAGIC Refit the imputer on the **full** dataset, then split, then compare the imputed values for `TotalCharges` to the train-only-fit version. Write 4 sentences in a markdown cell on what's wrong.

# COMMAND ----------

# Wrong: fit on full df
bad_imputer = SimpleImputer(strategy="median")
bad_imputer.fit(df[numeric_cols])
bad_median = bad_imputer.statistics_[numeric_cols.index("TotalCharges")]

# Right: fit on train only
good_imputer = SimpleImputer(strategy="median")
good_imputer.fit(X_train[numeric_cols])
good_median = good_imputer.statistics_[numeric_cols.index("TotalCharges")]

print(f"Median learned from FULL data:  {bad_median:.2f}")
print(f"Median learned from TRAIN only: {good_median:.2f}")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Why is the "fit on full data" version wrong, and why does the cert care?
# MAGIC
# MAGIC -

# COMMAND ----------

# MAGIC %md
# MAGIC ## Task 4 — Persist the fitted preprocessor for Day 8

# COMMAND ----------

import mlflow

mlflow.set_experiment("/Users/<you>/dbx_ml_assoc/telco_churn")  # adjust to your username

with mlflow.start_run(run_name="day05_preprocessor"):
    mlflow.sklearn.log_model(preprocessor, name="preprocessor",
                             input_example=X_train.head(5))
    print("Logged. Run ID:", mlflow.active_run().info.run_id)
