# Databricks ML Associate — Starter Notebooks

20 notebooks matching the [study plan](../databricks_ml_associate_study_plan.md). Each is a Databricks notebook source file (`.py` with cell magic comments). They import directly into a Databricks workspace as proper notebooks.

## How to use

### Option A — Databricks Repo (recommended)
1. Push these `.py` files to a Git repo.
2. In Databricks, **Repos** → **Add Repo** → connect to your repo.
3. Open any `.py` — it renders as a notebook automatically.

### Option B — Workspace import
1. In Databricks, **Workspace** → folder → menu → **Import**.
2. Drop the `.zip` (or individual `.py` files).
3. Select **Source** as the file format. They render as notebooks.

## Before you start

1. Create a cluster on **Databricks Runtime 15.4 LTS ML** (or latest LTS ML).
2. Upload the two CSVs (Telco Churn, Bike Sharing `day.csv`) to a known path. The setup cells assume `/Volumes/main/default/raw/...` — adjust the `RAW_PATH` constants if you put them elsewhere (e.g., `/FileStore/datasets/...` on legacy/CE).
3. Edit `mlflow.set_experiment("/Users/<you>/dbx_ml_assoc/telco_churn")` in Days 5, 8, 10, 11, 16, 17 to your actual user path.
4. Adjust `main.default.telco_features` / `main.default.telco_churn` to a catalog/schema you can write to (Day 7 and Day 12). On legacy workspaces without UC, use the commented-out alternative paths in those notebooks.

## What's in each notebook

Every notebook follows the same structure:
- **Header markdown cell** — goal and cert topics.
- **Setup cell** — pre-filled, runnable; loads or recreates everything from previous days. You can run any notebook in isolation.
- **Task cells** — markdown task description + code skeleton with TODOs and hints (not solved exercises).
- **Cert tip** — at the bottom, the gotcha the exam likes to test.

## Skip-stage pattern

Day 6 onwards relies on Delta tables produced by earlier days:

| Created by | Tables |
|---|---|
| Day 2  | `bronze.telco_churn`, `bronze.bike_sharing` |
| Day 6  | `silver.telco_train`, `silver.telco_val`, `silver.telco_test` |
| Day 7  | `main.default.telco_features` (or your equivalent) |
| Day 12 | `gold.telco_predictions` |

If you skip a day, the next day's setup cell will fail with a "table not found" error. You can either:
- Run Day 2 + Day 6 once at the start so all the silver tables exist, then jump around.
- Or replace the `spark.table(...)` calls with `pd.read_csv(...)` directly off the raw file (the cleaning logic is reproduced in each setup cell).

## Order of operations

Roughly the order in the study plan, but with two natural checkpoints where you should run before continuing:

- **After Day 2** — Bronze tables exist.
- **After Day 6** — Silver tables exist (most later notebooks depend on these).

Spark ML days (13–19) only need Bronze; you can do them earlier if you want to break up the pace.
