# Bank Marketing with PySpark: Spark ML Pipeline and a Streaming Demo

A PySpark project on a small bank-marketing dataset. It predicts whether a customer subscribes to a term deposit (binary classification). It covers EDA, feature engineering, Spark ML models, a Structured Streaming demo, and HDFS/Hive scripts.

> **Read this first (scope and honesty note)**
> - This is a **classification** project, not time-series forecasting.
> - The dataset has only **4,521 rows (375 KB)** and everything runs in Spark **local mode** on one machine. It is a demonstration of the Spark APIs, not a large-scale or cluster result.
> - The model is **weak** (best ROC-AUC 0.696 on a held-out set). Earlier versions of this repo reported ROC-AUC around 0.92. That number came from using the `duration` column, which is only known after the call ends (target leakage). It has been removed. See [Known issues that were fixed](#known-issues-that-were-fixed).
> - The streaming part uses **hand-written rules, not a trained model**.
> - The HDFS and Hive scripts are **written but were not executed** against a Hadoop installation.

## 1. Dataset

`data/bank.csv`: 4,521 rows, 17 columns. The schema matches the public UCI Bank Marketing dataset (the small `bank.csv` sample). The repo does not record where the file was downloaded from, so check the original source licence before reuse.

| Column | Type | Description |
|---|---|---|
| `age`, `balance`, `day`, `campaign`, `pdays`, `previous` | int | Numeric customer / campaign fields (`pdays = -1` means never contacted) |
| `job`, `marital`, `education`, `default`, `housing`, `loan`, `contact`, `month`, `poutcome` | string | Categorical fields. `unknown` is used as a missing marker |
| `duration` | int | Call duration in seconds. **Not used as a feature** (known only after the call) |
| `y` | string | Target: subscribed yes / no |

- Class balance: 4,000 "no" (88.5%) and 521 "yes" (11.5%).
- A model that always predicts "no" gets **87.2% accuracy** on the test split, so accuracy alone says little here.

## 2. What the code does

| Step | File | What it does |
|---|---|---|
| EDA | `spark/eda.py` | Summary statistics, class balance, a few plots, writes parquet |
| Features | `spark/feature_engineering.py` | Replaces `unknown` with the column mode, creates 6 features, then does the train/test split **first** and fits the Spark ML pipeline (StringIndexer, OneHotEncoder, VectorAssembler, StandardScaler) on the **training split only** |
| Models | `spark/model_training.py` | Logistic Regression, Decision Tree, Random Forest (CrossValidator on RF), evaluation, threshold check, saves models |
| Streaming | `streaming/data_simulator.py`, `streaming/spark_streaming.py` | JSON file simulator and a Structured Streaming consumer (see section 5) |
| Helpers | `utils/spark_utils.py` | Spark session helper |
| Storage scripts | `hdfs/hdfs_setup.sh`, `hive/bank_hive.sql` | HDFS folder setup; Hive external table over the CSV and an ORC/Snappy table. **Not executed** |
| Notebooks | `notebooks/01..05` | Walkthrough notebooks. Notebooks 01 to 05 were executed on Google Colab and the saved outputs are in the files |

Engineered features: `balance_per_age`, `is_high_balance`, `contact_intensity`, `is_long_call` (created but **excluded** from the model), `season`, `has_any_loan`, plus a `was_contacted_before` flag from `pdays`. The final feature vector has **56** dimensions.

## 3. Measured results

All numbers come from one run on Google Colab (CPU, PySpark 3.5.0, local mode, seed 42). The raw logs are in [`results/`](results/) and the summary is in `docs/model_results.json`.

Split: 3,662 training rows and 859 test rows. The test set has only **110 subscribers**, so every number below is noisy.

| Model | Accuracy | ROC-AUC | PR-AUC | Subscriber precision | Subscriber recall | Subscriber F1 |
|---|---|---|---|---|---|---|
| Majority-class baseline | 0.8719 | n/a | n/a | n/a | 0 | 0 |
| Logistic Regression | 0.8778 | 0.6879 | 0.3126 | 0.5862 | 0.1545 | 0.2446 |
| Decision Tree | 0.8813 | 0.5786 | 0.3346 | 0.6667 | 0.1455 | 0.2388 |
| Random Forest (numTrees=100, maxDepth=5) | 0.8719 | **0.6962** | **0.3431** | 0.5000 | 0.0727 | 0.1270 |

- Subscriber precision, recall and F1 are for class "yes" at threshold 0.5.
- Random Forest at threshold 0.3: precision 0.6452, recall 0.1818, F1 0.2837 (TP 20, FP 11, TN 738, FN 90).
- The random PR-AUC baseline is 0.128 (110 / 859), so the models do carry some signal, but only a little.
- The comparison table printed by the script and notebook 03 shows **weighted** precision/recall/F1. Weighted recall equals accuracy, so use the subscriber-class columns above to judge how well the models find buyers.
- The best model was chosen by test-set AUC, which is itself a mild form of optimism. A cleaner design would pick the model on cross-validation and use the test set once.

## 4. Data parallelism demo (notebook 05)

What the executed notebook shows on this dataset:
- The default read has **1 partition** (4,521 rows). After `repartition(8)` there are **8 partitions** of about 565 rows each.
- `cache()`: first action 2.6 s, second action 1.3 s. This is a single run on 375 KB of data and the first action also pays for reading the file, so it is a demo of the API, **not a measured speedup**.
- A parquet write produced 2 part files.

The scripts set `spark.sql.shuffle.partitions` and use `parallelism=2` in CrossValidator. Helper functions or snippets for broadcast joins and persist are **not** part of the pipeline code.

## 5. Streaming demo

- `data_simulator.py` writes one JSON record file about every 2 seconds.
- `spark_streaming.py` reads that folder with Structured Streaming (`maxFilesPerTrigger=1`), enriches the records with hand-written features, applies a **1-minute window sliding every 30 seconds with a 2-minute watermark**, and writes results to files.
- Fraud flags are fixed rules (for example `amount > 10000`, `campaign > 15`). The subscription "prediction" is a hand-written score with fixed confidence values. **No trained model is used here.**
- The streaming enrichment re-implements the features by hand and still uses `duration`, so it is not consistent with the trained models.
- In a 150-second run on Colab, the consumer fell behind the producer: files arrive every 2 s but only one file is processed per 10 s trigger, and the processing delay grew from 40 s to 72 s over five batches. Raising `maxFilesPerTrigger` or lowering the trigger interval would be the first fix.

## 6. How to run

The code was developed for Windows and re-run on Google Colab. On Colab nothing extra is needed beyond pip.

```bash
pip install -r requirements.txt     # pyspark 3.5.0 and pinned libraries
# Java 17 is required (on Colab it is already available)
python spark/eda.py
python spark/feature_engineering.py
python spark/model_training.py
```

Windows note: writing parquet or model files with Spark on plain Windows needs the Hadoop `winutils.exe` and `hadoop.dll` binaries. They are third-party binaries, so this project was run on Google Colab (or WSL / Linux) instead. Reading data works without them.

Streaming demo (two terminals): `python streaming/data_simulator.py` and `python streaming/spark_streaming.py`.

## 7. Known issues that were fixed

An audit of the original repo found and fixed these:

| Problem in the original code | Fix |
|---|---|
| `duration` (known only after the call) was used as a feature, which inflated the scores | Removed from the feature set |
| The feature pipeline was fitted on all data before the train/test split | Split first, fit on the training split only |
| Decision Tree AUC was computed from `rawPrediction` (leaf class counts), which gave a wrong value of about 0.34 to 0.43 | Evaluate with `probability`; the correct value for the old data was 0.81 |
| README, JSON and code outputs did not match each other, and notebooks had no saved outputs | Everything was re-run; logs are in `results/`, notebooks contain their outputs |
| README claims about 1 million customers, a 60% call reduction, and parallelism optimizations that were not in the code | Removed |

## 8. Known limitations

- Tiny dataset, one machine, one train/test split, no repeated runs or confidence intervals. Results vary with the seed.
- The `unknown` to mode replacement (job, education, contact, poutcome) is computed on the full data before the split. This is a small leak of test statistics into training.
- The models are weak and barely beat the majority-class baseline on accuracy. Recall for subscribers is low.
- `contact` has 29% `unknown` values that were replaced by the mode `cellular`, which is a strong assumption.
- The saved plots in `docs/plots/` were produced by an earlier version; `eda.py` regenerates only some of them.
- Streaming uses rules and falls behind its input rate (section 5).
- HDFS and Hive scripts were not run, so their behaviour is untested here.
- The `.docx` files in `docs/` are older write-ups and may still contain the pre-fix numbers.

## 9. Repository layout

```
data/bank.csv                  dataset
spark/                         eda.py, feature_engineering.py, model_training.py
streaming/                     data_simulator.py, spark_streaming.py
utils/spark_utils.py           Spark session helper
hdfs/hdfs_setup.sh             HDFS setup script (not executed)
hive/bank_hive.sql             Hive DDL / queries (not executed)
notebooks/                     01..05, executed on Colab, outputs saved
results/                       feature_engineering_run.log, model_training_run.log
docs/                          model_results.json, plots, older write-ups
requirements.txt
```

## 10. Skills this project demonstrates

PySpark DataFrames and SQL functions, Spark ML pipelines and cross-validation, evaluation under class imbalance (baseline, PR-AUC, subscriber-class metrics), diagnosing target leakage and an evaluator bug, Structured Streaming with windows and watermarks, and reproducible re-runs on Colab.
