# Machine Learning Pipelines & Streamlit Deployment

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://mlproject-iz2vphrxc5bmsvwqgugzvi.streamlit.app)

An end-to-end Machine Learning project covering exploratory data analysis, leakage-free preprocessing, model selection, hyperparameter tuning, and interactive cloud/local deployment via Streamlit.

**Live Demo:** [https://mlproject-iz2vphrxc5bmsvwqgugzvi.streamlit.app](https://mlproject-iz2vphrxc5bmsvwqgugzvi.streamlit.app/)

---

## Project Overview

This repository implements complete supervised learning workflows for two tabular tasks:

1. **Binary Classification — Bank Marketing Dataset**
   * **Goal:** Predict whether a client will subscribe to a term deposit (`yes` / `no`).
   * **Focus:** Handling class imbalance, leakage-free preprocessing via `ColumnTransformer`, and optimizing classification thresholds/metrics (F1-Score, ROC-AUC, Precision-Recall) rather than relying solely on raw accuracy.

2. **Regression — Ames Housing Dataset**
   * **Goal:** Predict residential property sale prices (`SalePrice`).
   * **Focus:** Feature engineering, handling missing values and skewed distributions, and minimizing prediction error evaluated through RMSE, MAE, and $R^2$.

---

## Key Engineering Highlights

* **Zero Data Leakage:** All imputation, scaling, encoding, and transformations are encapsulated inside a single `scikit-learn` `Pipeline` fitted strictly on training folds during cross-validation.
* **Production Input Validation (`ml_utils.py` & `inference.py`):**
  * Validates schema completeness, numeric parsing, and valid domain bounds prior to inference, rejecting malformed rows gracefully without crashing the UI.
  * Handles unseen categorical levels in production via `OneHotEncoder(handle_unknown="ignore")`, surfacing clear user warnings while still generating valid predictions.
* **Dual Inference Modes (`app.py`):**
  * **Single Prediction:** Interactive form with real-time validation and probability/price output.
  * **Batch Prediction (CSV):** Upload CSV files, inspect accepted/warning/rejected row summaries, and download enriched predictions.
* **Reproducibility:** Serialized model pipelines and metadata stored in `models/`, with pinned dependencies (`scikit-learn==1.6.1`) in `requirements.txt` to ensure identical behavior between training notebooks and deployment.

---

## Repository Structure

```text
├── app.py                  # Main Streamlit web application (GUI)
├── ml_utils.py             # Input schema validation, range checks, and warning handlers
├── inference.py            # Shared inference logic for single and batch predictions
├── requirements.txt        # Pinned Python dependencies for reproducibility
├── models/                 # Serialized scikit-learn pipelines (.joblib) and metadata
├── outputs/                # Evaluation metrics and demo batch CSV files
│   ├── demo_classification_batch.csv
│   └── demo_regression_batch.csv
└── notebooks/              # Training, EDA, cross-validation, and tuning notebooks
