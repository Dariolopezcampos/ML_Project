"""
ml_utils.py - shared building blocks of the Machine Learning project.

This module MUST be in the same folder as the notebooks and as app.py:
the saved models (joblib files) contain objects defined here (IQRCapper,
clean_bank, clean_ames), so Python needs to import this file to load them.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, OneToOneFeatureMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (FunctionTransformer, OneHotEncoder,
                                   OrdinalEncoder, StandardScaler)

SEED = 7  # same seed as in the laboratories


# ----------------------------------------------------------------------------
# Outlier treatment: winsorization with the Tukey fences (Laboratory 3, Task 6)
# ----------------------------------------------------------------------------
class IQRCapper(OneToOneFeatureMixin, TransformerMixin, BaseEstimator):
    """Clip every column to [Q1 - k*IQR, Q3 + k*IQR].

    * The fences are learned on the training data only (no leakage).
    * k = 1.5 flags "outliers", k = 3 flags "extreme outliers".
    * Columns with IQR == 0 (zero-inflated counts, binary indicators) are left
      unchanged, otherwise the rare non-zero values would be destroyed.
    """

    def __init__(self, k=3.0):
        self.k = k

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        q1 = np.nanpercentile(X, 25, axis=0)
        q3 = np.nanpercentile(X, 75, axis=0)
        iqr = q3 - q1
        lower = q1 - self.k * iqr
        upper = q3 + self.k * iqr
        flat = iqr == 0
        lower[flat] = -np.inf
        upper[flat] = np.inf
        self.lower_, self.upper_ = lower, upper
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        return np.clip(X, self.lower_, self.upper_)

    def n_capped(self, X):
        """Number of values that would be modified in each column."""
        X = np.asarray(X, dtype=float)
        return ((X < self.lower_) | (X > self.upper_)).sum(axis=0)


# ----------------------------------------------------------------------------
# Dataset 1 (classification): Bank Marketing - bank-additional-full.csv
# ----------------------------------------------------------------------------
# 'duration' is NOT a feature: it is only known after the call ends (data leakage).
BANK_NUMERIC = ["age", "campaign", "pdays", "previous", "emp.var.rate",
                "cons.price.idx", "cons.conf.idx", "euribor3m", "nr.employed"]
BANK_CATEGORICAL = ["job", "marital", "education", "default", "housing", "loan",
                    "contact", "month", "day_of_week", "poutcome"]
BANK_FEATURES = ["age", "job", "marital", "education", "default", "housing",
                 "loan", "contact", "month", "day_of_week", "campaign", "pdays",
                 "previous", "poutcome", "emp.var.rate", "cons.price.idx",
                 "cons.conf.idx", "euribor3m", "nr.employed"]


def clean_bank(X):
    """Stateless cleaning applied inside the pipeline (also at prediction time).

    * keeps only the 19 model features (drops 'duration' and the target if present)
    * pdays == 999 is a sentinel meaning "never contacted before" -> NaN
    """
    X = pd.DataFrame(X).copy()
    X = X[BANK_FEATURES]
    for c in BANK_NUMERIC:
        X[c] = pd.to_numeric(X[c], errors="coerce")
    X["pdays"] = X["pdays"].replace(999, np.nan)
    for c in BANK_CATEGORICAL:
        X[c] = X[c].astype(object)
    return X


def make_bank_preprocessor(unknown_as_category=True):
    """ColumnTransformer for the Bank Marketing data (input = output of clean_bank).

    numeric     : median imputation (+ missing indicator) -> IQR capping (k=3) -> standardization
    categorical : missing/'unknown' kept as its own category -> one-hot encoding
    """
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
        ("capper", IQRCapper(k=3.0)),
        ("scaler", StandardScaler()),
    ])
    if unknown_as_category:
        cat_imputer = SimpleImputer(strategy="constant", fill_value="unknown")
    else:  # only used for the justification experiment in notebook 01
        cat_imputer = SimpleImputer(strategy="most_frequent")
    cat_pipe = Pipeline([
        ("imputer", cat_imputer),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([("num", num_pipe, BANK_NUMERIC),
                              ("cat", cat_pipe, BANK_CATEGORICAL)],
                             sparse_threshold=0)


# ----------------------------------------------------------------------------
# Dataset 2 (regression): Ames Housing - Kaggle "House Prices" train.csv
# ----------------------------------------------------------------------------
# Quality scales (Po < Fa < TA < Gd < Ex); NaN means "feature absent" -> 'None'
AMES_ORDINAL = ["ExterQual", "ExterCond", "BsmtQual", "BsmtCond", "HeatingQC",
                "KitchenQual", "FireplaceQu", "GarageQual", "GarageCond", "PoolQC"]
AMES_ORDER = ["None", "Po", "Fa", "TA", "Gd", "Ex"]


def clean_ames(X):
    """Stateless cleaning + feature engineering applied inside the pipeline.

    * drops Id / SalePrice if present
    * MSSubClass is a category code stored as a number -> text
    * adds TotalSF, HouseAge, RemodAge, TotalBath
    """
    X = pd.DataFrame(X).copy()
    X = X.drop(columns=[c for c in ["Id", "SalePrice"] if c in X.columns])

    cat_cols = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])
                or c == "MSSubClass"]
    for c in cat_cols:
        if c == "MSSubClass":
            num = pd.to_numeric(X[c], errors="coerce")
            X[c] = num.map(lambda v: str(int(v)) if pd.notna(v) else np.nan).astype(object)
        else:
            X[c] = X[c].astype(object)
    for c in X.columns:
        if c not in cat_cols:
            X[c] = pd.to_numeric(X[c], errors="coerce")

    X["TotalSF"] = X["TotalBsmtSF"].fillna(0) + X["1stFlrSF"] + X["2ndFlrSF"]
    X["HouseAge"] = X["YrSold"] - X["YearBuilt"]
    X["RemodAge"] = X["YrSold"] - X["YearRemodAdd"]
    X["TotalBath"] = (X["FullBath"] + 0.5 * X["HalfBath"]
                      + X["BsmtFullBath"].fillna(0) + 0.5 * X["BsmtHalfBath"].fillna(0))
    return X


def ames_column_groups(X_clean, skew_threshold=0.75, skew_reference=None):
    """Split the cleaned Ames columns into the groups used by the preprocessor.

    skew_reference: data used to measure the skewness (use the TRAINING set).
    """
    ref = X_clean if skew_reference is None else skew_reference
    ordinal = [c for c in AMES_ORDINAL if c in X_clean.columns]
    numeric = [c for c in X_clean.columns if pd.api.types.is_numeric_dtype(X_clean[c])]
    nominal = [c for c in X_clean.columns if c not in numeric and c not in ordinal]
    skewed = [c for c in numeric
              if ref[c].min() >= 0 and ref[c].skew() > skew_threshold]
    regular = [c for c in numeric if c not in skewed]
    return {"skewed": skewed, "regular": regular, "ordinal": ordinal, "nominal": nominal}


def make_ames_preprocessor(groups):
    """ColumnTransformer for the Ames data (input = output of clean_ames).

    skewed numeric : log1p -> median imputation (+indicator) -> IQR capping -> standardization
    other numeric  : median imputation (+indicator) -> IQR capping -> standardization
    ordinal (quality scales) : NaN -> 'None' -> ordinal codes -> standardization
    nominal        : NaN -> 'None' category -> one-hot (rare categories grouped, unseen ignored)
    """
    def numeric_steps(with_log):
        steps = []
        if with_log:
            steps.append(("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")))
        steps += [("imputer", SimpleImputer(strategy="median", add_indicator=True)),
                  ("capper", IQRCapper(k=3.0)),
                  ("scaler", StandardScaler())]
        return Pipeline(steps)

    ordinal_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="None")),
        ("ordinal", OrdinalEncoder(categories=[AMES_ORDER] * len(groups["ordinal"]),
                                   handle_unknown="use_encoded_value", unknown_value=np.nan)),
        ("fill_unknown", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    nominal_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="None")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False,
                                 min_frequency=10)),
    ])
    return ColumnTransformer([
        ("num_skewed", numeric_steps(True), groups["skewed"]),
        ("num_regular", numeric_steps(False), groups["regular"]),
        ("ordinal", ordinal_pipe, groups["ordinal"]),
        ("nominal", nominal_pipe, groups["nominal"]),
    ], sparse_threshold=0)
