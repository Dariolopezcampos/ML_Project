"""
inference.py - everything the GUI needs that does not depend on Streamlit:
  * build_meta()      : describes the model inputs (types, valid ranges, known categories, defaults)
  * validate_frame()  : input validation (missing fields, invalid data types, out-of-range values,
                        unseen categories)
  * predict_frame()   : runs the saved pipeline and formats the predictions
Keeping this logic outside app.py makes it easy to test.
"""
import numpy as np
import pandas as pd


# ----------------------------------------------------------------------------
# small helpers
# ----------------------------------------------------------------------------
def is_blank(v):
    """True for None, NaN and empty / whitespace-only strings."""
    if v is None:
        return True
    if isinstance(v, float) and np.isnan(v):
        return True
    if v is pd.NA:
        return True
    return isinstance(v, str) and v.strip() == ""


def to_cat_str(v):
    """Normalise a categorical value to text (60.0 -> '60'); blanks stay NaN."""
    if is_blank(v):
        return np.nan
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        return str(int(v)) if float(v).is_integer() else str(v)
    return str(v).strip()


# ----------------------------------------------------------------------------
# metadata
# ----------------------------------------------------------------------------
def build_meta(task, X_raw, feature_order, model_name, target_name, title,
               labels=None, unit=None, ranges=None, form_features=None,
               test_metrics=None, importance=None, threshold=0.5, extra=None):
    """Describe the raw input features of a trained pipeline.

    X_raw         : raw TRAINING features (DataFrame) - used to learn types / ranges / categories
    feature_order : exact list (and order) of the raw columns the pipeline expects
    ranges        : optional {feature: (min_valid, max_valid)} overriding the automatic ranges
    form_features : features asked in the manual form (the rest get typical values); None = all
    """
    ranges = ranges or {}
    feats = {}
    for c in feature_order:
        s = X_raw[c]
        n_missing = int(s.isna().sum())
        if pd.api.types.is_numeric_dtype(s):
            lo, hi = float(s.min()), float(s.max())
            span = hi - lo
            vmin, vmax = lo - 0.25 * span, hi + 0.25 * span
            if lo >= 0:
                vmin = max(vmin, 0.0)
            if c in ranges:
                vmin, vmax = ranges[c]
            feats[c] = {"type": "numeric", "min": lo, "max": hi,
                        "valid_min": float(vmin), "valid_max": float(vmax),
                        "default": float(s.median()), "n_missing": n_missing}
        else:
            cs = s.map(to_cat_str)
            mode = cs.mode(dropna=False).iloc[0]
            feats[c] = {"type": "categorical",
                        "categories": sorted(cs.dropna().unique().tolist()),
                        "default": None if is_blank(mode) else str(mode),
                        "n_missing": n_missing}
    form = list(form_features) if form_features else list(feature_order)
    required = [c for c in form if feats[c]["n_missing"] == 0]
    meta = {"task": task, "title": title, "model_name": model_name,
            "target_name": target_name, "unit": unit,
            "labels": list(labels) if labels else None,   # (negative, positive) for classification
            "threshold": threshold,
            "feature_order": list(feature_order), "features": feats,
            "form_features": form, "required_features": required,
            "test_metrics": test_metrics or {}, "importance": importance or {}}
    if extra:
        meta.update(extra)
    return meta


def default_value(spec):
    return spec["default"]


# ----------------------------------------------------------------------------
# validation
# ----------------------------------------------------------------------------
def validate_frame(df, meta):
    """Validate a raw DataFrame (manual form or uploaded CSV).

    Returns (X, issues, status):
      X       : DataFrame with the model columns in the right order and the right dtypes
                (None if a required column is missing from the file)
      issues  : DataFrame [row, column, level, problem, value]  (level = error | warning)
      status  : Series with 'ok' | 'warning' | 'rejected' for every row
    Errors  -> the row is rejected (missing required field, invalid data type, out of range).
    Warnings-> the row is predicted (unseen category, optional column absent).
    """
    feats, order = meta["features"], meta["feature_order"]
    required = set(meta["required_features"])
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    issues = []

    def add(row, col, level, problem, value=""):
        issues.append({"row": row, "column": col, "level": level,
                       "problem": problem, "value": value})

    absent_required = [c for c in required if c not in df.columns]
    if absent_required:
        for c in absent_required:
            add("all", c, "error", "required column is missing from the file")
        return None, pd.DataFrame(issues), None

    X = pd.DataFrame(index=df.index)
    for c in order:
        spec = feats[c]
        if c not in df.columns:   # optional column not provided -> typical training value
            add("all", c, "warning", "column not provided: typical training value used",
                spec["default"])
            X[c] = spec["default"] if spec["type"] == "categorical" else float(spec["default"])
            continue

        raw = df[c]
        blank = raw.map(is_blank)
        if spec["type"] == "numeric":
            num = pd.to_numeric(raw.where(~blank), errors="coerce")
            for i in df.index[~blank & num.isna()]:
                add(i + 1, c, "error", "invalid data type: a number is required", raw[i])
            lo, hi = spec["valid_min"], spec["valid_max"]
            for i in df.index[num.notna() & ((num < lo) | (num > hi))]:
                add(i + 1, c, "error", f"out of range: allowed values are {lo:g} to {hi:g}", raw[i])
            X[c] = num.astype(float)
        else:
            cat = raw.map(to_cat_str)
            known = set(spec["categories"])
            for i in df.index[cat.notna() & ~cat.isin(known)]:
                add(i + 1, c, "warning",
                    "unseen category: not present in the training data, the encoder ignores it "
                    "(all its dummy columns = 0)", cat[i])
            X[c] = cat.astype(object)
        if c in required:
            for i in df.index[blank]:
                add(i + 1, c, "error", "missing value in a required field")

    issues = pd.DataFrame(issues, columns=["row", "column", "level", "problem", "value"])
    if len(issues):   # file-level messages first, then row by row
        issues = (issues.assign(_k=issues["row"].map(lambda r: -1 if r == "all" else int(r)))
                        .sort_values(["_k", "column"], kind="stable").drop(columns="_k").reset_index(drop=True))
    status = pd.Series("ok", index=df.index)
    if len(issues):
        row_issues = issues[issues["row"] != "all"]
        warn_rows = set(row_issues.loc[row_issues["level"] == "warning", "row"]) \
            | set(issues.loc[(issues["row"] == "all") & (issues["level"] == "warning"), "row"])
        err_rows = set(row_issues.loc[row_issues["level"] == "error", "row"])
        status[[i for i in df.index if (i + 1) in warn_rows]] = "warning"
        status[[i for i in df.index if (i + 1) in err_rows]] = "rejected"
    return X[order], issues, status


# ----------------------------------------------------------------------------
# prediction
# ----------------------------------------------------------------------------
def predict_frame(model, X, meta, threshold=None):
    """Predict for already validated rows. Returns a DataFrame with the predictions."""
    X = X[meta["feature_order"]]
    if meta["task"] == "classification":
        neg, pos = meta["labels"]
        thr = meta["threshold"] if threshold is None else threshold
        if hasattr(model, "predict_proba"):
            p = model.predict_proba(X)[:, 1]
            label = np.where(p >= thr, pos, neg)
        else:  # e.g. SVC without probabilities
            p = np.full(len(X), np.nan)
            label = np.where(model.predict(X) == 1, pos, neg)
        return pd.DataFrame({f"prediction ({meta['target_name']})": label,
                             f"probability_{pos}": np.round(p, 4)}, index=X.index)
    pred = model.predict(X)
    return pd.DataFrame({f"predicted_{meta['target_name']}": np.round(pred, 2)}, index=X.index)
