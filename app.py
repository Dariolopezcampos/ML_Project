"""
Minimal GUI for the Machine Learning project (Streamlit).

    streamlit run app.py

Two tasks are supported (choose one in the sidebar):
  * Classification - Bank Marketing: will the client subscribe to a term deposit?
  * Regression     - Ames Housing: estimated sale price of a house
Each task offers manual input, batch prediction from a CSV file (with downloadable results),
input validation and an explanation of the model.
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

import ml_utils  # noqa: F401  (the saved pipelines contain objects defined in ml_utils.py)
from inference import predict_frame, validate_frame

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
OTHER = "<other: type a new value>"

st.set_page_config(page_title="ML Project - Predictions", layout="wide")


@st.cache_resource
def load_artifacts(task):
    """Load the saved pipeline and its metadata once."""
    model = joblib.load(MODELS_DIR / f"{task}_model.joblib")
    meta = json.loads((MODELS_DIR / f"{task}_meta.json").read_text())
    return model, meta


# ----------------------------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------------------------
def render_issues(issues):
    """Show validation errors and warnings."""
    if issues is None or len(issues) == 0:
        return
    errors = issues[issues["level"] == "error"]
    warnings = issues[issues["level"] == "warning"]
    if len(errors):
        st.error(f"{len(errors)} validation error(s): the affected rows cannot be predicted.")
        st.dataframe(errors)
    if len(warnings):
        st.warning(f"{len(warnings)} warning(s): the rows are still predicted.")
        st.dataframe(warnings)


def show_single_result(pred, meta, threshold):
    if meta["task"] == "classification":
        pos = meta["labels"][1]
        label, prob = pred.iloc[0, 0], pred.iloc[0, 1]
        left, right = st.columns(2)
        left.metric("Predicted class", str(label))
        if not np.isnan(prob):
            right.metric(f"Probability of '{pos}'", f"{prob:.1%}")
            st.progress(float(min(max(prob, 0.0), 1.0)))
            st.caption(f"Decision threshold: {threshold:.2f} (change it in the sidebar)")
    else:
        value = float(pred.iloc[0, 0])
        st.metric("Estimated sale price", f"${value:,.0f}")
        mae = meta["test_metrics"].get("MAE")
        if mae:
            st.caption(f"Typical absolute error of this model on the test set (MAE): about ${mae:,.0f}")


def manual_inputs(meta, task):
    """One widget per feature of the form. Numbers are typed as text so that invalid data can be validated."""
    feats, required = meta["features"], set(meta["required_features"])
    values = {}
    columns = st.columns(3)
    for i, name in enumerate(meta["form_features"]):
        spec = feats[name]
        label = name + (" *" if name in required else "")
        with columns[i % 3]:
            key = f"{task}_{name}"
            if spec["type"] == "numeric":
                typical = f"{spec['default']:g}"
                values[name] = st.text_input(
                    label, value=typical, key=key,
                    help=f"Allowed range: {spec['valid_min']:g} to {spec['valid_max']:g}. Typical value: {typical}")
            else:
                options = [""] + spec["categories"] + [OTHER]
                index = options.index(spec["default"]) if spec["default"] in options else 0
                help_text = "Required." if name in required else "Leave empty if the house does not have this feature."
                choice = st.selectbox(label, options, index=index, key=key, help=help_text)
                if choice == OTHER:
                    choice = st.text_input(f"{name}: new category", key=key + "_other")
                values[name] = choice
    return values


def typical_values(meta):
    """Typical training values for the features that are not asked in the manual form."""
    out = {}
    for name in meta["feature_order"]:
        if name in meta["form_features"]:
            continue
        default = meta["features"][name]["default"]
        out[name] = np.nan if default is None else default
    return out


# ----------------------------------------------------------------------------------------------
# sidebar: task selection
# ----------------------------------------------------------------------------------------------
st.sidebar.title("Machine Learning Project")
task_label = st.sidebar.radio("Task", ["Classification - bank term deposit", "Regression - house price"])
task = "classification" if task_label.startswith("Classification") else "regression"

if not (MODELS_DIR / f"{task}_model.joblib").exists():
    st.error(f"Model file not found: models/{task}_model.joblib. Run notebook 04 first.")
    st.stop()

model, meta = load_artifacts(task)
st.sidebar.markdown(f"**Model:** {meta['model_name']}")
threshold = None
if task == "classification":
    threshold = st.sidebar.slider("Decision threshold", 0.05, 0.95, float(meta["threshold"]), 0.05,
                                  help="A client is predicted 'yes' when the probability is at least this value. "
                                       "Lower = more recall, higher = more precision.")
st.sidebar.markdown("**Test-set metrics**")
for metric, value in meta["test_metrics"].items():
    st.sidebar.write(f"{metric}: {value}")

st.title(meta["title"])
tab_manual, tab_batch, tab_explain = st.tabs(["Manual input", "Batch prediction (CSV)", "Model and explanation"])

# ----------------------------------------------------------------------------------------------
# tab 1: manual input
# ----------------------------------------------------------------------------------------------
with tab_manual:
    st.write("Fill in the fields and press **Predict**. Fields marked with * are required.")
    values = manual_inputs(meta, task)
    if task == "regression":
        with st.expander("The other features use typical values (median / most frequent value of the training data)"):
            st.dataframe(pd.DataFrame([typical_values(meta)]).T.rename(columns={0: "value used"}).astype(str))

    if st.button("Predict", type="primary", key=f"predict_{task}"):
        row = {**typical_values(meta), **values}
        X, issues, status = validate_frame(pd.DataFrame([row]), meta)
        render_issues(issues)
        if X is not None and status.iloc[0] != "rejected":
            st.success("Input is valid.")
            show_single_result(predict_frame(model, X, meta, threshold), meta, threshold)
        else:
            st.info("Correct the fields above and press Predict again.")

# ----------------------------------------------------------------------------------------------
# tab 2: batch prediction
# ----------------------------------------------------------------------------------------------
with tab_batch:
    st.write("Upload a CSV file with one row per case. Download the template to see the expected columns.")
    template = pd.DataFrame([{c: ("" if meta["features"][c]["default"] is None else meta["features"][c]["default"])
                              for c in meta["feature_order"]}])
    st.download_button("Download CSV template", template.to_csv(index=False).encode("utf-8"),
                       file_name=f"{task}_template.csv", mime="text/csv", key=f"template_{task}")
    st.caption("Required columns: " + ", ".join(meta["required_features"])
               + ". The other columns are optional: if they are missing, typical training values are used.")

    uploaded = st.file_uploader("CSV file", type=["csv"], key=f"upload_{task}")
    if uploaded is not None:
        try:
            batch = pd.read_csv(uploaded, sep=None, engine="python")        # the delimiter is detected automatically
        except Exception as error:
            batch = None
            st.error(f"The file could not be read as a CSV file: {error}")
        if batch is not None and batch.empty:
            st.error("The file contains no rows.")
        elif batch is not None:
            X, issues, status = validate_frame(batch, meta)
            if X is None:
                render_issues(issues)
            else:
                accepted = status != "rejected"
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Rows", len(batch))
                c2.metric("Predicted", int(accepted.sum()))
                c3.metric("Rejected", int((~accepted).sum()))
                c4.metric("With warnings", int((status == "warning").sum()))
                with st.expander("Validation report", expanded=bool(len(issues))):
                    if len(issues):
                        render_issues(issues)
                    else:
                        st.write("No problems found.")

                preds = predict_frame(model, X[accepted], meta, threshold) if accepted.any() else pd.DataFrame(index=batch.index)
                result = batch.copy()
                result["status"] = status
                notes = {}
                for r in issues[issues["row"] != "all"].itertuples():
                    notes.setdefault(r.row, []).append(f"{r.column}: {r.problem.split(':')[0]}")
                result["validation_notes"] = ["; ".join(notes.get(i + 1, [])) for i in range(len(result))]
                result = result.join(preds)

                st.subheader("Predictions")
                pred_cols = list(preds.columns)
                st.dataframe(result[pred_cols + ["status", "validation_notes"] + [c for c in batch.columns][:6]])
                if task == "classification" and pred_cols and accepted.any():
                    st.bar_chart(preds[pred_cols[0]].value_counts())
                st.download_button("Download results (CSV)", result.to_csv(index=False).encode("utf-8"),
                                   file_name=f"{task}_predictions.csv", mime="text/csv", key=f"download_{task}")

# ----------------------------------------------------------------------------------------------
# tab 3: model and explanation
# ----------------------------------------------------------------------------------------------
with tab_explain:
    st.subheader("Selected model")
    st.write(f"**{meta['model_name']}** - evaluated once on an untouched test set.")
    st.table(pd.Series(meta["test_metrics"], name="test set").to_frame())

    st.subheader("Feature influence (permutation importance on the test set)")
    importance = pd.Series(meta["importance"]).sort_values(ascending=False).head(15)
    st.bar_chart(importance)

    st.subheader("Input validation")
    st.markdown(
        "- **Missing fields:** required fields cannot be empty (rows are rejected).\n"
        "- **Invalid data types:** numeric fields must contain numbers (rows are rejected).\n"
        "- **Out-of-range values:** numbers outside the allowed range are rejected.\n"
        "- **Unseen categories:** a category that was not in the training data is accepted with a warning. "
        "The one-hot encoder sets all its dummy columns to 0, so the prediction relies on the other features "
        "(unseen levels of ordinal quality scales become the median level).")
    spec_rows = []
    for name in meta["feature_order"]:
        spec = meta["features"][name]
        allowed = (f"{spec['valid_min']:g} to {spec['valid_max']:g}" if spec["type"] == "numeric"
                   else f"{len(spec['categories'])} known categories")
        spec_rows.append({"feature": name, "type": spec["type"], "allowed values": allowed,
                          "required": name in meta["required_features"]})
    with st.expander("Allowed values of every feature"):
        st.dataframe(pd.DataFrame(spec_rows))
