"""
Universal Predictive Modeling App (Regression & Classification)
------------------------------------------------------------------
Upload ANY tabular dataset (CSV or Excel) — sales records, listings,
customer data, survey results, sensor logs, anything with rows and
columns — and this app will:

  1. Detect whether the data is transactional (many rows per entity,
     e.g. one row per order) and, if so, let you aggregate it up to
     one row per entity first (sum/mean/count/min/max, or a derived
     column like Quantity x Price).
  2. Let you pick ANY column as the prediction target — numeric or
     categorical — and auto-detect whether that means regression or
     classification.
  3. Auto-detect numeric vs categorical features, handle missing
     values, and tame high-cardinality categorical columns so they
     don't blow up one-hot encoding.
  4. Train a model (Random Forest / Gradient Boosting / Linear or
     Logistic Regression) and report the right metrics for the task.
  5. Show feature importances and let you predict on a brand-new row
     via a form, then export predictions.

Run with:
    pip install -r requirements.txt
    streamlit run app.py
"""

import io
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import (
    RandomForestRegressor, GradientBoostingRegressor,
    RandomForestClassifier, GradientBoostingClassifier,
)
from sklearn.metrics import (
    r2_score, mean_absolute_error, mean_squared_error,
    accuracy_score, f1_score, precision_score, recall_score,
    confusion_matrix, classification_report,
)

# --------------------------------------------------------------------------
# Page setup
# --------------------------------------------------------------------------
st.set_page_config(page_title="Universal Predictive Modeling App", page_icon="🔮", layout="wide")

sns.set_theme(style="whitegrid", font_scale=1.0)
plt.rcParams.update({"figure.dpi": 120, "axes.titlesize": 13, "axes.titleweight": "bold"})

st.title("🔮 Universal Predictive Modeling App")
st.caption(
    "Upload any CSV or Excel file. Pick what you want to predict — this app figures "
    "out the rest: aggregation, encoding, model choice, and metrics."
)


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_file(file_bytes: bytes, file_name: str) -> pd.DataFrame:
    name = file_name.lower()
    if name.endswith((".xlsx", ".xls")):
        return pd.read_excel(io.BytesIO(file_bytes))
    return pd.read_csv(io.BytesIO(file_bytes), encoding="utf-8-sig", sep=None, engine="python")


def guess_col(options, keywords, default=None):
    for kw in keywords:
        for c in options:
            if kw in str(c).lower():
                return c
    return default if default is not None else (options[0] if options else None)


def guess_agg(col_name: str) -> str:
    n = col_name.lower()
    if "unitprice" in n or "unit_price" in n or "price" in n or "rate" in n:
        return "Mean"
    if any(k in n for k in ["amount", "spend", "total", "sales", "revenue",
                             "quantity", "qty", "cost", "value"]):
        return "Sum"
    return "Mean"


def show_fig(fig):
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


def fmt_num(x):
    if pd.isna(x):
        return "-"
    if abs(x) >= 1_000_000_000:
        return f"{x/1_000_000_000:.2f}B"
    if abs(x) >= 1_000_000:
        return f"{x/1_000_000:.2f}M"
    if abs(x) >= 1_000:
        return f"{x/1_000:.1f}K"
    return f"{x:,.2f}"


def reduce_cardinality(series: pd.Series, top_n: int = 15) -> pd.Series:
    """Cap a categorical column to its top_n most frequent values + 'Other'."""
    top_vals = series.value_counts().nlargest(top_n).index
    return series.where(series.isin(top_vals), other="Other")


# --------------------------------------------------------------------------
# 1. Upload
# --------------------------------------------------------------------------
uploaded_file = st.sidebar.file_uploader("Upload a dataset (.csv, .xlsx)", type=["csv", "xlsx", "xls"])

if uploaded_file is None:
    st.info("👆 Upload a CSV or Excel file in the sidebar to get started. "
            "Any tabular data works — sales, listings, customers, surveys, logs, etc.")
    st.stop()

raw = load_file(uploaded_file.getvalue(), uploaded_file.name)
st.sidebar.success(f"Loaded {len(raw):,} rows × {raw.shape[1]} columns")

with st.expander("Preview raw data", expanded=False):
    st.dataframe(raw.head(20), use_container_width=True)
    st.dataframe(raw.dtypes.astype(str).rename("dtype"), use_container_width=True)

all_cols = list(raw.columns)
numeric_cols_all = raw.select_dtypes(include=np.number).columns.tolist()

# --------------------------------------------------------------------------
# 2. Optional: collapse transactional data to one row per entity
# --------------------------------------------------------------------------
st.header("1️⃣ Data Shape")

guessed_id = guess_col(all_cols, ["customerid", "customer_id", "customer id", "clientid",
                                   "client_id", "userid", "user_id", "id"], default=None)
is_transactional_default = bool(guessed_id and raw[guessed_id].duplicated().any())

is_transactional = st.checkbox(
    "This data has multiple rows per entity (transactions/orders) and should be "
    "aggregated to one row per entity before modeling",
    value=is_transactional_default,
)

if is_transactional:
    id_col = st.selectbox(
        "Entity ID column (e.g. CustomerID, OrderID owner, UserID)",
        all_cols,
        index=all_cols.index(guessed_id) if guessed_id in all_cols else 0,
    )
    data = raw.copy()

    numeric_cols_all_local = [c for c in numeric_cols_all if c != id_col]

    with st.expander("➕ Create a derived value column (e.g. Quantity × Price)"):
        auto_qty = guess_col(numeric_cols_all_local, ["quantity", "qty"], default=None)
        auto_price = guess_col(numeric_cols_all_local, ["unitprice", "unit_price", "price"], default=None)
        auto_pair = bool(auto_qty and auto_price and auto_qty != auto_price)
        make_derived = st.checkbox("Multiply two columns into a new column", value=auto_pair)
        factor_a = factor_b = derived_name = None
        if make_derived:
            dc1, dc2, dc3 = st.columns(3)
            with dc1:
                factor_a = st.selectbox("First column", numeric_cols_all_local,
                                         index=numeric_cols_all_local.index(auto_qty) if auto_qty in numeric_cols_all_local else 0)
            with dc2:
                factor_b = st.selectbox("Second column", numeric_cols_all_local,
                                         index=numeric_cols_all_local.index(auto_price) if auto_price in numeric_cols_all_local else 0)
            with dc3:
                derived_name = st.text_input("New column name", value="TotalValue")
            data[derived_name] = data[factor_a] * data[factor_b]
            if derived_name not in numeric_cols_all_local:
                numeric_cols_all_local.append(derived_name)

    agg_candidates = numeric_cols_all_local
    default_aggs = []
    for c in agg_candidates:
        if make_derived and c in (factor_a, factor_b) and c != derived_name:
            default_aggs.append("Skip")
        else:
            default_aggs.append(guess_agg(c))
    agg_settings = pd.DataFrame({"Column": agg_candidates, "Aggregation": default_aggs})

    st.write("Choose how each numeric column should be combined per entity:")
    edited = st.data_editor(
        agg_settings,
        column_config={
            "Aggregation": st.column_config.SelectboxColumn(
                options=["Sum", "Mean", "Min", "Max", "Skip"], required=True
            )
        },
        hide_index=True,
        use_container_width=True,
        key="agg_editor",
    )

    agg_map = {"Sum": "sum", "Mean": "mean", "Min": "min", "Max": "max"}
    agg_dict = {row["Column"]: agg_map[row["Aggregation"]]
                for _, row in edited.iterrows() if row["Aggregation"] != "Skip"}

    cat_cols_all = [c for c in all_cols if c not in numeric_cols_all and c != id_col]
    include_cat = st.multiselect(
        "Categorical columns to carry over (most frequent value per entity)",
        options=cat_cols_all,
    )
    for c in include_cat:
        agg_dict[c] = lambda s: s.mode().iloc[0] if not s.mode().empty else s.iloc[0]

    grouped = data.groupby(id_col)
    entity_df = grouped.agg(agg_dict) if agg_dict else pd.DataFrame(index=grouped.size().index)
    entity_df["RecordCount"] = grouped.size()
    entity_df = entity_df.reset_index()
    st.success(f"Aggregated {len(data):,} rows into {len(entity_df):,} entities.")
    df_base = entity_df
else:
    df_base = raw.copy()
    st.caption("Using the file as-is — one row per record.")

with st.expander("Preview modeling table", expanded=False):
    st.dataframe(df_base.head(20), use_container_width=True)

# --------------------------------------------------------------------------
# 3. Target & feature selection
# --------------------------------------------------------------------------
st.header("2️⃣ Choose Target & Features")

base_cols = list(df_base.columns)
target_col = st.selectbox("Column to predict (target)", base_cols)

n_unique_target = df_base[target_col].nunique(dropna=True)
target_is_numeric = pd.api.types.is_numeric_dtype(df_base[target_col])

# Auto-detect problem type, but let the user override
auto_problem_type = "Regression" if (target_is_numeric and n_unique_target > 15) else "Classification"
problem_type = st.radio(
    "Problem type", ["Regression", "Classification"],
    index=0 if auto_problem_type == "Regression" else 1,
    horizontal=True,
    help=f"Auto-detected as **{auto_problem_type}** based on the target column "
         f"({n_unique_target} unique values, {'numeric' if target_is_numeric else 'non-numeric'}).",
)

id_like_cols = [c for c in base_cols if any(k in c.lower() for k in
                ["url", "id", "pid", "title", "description", "address", "date", "name"])
                and c != target_col]
feature_candidates = [c for c in base_cols if c != target_col]
default_features = [c for c in feature_candidates if c not in id_like_cols]

selected_features = st.multiselect(
    "Feature columns", options=feature_candidates, default=default_features,
    help="ID-like, free-text, and date columns are excluded by default.",
)

if not selected_features:
    st.warning("Select at least one feature column to continue.")
    st.stop()

df = df_base[[target_col] + selected_features].copy()
df = df.dropna(subset=[target_col])

if problem_type == "Classification":
    df[target_col] = df[target_col].astype(str)

num_features = df[selected_features].select_dtypes(include=np.number).columns.tolist()
cat_features = [c for c in selected_features if c not in num_features]

st.caption(f"Detected **{len(num_features)} numeric** and **{len(cat_features)} categorical** features.")

# Missing values + high-cardinality control
for c in num_features:
    if df[c].isnull().any():
        df[c] = df[c].fillna(df[c].median())

high_card_cols = [c for c in cat_features if df[c].nunique() > 20]
if high_card_cols:
    st.info(f"Capping high-cardinality columns to top 15 categories + 'Other': {', '.join(high_card_cols)}")
for c in cat_features:
    if df[c].isnull().any():
        df[c] = df[c].fillna("Unknown")
    df[c] = df[c].astype(str)
    if c in high_card_cols:
        df[c] = reduce_cardinality(df[c], top_n=15)

st.success(f"Ready to model **{len(df):,} rows**.")

# --------------------------------------------------------------------------
# 4. EDA
# --------------------------------------------------------------------------
st.header("3️⃣ Explore the Data")
tabs = st.tabs(["📊 Target Distribution", "🔗 Feature vs Target", "🧮 Correlations"])

with tabs[0]:
    fig, ax = plt.subplots(figsize=(7, 4))
    if problem_type == "Regression":
        sns.histplot(df[target_col], bins=40, kde=True, ax=ax, color="steelblue")
    else:
        df[target_col].value_counts().plot(kind="bar", ax=ax, color="steelblue")
    ax.set_title(f"Distribution of {target_col}")
    show_fig(fig)

with tabs[1]:
    all_feats = num_features + cat_features
    if all_feats:
        pick = st.selectbox("Feature to compare against target", all_feats)
        fig, ax = plt.subplots(figsize=(8, 4.5))
        if pick in num_features and problem_type == "Regression":
            sns.scatterplot(x=pick, y=target_col, data=df, alpha=0.5, ax=ax)
        elif pick in num_features:
            sns.boxplot(x=target_col, y=pick, data=df, ax=ax)
            ax.tick_params(axis="x", rotation=45)
        else:
            if problem_type == "Regression":
                agg = df.groupby(pick)[target_col].median().sort_values(ascending=False)
                sns.barplot(x=agg.index, y=agg.values, ax=ax, palette="viridis")
            else:
                sns.countplot(x=pick, hue=target_col, data=df, ax=ax)
            ax.tick_params(axis="x", rotation=45)
        ax.set_title(f"{target_col} vs {pick}")
        plt.tight_layout()
        show_fig(fig)

with tabs[2]:
    numeric_for_corr = num_features + ([target_col] if problem_type == "Regression" else [])
    if len(numeric_for_corr) > 1:
        fig, ax = plt.subplots(figsize=(6, 5))
        sns.heatmap(df[numeric_for_corr].corr(), annot=True, cmap="coolwarm", fmt=".2f", ax=ax)
        show_fig(fig)
    else:
        st.caption("Need at least 2 numeric columns for a correlation heatmap.")

# --------------------------------------------------------------------------
# 5. Model training
# --------------------------------------------------------------------------
st.header("4️⃣ Train a Model")

col_a, col_b, col_c = st.columns(3)
with col_a:
    if problem_type == "Regression":
        model_choice = st.selectbox("Model", ["Random Forest", "Gradient Boosting", "Linear Regression"])
    else:
        model_choice = st.selectbox("Model", ["Random Forest", "Gradient Boosting", "Logistic Regression"])
with col_b:
    log_target = False
    if problem_type == "Regression":
        skew = df[target_col].skew()
        log_target = st.checkbox("Log-transform target (recommended for skewed values)",
                                  value=bool(skew > 1))
with col_c:
    test_size = st.slider("Test set size", 0.1, 0.4, 0.2, 0.05)

X = df[selected_features]
if problem_type == "Regression":
    y = np.log1p(df[target_col]) if log_target else df[target_col]
    stratify = None
else:
    y = df[target_col]
    vc = y.value_counts()
    stratify = y if vc.min() >= 2 else None

X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
    X, y, df.index, test_size=test_size, random_state=42, stratify=stratify
)

preprocessor = ColumnTransformer(
    transformers=[
        ("num", "passthrough", num_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_features),
    ]
)

if problem_type == "Regression":
    reg = {"Random Forest": RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1),
           "Gradient Boosting": GradientBoostingRegressor(random_state=42),
           "Linear Regression": LinearRegression()}[model_choice]
else:
    reg = {"Random Forest": RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1),
           "Gradient Boosting": GradientBoostingClassifier(random_state=42),
           "Logistic Regression": LogisticRegression(max_iter=1000)}[model_choice]

pipe = Pipeline(steps=[("prep", preprocessor), ("model", reg)])

with st.spinner("Training model..."):
    pipe.fit(X_train, y_train)
    pred_test = pipe.predict(X_test)

if problem_type == "Regression":
    pred_test_actual = np.expm1(pred_test) if log_target else pred_test
    y_test_actual = np.expm1(y_test) if log_target else y_test

    r2 = r2_score(y_test_actual, pred_test_actual)
    mae = mean_absolute_error(y_test_actual, pred_test_actual)
    rmse = np.sqrt(mean_squared_error(y_test_actual, pred_test_actual))

    m1, m2, m3 = st.columns(3)
    m1.metric("R² (test set)", f"{r2:.3f}")
    m2.metric("MAE", fmt_num(mae))
    m3.metric("RMSE", fmt_num(rmse))

    c1, c2 = st.columns(2)
    with c1:
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.scatter(y_test_actual, pred_test_actual, alpha=0.4, color="steelblue")
        lims = [min(np.min(y_test_actual), np.min(pred_test_actual)),
                max(np.max(y_test_actual), np.max(pred_test_actual))]
        ax.plot(lims, lims, "r--", linewidth=1.5)
        ax.set_xlabel(f"Actual {target_col}")
        ax.set_ylabel(f"Predicted {target_col}")
        ax.set_title("Predicted vs Actual")
        show_fig(fig)
else:
    pred_test_actual = pred_test
    y_test_actual = y_test
    acc = accuracy_score(y_test_actual, pred_test_actual)
    f1 = f1_score(y_test_actual, pred_test_actual, average="weighted")
    prec = precision_score(y_test_actual, pred_test_actual, average="weighted", zero_division=0)
    rec = recall_score(y_test_actual, pred_test_actual, average="weighted", zero_division=0)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Accuracy", f"{acc:.3f}")
    m2.metric("F1 (weighted)", f"{f1:.3f}")
    m3.metric("Precision", f"{prec:.3f}")
    m4.metric("Recall", f"{rec:.3f}")

    c1, c2 = st.columns(2)
    with c1:
        labels = sorted(y.unique().tolist())
        cm = confusion_matrix(y_test_actual, pred_test_actual, labels=labels)
        fig, ax = plt.subplots(figsize=(6, 5))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels, ax=ax)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title("Confusion Matrix")
        show_fig(fig)
    with st.expander("Full classification report"):
        st.text(classification_report(y_test_actual, pred_test_actual, zero_division=0))

with c2:
    try:
        feature_names = pipe.named_steps["prep"].get_feature_names_out()
        importances = None
        model_obj = pipe.named_steps["model"]
        if hasattr(model_obj, "feature_importances_"):
            importances = model_obj.feature_importances_
        elif hasattr(model_obj, "coef_"):
            coef = model_obj.coef_
            importances = np.abs(coef).mean(axis=0) if coef.ndim > 1 else np.abs(coef)
        if importances is not None:
            imp_df = pd.DataFrame({"Feature": feature_names, "Importance": importances})
            imp_df = imp_df.sort_values("Importance", ascending=False).head(15)
            fig, ax = plt.subplots(figsize=(6, 5))
            sns.barplot(x="Importance", y="Feature", data=imp_df, palette="viridis", ax=ax)
            ax.set_title("Top Feature Importances")
            plt.tight_layout()
            show_fig(fig)
    except Exception:
        st.caption("Feature importance not available for this model configuration.")

# --------------------------------------------------------------------------
# 6. Predict a new record
# --------------------------------------------------------------------------
st.header("5️⃣ Predict on a New Record")

with st.form("predict_form"):
    st.write("Enter values for a new record:")
    inputs = {}
    n_cols = 3
    cols = st.columns(n_cols)
    for i, c in enumerate(selected_features):
        with cols[i % n_cols]:
            if c in num_features:
                inputs[c] = st.number_input(c, value=float(df[c].median()))
            else:
                options = sorted(df[c].unique().tolist())
                inputs[c] = st.selectbox(c, options)
    submitted = st.form_submit_button("Predict")

if submitted:
    new_row = pd.DataFrame([inputs])[selected_features]
    pred = pipe.predict(new_row)[0]
    if problem_type == "Regression":
        pred_actual = np.expm1(pred) if log_target else pred
        st.success(f"Predicted {target_col}: **{fmt_num(pred_actual)}** ({pred_actual:,.2f})")
    else:
        st.success(f"Predicted {target_col}: **{pred}**")
        if hasattr(pipe.named_steps["model"], "predict_proba"):
            proba = pipe.predict_proba(new_row)[0]
            classes = pipe.named_steps["model"].classes_
            proba_df = pd.DataFrame({"Class": classes, "Probability": proba}).sort_values(
                "Probability", ascending=False)
            st.dataframe(proba_df, hide_index=True, use_container_width=True)

# --------------------------------------------------------------------------
# 7. Export
# --------------------------------------------------------------------------
st.header("6️⃣ Download Test-Set Predictions")
export_df = df.loc[idx_test, selected_features + [target_col]].copy()
export_df["Predicted"] = pred_test_actual
csv_bytes = export_df.to_csv(index=False).encode("utf-8")
st.download_button("⬇️ Download predictions (CSV)", data=csv_bytes,
                    file_name="predictions.csv", mime="text/csv")
st.dataframe(export_df.head(50), use_container_width=True)
