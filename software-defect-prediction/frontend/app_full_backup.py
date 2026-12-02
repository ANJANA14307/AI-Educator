from pathlib import Path
import os

import pandas as pd
import plotly.express as px
import streamlit as st
from dotenv import load_dotenv


# --------------------------------------------------
# 1. PROJECT CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_PATH = PROJECT_ROOT / "data" / "processed" / "apachejit_processed.csv"
RAW_PATH = PROJECT_ROOT / "data" / "raw" / "apachejit_train.csv"

# Load environment variables from the project-root .env file.
load_dotenv(PROJECT_ROOT.parent / ".env")

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")

FEATURE_COLUMNS = [
    "la", "ld", "nf", "nd", "ns", "ent",
    "ndev", "age", "nuc", "aexp", "arexp", "asexp"
]

FEATURE_NAMES = {
    "la": "Lines added", "ld": "Lines deleted", "nf": "Files changed",
    "nd": "Directories changed", "ns": "Subsystems changed",
    "ent": "Change entropy", "ndev": "Developers", "age": "Age",
    "nuc": "Unique changes", "aexp": "Author experience",
    "arexp": "Recent experience", "asexp": "Subsystem experience",
}

DEVELOPERS = ["Arun Meyyappan P L", "Anjana S"]
DEVELOPER_CLASS = "III CSE"

# Blue = clean, red = defective (also readable with colour-blindness).
STATUS_COLORS = {"Non-defective": "#2563EB", "Defective": "#DC2626"}

st.set_page_config(
    page_title="DefectGuard | Software Intelligence",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# --------------------------------------------------
# 2. UI STYLING
# --------------------------------------------------

st.markdown("""
<style>
    .stApp { background: #F5F7FB; color: #0F172A; }
    header[data-testid="stHeader"] { background: transparent; }
    .block-container { padding-top: 2.5rem; max-width: 1280px; }
    .stApp h3 { color: #0F172A; font-size: 1.2rem; font-weight: 700; }

    section[data-testid="stSidebar"] { background: #0B1220; }
    section[data-testid="stSidebar"] :is(h1, h2, h3, p, label, span) { color: #F1F5F9; }
    section[data-testid="stSidebar"] [data-testid="stRadio"] label {
        width: 100%; padding: 10px 12px; border-radius: 10px; margin-bottom: 2px;
    }
    section[data-testid="stSidebar"] [data-testid="stRadio"] label:hover { background: #1E293B; }
    section[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) { background: #1D4ED8; }
    section[data-testid="stSidebar"] hr { border-color: #1E293B; }

    .hero {
        background: linear-gradient(120deg, #0B1220 0%, #1E3A8A 60%, #4338CA 100%);
        border-radius: 18px; padding: 30px 34px; margin-bottom: 22px;
    }
    .hero .eyebrow { color: #A5F3FC; font-size: 12px; font-weight: 700; letter-spacing: .14em; }
    .hero .title { color: #FFFFFF; font-size: 34px; font-weight: 800; line-height: 1.2; margin: 6px 0; }
    .hero .subtitle { color: #E0E7FF; font-size: 15px; }

    div[data-testid="stMetric"] {
        background: #FFFFFF; border: 1px solid #D8DFEA; border-top: 4px solid #4338CA;
        padding: 18px; border-radius: 14px; box-shadow: 0 4px 14px rgba(15,23,42,.06);
    }
    div[data-testid="stMetricLabel"] p { color: #475569; font-weight: 600; }
    div[data-testid="stMetricValue"] { color: #0F172A; font-weight: 800; }

    div[data-testid="stForm"] {
        background: #FFFFFF; padding: 24px; border-radius: 16px; border: 1px solid #D8DFEA;
    }

    .card {
        background: #FFFFFF; border: 1px solid #D8DFEA; border-radius: 14px;
        padding: 20px; height: 100%; margin-bottom: 8px;
    }
    .card b { color: #0F172A; font-size: 16px; display: block; margin-bottom: 4px; }
    .card span { color: #475569; font-size: 14px; }

    .dev-side {
        background: #131C2F; border: 1px solid #2B3A55; border-radius: 12px; padding: 14px;
    }
    .dev-side div { color: #F8FAFC; font-weight: 600; font-size: 14px; line-height: 1.8; }
    .dev-side small { color: #A5F3FC; font-weight: 700; letter-spacing: .08em; }

    .dev-card { display: flex; align-items: center; gap: 14px; }
    .avatar {
        width: 52px; height: 52px; border-radius: 50%; flex: none;
        display: flex; align-items: center; justify-content: center;
        background: #4338CA; color: #FFFFFF; font-weight: 800; font-size: 18px;
    }
    .footer { text-align: center; color: #475569; font-size: 13px; }
    .footer strong { color: #0F172A; }
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# 3. DATA LOADING
# --------------------------------------------------

@st.cache_data
def load_data():
    if PROCESSED_PATH.exists():
        df = pd.read_csv(PROCESSED_PATH)
        source = "Processed"

    elif RAW_PATH.exists():
        df = pd.read_csv(RAW_PATH)
        source = "Raw"

    else:
        raise FileNotFoundError(
            "ApacheJIT dataset not found. "
            "Place the dataset inside data/raw/ or run preprocessing."
        )

    if "buggy" not in df.columns:
        raise ValueError("Required target column 'buggy' is missing.")

    # Normalize target labels to 0 and 1.
    if df["buggy"].dtype == bool:
        df["buggy"] = df["buggy"].astype(int)
    else:
        df["buggy"] = (
            df["buggy"]
            .astype(str)
            .str.strip()
            .str.lower()
            .map({
                "true": 1,
                "false": 0,
                "1": 1,
                "0": 0
            })
        )

    if df["buggy"].isna().any():
        raise ValueError(
            "The target column contains missing or unsupported labels."
        )

    return df, source


@st.cache_data
def load_reference():
    """Unscaled data used to compare a commit against history."""
    return pd.read_csv(RAW_PATH) if RAW_PATH.exists() else None


def white_chart(fig, height=400):
    fig.update_layout(
        height=height,
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(color="#0F172A", size=13),
        margin=dict(t=50, b=30, l=20, r=20),
        legend_title_text="",
    )
    fig.update_xaxes(automargin=True)
    fig.update_yaxes(automargin=True)
    fig.update_layout(margin=dict(l=80, b=70))
    st.plotly_chart(fig, width="stretch", theme=None)


try:
    df, source = load_data()

except Exception as exc:
    st.error(f"Dataset loading error: {exc}")
    st.stop()


available_features = [
    col for col in FEATURE_COLUMNS if col in df.columns
]

missing_features = [
    col for col in FEATURE_COLUMNS if col not in df.columns
]

target_counts = df["buggy"].value_counts().reindex(
    [0, 1], fill_value=0
)

defective_count = int(target_counts[1])
non_defective_count = int(target_counts[0])

defective_percentage = (
    defective_count / len(df) * 100 if len(df) else 0
)


# --------------------------------------------------
# 4. SIDEBAR NAVIGATION
# --------------------------------------------------

with st.sidebar:

    st.markdown("# 🛡️ DefectGuard")
    st.caption("SOFTWARE QUALITY INTELLIGENCE")

    st.divider()

    st.markdown("### WORKSPACE")

    page = st.radio(
        "Navigation",
        [
            "Overview",
            "Defect Prediction",
            "Dataset Explorer",
            "Model Insights"
        ],
        label_visibility="collapsed"
    )

    st.divider()

    st.markdown("### DATA SOURCE")

    st.markdown(f"**ApacheJIT**  \n{len(df):,} records · {source.lower()} file")

    st.divider()

    st.markdown("### DEVELOPED BY")

    st.markdown(
        '<div class="dev-side">'
        + "".join(f"<div>{name}</div>" for name in DEVELOPERS)
        + f"<small>{DEVELOPER_CLASS}</small></div>",
        unsafe_allow_html=True
    )


# --------------------------------------------------
# 5. REUSABLE PAGE HEADER
# --------------------------------------------------

def page_header(title, description):
    st.markdown(
        f'<div class="hero"><div class="eyebrow">DEFECTGUARD · SOFTWARE QUALITY INTELLIGENCE</div>'
        f'<div class="title">{title}</div>'
        f'<div class="subtitle">{description}</div></div>',
        unsafe_allow_html=True
    )


def card(column, title, text):
    column.markdown(
        f'<div class="card"><b>{title}</b><span>{text}</span></div>',
        unsafe_allow_html=True
    )


# --------------------------------------------------
# 6. OVERVIEW PAGE
# --------------------------------------------------

if page == "Overview":

    page_header(
        "Overview",
        "Monitor software quality, commit statistics and defect patterns."
    )

    st.markdown("### Dataset Summary")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Commits", f"{len(df):,}")
    col2.metric("Defective Commits", f"{defective_count:,}")
    col3.metric("Defect Rate", f"{defective_percentage:.2f}%")
    col4.metric("Change Features", len(available_features))

    st.divider()

    left, right = st.columns([1.4, 1])

    with left:

        st.markdown("### Defect Distribution")

        distribution = pd.DataFrame({
            "Commit Type": [
                "Non-defective",
                "Defective"
            ],
            "Count": [
                non_defective_count,
                defective_count
            ]
        })

        fig = px.pie(
            distribution,
            names="Commit Type",
            values="Count",
            hole=0.65,
            color="Commit Type",
            color_discrete_map=STATUS_COLORS
        )
        fig.update_traces(textfont=dict(color="#FFFFFF", size=14))

        white_chart(fig)

    with right:

        st.markdown("### Dataset Health")

        st.metric(
            "Missing Values",
            f"{int(df.isna().sum().sum()):,}"
        )

        st.metric(
            "Duplicate Rows",
            f"{int(df.duplicated().sum()):,}"
        )

        st.metric("Dataset Columns", len(df.columns))

        if missing_features:
            st.warning(
                f"Some expected features are missing: {missing_features}"
            )
        else:
            st.success("All 12 expected change features are available.")

    st.divider()

    if available_features and defective_count and non_defective_count:

        st.markdown("### What Differs in Defective Commits")

        means = df.groupby("buggy")[available_features].median()
        base = means.loc[0].abs()
        change = ((means.loc[1] - means.loc[0]) / base.where(base > 0) * 100).dropna()

        if change.empty:
            st.info("Medians cannot be compared for this dataset.")
        else:
            change = change.sort_values()
            gap = pd.DataFrame({
                "Feature": [FEATURE_NAMES[c] for c in change.index],
                "Difference (%)": change.values,
                "Direction": ["Higher in defective" if v >= 0 else "Lower in defective"
                              for v in change.values],
            })
            fig = px.bar(
                gap, x="Difference (%)", y="Feature", orientation="h",
                color="Direction",
                color_discrete_map={"Higher in defective": "#DC2626",
                                    "Lower in defective": "#2563EB"},
                category_orders={"Feature": gap["Feature"].tolist()[::-1]},
            )
            white_chart(fig, 440)
            st.caption(
                "Median of defective commits relative to non-defective commits. "
                "Features with a zero median are left out. This is a description "
                "of the data, not model feature importance."
            )

    st.markdown("### Platform Modules")

    col1, col2, col3 = st.columns(3)

    card(col1, "🔎 Dataset Explorer",
         "Explore distributions, correlations and data quality.")
    card(col2, "🎯 Defect Prediction",
         "Compare commit metrics with history and prepare model input.")
    card(col3, "📊 Model Insights",
         "Model evaluation and explainability, after model integration.")

    st.markdown("### Development Team")

    for column, name in zip(st.columns(len(DEVELOPERS)), DEVELOPERS):
        initials = "".join(part[0] for part in name.split()[:2])
        column.markdown(
            f'<div class="card dev-card"><div class="avatar">{initials}</div>'
            f'<div><b>{name}</b><span>Developer · {DEVELOPER_CLASS}</span></div></div>',
            unsafe_allow_html=True
        )


# --------------------------------------------------
# 7. DEFECT PREDICTION PAGE
# --------------------------------------------------

elif page == "Defect Prediction":

    page_header(
        "Defect Prediction",
        "Submit software commit metrics for defect risk analysis."
    )

    st.info(
        "The prediction interface is being prepared. "
        "The trained ML model and FastAPI endpoint have not been "
        "connected yet. No predictions are generated at this stage."
    )

    if missing_features:

        st.error(
            f"Cannot prepare the input form. Missing features: "
            f"{missing_features}"
        )

    else:

        st.markdown("### Commit Metrics")

        st.write(
            "Enter the 12 change metrics used by the ApacheJIT model."
        )

        with st.form("prediction_form"):

            col1, col2, col3 = st.columns(3)

            values = {}

            with col1:
                values["la"] = st.number_input(
                    "Lines Added (la)", min_value=0, value=10
                )
                values["ld"] = st.number_input(
                    "Lines Deleted (ld)", min_value=0, value=5
                )
                values["nf"] = st.number_input(
                    "Files Changed (nf)", min_value=0, value=2
                )
                values["nd"] = st.number_input(
                    "Directories Changed (nd)", min_value=0, value=1
                )

            with col2:
                values["ns"] = st.number_input(
                    "Subsystems Changed (ns)", min_value=0, value=1
                )
                values["ent"] = st.number_input(
                    "Change Entropy (ent)", min_value=0.0, value=0.5
                )
                values["ndev"] = st.number_input(
                    "Number of Developers (ndev)",
                    min_value=0.0,
                    value=1.0
                )
                values["age"] = st.number_input(
                    "Commit Age (age)", min_value=0.0, value=10.0
                )

            with col3:
                values["nuc"] = st.number_input(
                    "Unique Changes (nuc)", min_value=0.0, value=1.0
                )
                values["aexp"] = st.number_input(
                    "Author Experience (aexp)", min_value=0, value=10
                )
                values["arexp"] = st.number_input(
                    "Recent Author Experience (arexp)",
                    min_value=0.0,
                    value=5.0
                )
                values["asexp"] = st.number_input(
                    "Author Subsystem Experience (asexp)",
                    min_value=0.0,
                    value=5.0
                )

            submitted = st.form_submit_button(
                "Analyse Commit",
                type="primary",
                width="stretch"
            )

        if submitted:
            st.session_state["pending_prediction_input"] = values

            st.success(
                "Input captured. The comparison below is based on historical "
                "data and is not a defect prediction."
            )

            reference = load_reference()

            if reference is None or not set(FEATURE_COLUMNS) <= set(reference.columns):
                st.warning(
                    "Historical comparison needs the raw dataset in data/raw/, "
                    "because processed values may be scaled."
                )
            else:
                st.markdown("### How This Commit Compares")

                rows = []
                for col in FEATURE_COLUMNS:
                    history = reference[col].dropna()
                    rows.append({
                        "Feature": FEATURE_NAMES[col],
                        "Your value": float(values[col]),
                        "Historical median": float(history.median()),
                        "Percentile": float((history <= values[col]).mean() * 100),
                    })

                st.dataframe(
                    pd.DataFrame(rows),
                    hide_index=True,
                    height=458,
                    width="stretch",
                    column_config={
                        "Percentile": st.column_config.ProgressColumn(
                            "Percentile", min_value=0, max_value=100, format="%.0f"
                        )
                    }
                )
                st.caption(
                    "Percentile = share of historical commits at or below your value. "
                    "A high percentile means unusual, not necessarily risky."
                )

            with st.expander("Model input (JSON)"):
                st.json(values)


# --------------------------------------------------
# 8. DATASET EXPLORER PAGE
# --------------------------------------------------

elif page == "Dataset Explorer":

    page_header(
        "Dataset Explorer",
        "Explore ApacheJIT commit-level data and investigate patterns."
    )

    st.markdown("### Dataset Information")

    col1, col2, col3 = st.columns(3)

    col1.metric("Records", f"{len(df):,}")
    col2.metric("Features", len(available_features))
    col3.metric("Missing Values", int(df.isna().sum().sum()))

    with st.expander("View dataset preview"):

        st.dataframe(
            df.head(20),
            width="stretch"
        )

    st.divider()

    st.markdown("### Target Distribution")

    distribution = pd.DataFrame({
        "Label": [
            "Non-defective",
            "Defective"
        ],
        "Count": [
            non_defective_count,
            defective_count
        ]
    })

    fig = px.bar(
        distribution,
        x="Label",
        y="Count",
        color="Label",
        text="Count",
        color_discrete_map=STATUS_COLORS
    )
    fig.update_traces(texttemplate="%{text:,}", textposition="outside", cliponaxis=False)

    white_chart(fig)

    st.divider()

    st.markdown("### Missing Value Analysis")

    missing = (
        df.isna().sum()
        .rename_axis("Column")
        .reset_index(name="Missing Count")
    )

    missing = missing[missing["Missing Count"] > 0]

    if missing.empty:
        st.success("No missing values found.")
    else:
        st.dataframe(missing, width="stretch")

        fig = px.bar(
            missing,
            x="Column",
            y="Missing Count"
        )

        white_chart(fig)

    st.divider()

    st.markdown("### Feature Distribution")

    if available_features:

        selected_feature = st.selectbox(
            "Select a feature",
            available_features
        )

        chart_type = st.radio(
            "Visualization",
            ["Histogram", "Box Plot"],
            horizontal=True
        )

        log_scale = st.toggle(
            "Log scale (helps with skewed features)", value=False
        )

        plot_df = df.copy()
        plot_df["Defect Status"] = plot_df["buggy"].map({
            0: "Non-defective",
            1: "Defective"
        })

        if chart_type == "Histogram":

            fig = px.histogram(
                plot_df,
                x=selected_feature,
                color="Defect Status",
                barmode="overlay",
                opacity=0.65,
                nbins=60,
                log_y=log_scale,
                color_discrete_map=STATUS_COLORS,
                title=f"Distribution of {selected_feature}"
            )

        else:

            fig = px.box(
                plot_df,
                x="Defect Status",
                y=selected_feature,
                color="Defect Status",
                color_discrete_map=STATUS_COLORS,
                log_y=log_scale,
                title=f"{selected_feature} by defect status"
            )

        white_chart(fig, 450)

    st.divider()

    st.markdown("### Feature Correlation")

    correlation = df[available_features + ["buggy"]].corr(
        numeric_only=True
    )

    if not correlation.empty:

        fig = px.imshow(
            correlation,
            text_auto=".2f",
            aspect="auto",
            color_continuous_scale="RdBu_r",
            zmin=-1,
            zmax=1,
            title="Feature Correlation Heatmap"
        )

        white_chart(fig, 600)

    st.divider()

    st.markdown("### Dataset Limitations")

    st.markdown("""
    - ApacheJIT contains historical commit-level observations.
    - Results may not generalize to every software repository.
    - Commit identifiers and project/time metadata should not be used
      as predictive features.
    - Correlation does not establish causation.
    - Chronological evaluation is important to avoid data leakage.
    """)


# --------------------------------------------------
# 9. MODEL INSIGHTS PAGE
# --------------------------------------------------

elif page == "Model Insights":

    page_header(
        "Model Insights",
        "Understand the performance and behaviour of the trained model."
    )

    METRICS_PATH = PROJECT_ROOT / "reports" / "evaluation_metrics.json"
    SHAP_PATH = PROJECT_ROOT / "reports" / "shap_feature_importance.csv"

    metrics = None
    if METRICS_PATH.exists():
        import json
        metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))

    if metrics is None:
        st.warning(
            "No evaluation metrics found. Run `src/evaluate.py` to "
            "generate the model evaluation report."
        )
    else:
        st.success(
            f"Showing validation results for **{metrics['model']}** "
            f"(cutoff {metrics['cutoff_date']})."
        )

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Accuracy", f"{metrics['accuracy']:.4f}")
        col2.metric("Precision", f"{metrics['precision']:.4f}")
        col3.metric("Recall", f"{metrics['recall']:.4f}")
        col4.metric("F1 Score", f"{metrics['f1']:.4f}")

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("ROC-AUC", f"{metrics['roc_auc']:.4f}")
        col2.metric("PR-AUC", f"{metrics['pr_auc']:.4f}")
        col3.metric("Balanced Accuracy", f"{metrics['balanced_accuracy']:.4f}")
        col4.metric("Matthews Correlation", f"{metrics['mcc']:.4f}")

        st.divider()

        left, right = st.columns([1, 1.4])

        with left:
            st.markdown("### Confusion Matrix")

            cm = metrics["confusion_matrix"]
            cm_df = pd.DataFrame(
                cm,
                index=["Actual Non-defective", "Actual Defective"],
                columns=["Predicted Non-defective", "Predicted Defective"],
            )

            fig = px.imshow(
                cm_df,
                text_auto=True,
                color_continuous_scale="Blues",
                aspect="auto",
            )
            fig.update_layout(
                margin=dict(t=20, b=20, l=10, r=10),
                coloraxis_showscale=False,
            )
            st.plotly_chart(fig, use_container_width=True)

        with right:
            st.markdown("### SHAP Feature Importance")

            if SHAP_PATH.exists():
                shap_df = pd.read_csv(SHAP_PATH).sort_values(
                    "mean_absolute_shap", ascending=True
                )

                fig = px.bar(
                    shap_df,
                    x="mean_absolute_shap",
                    y="feature",
                    orientation="h",
                    color="mean_absolute_shap",
                    color_continuous_scale="Greens",
                    title="Mean absolute SHAP value by feature",
                )
                fig.update_layout(
                    margin=dict(t=40, b=20, l=10, r=10),
                    coloraxis_showscale=False,
                )
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("Run `src/evaluate.py` to generate SHAP importances.")

        st.divider()

        st.markdown("### Validation Setup")

        col1, col2, col3 = st.columns(3)
        col1.metric("Training Rows", f"{metrics['training_rows']:,}")
        col2.metric("Validation Rows", f"{metrics['validation_rows']:,}")
        col3.metric("Threshold", f"{metrics['threshold']}")

        st.caption(
            "Chronological holdout. The date and commit ID were used only "
            "for the temporal split, not as model inputs. These are "
            "historical validation results, not official future-test results."
        )


# --------------------------------------------------
# 10. FOOTER
# --------------------------------------------------

st.divider()

st.markdown(
    '<div class="footer">DefectGuard · Software Defect Prediction System · ApacheJIT Dataset<br>'
    f'Developed by <strong>{" and ".join(DEVELOPERS)}</strong> ({DEVELOPER_CLASS})</div>',
    unsafe_allow_html=True
)