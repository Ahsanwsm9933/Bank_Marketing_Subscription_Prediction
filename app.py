from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st


# ---------------------------------------------------------
# 1. PROJECT PATHS AND PAGE SETTINGS
# ---------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "bank-full.csv"
MODEL_PATH = BASE_DIR / "models" / "bank_marketing_best_model.joblib"
REPORTS_DIR = BASE_DIR / "reports"

st.set_page_config(
    page_title="Bank Marketing AI",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------
# 2. DARK TEAL DESIGN
# ---------------------------------------------------------
st.markdown(
    """
    <style>
    .stApp {
        background: #08131c;
        color: #e8f1f5;
    }
    [data-testid="stHeader"] {
        background: rgba(8, 19, 28, 0.96);
    }
    [data-testid="stSidebar"] {
        background: #0d1b26;
        border-right: 1px solid #203746;
    }
    [data-testid="stSidebar"] * {
        color: #e8f1f5;
    }
    .block-container {
        max-width: 1500px;
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
    }
    h1, h2, h3 {
        color: #f5fbff !important;
    }
    p, label, .stMarkdown {
        color: #c4d4df;
    }
    .hero {
        background: linear-gradient(115deg, #102c3b, #064e4b);
        border: 1px solid #176b68;
        border-radius: 18px;
        padding: 25px 30px;
        margin-bottom: 22px;
    }
    .hero h1 {
        color: #ffffff !important;
        margin: 0 0 7px 0;
        font-size: 2rem;
    }
    .hero p {
        color: #cce8e8;
        margin: 0;
        font-size: 1rem;
    }
    div[data-testid="stMetric"] {
        background: #102331;
        border: 1px solid #244354;
        border-radius: 14px;
        padding: 15px 17px;
    }
    div[data-testid="stMetricLabel"] {
        color: #a9c0cc !important;
    }
    div[data-testid="stMetricValue"] {
        color: #f4fbff !important;
    }
    .section-card {
        background: #102331;
        border: 1px solid #244354;
        border-radius: 13px;
        padding: 14px 17px;
        margin: 10px 0 14px 0;
    }
    .section-title {
        color: #f4fbff;
        font-weight: 700;
        font-size: 1.05rem;
    }
    .section-help {
        color: #9db4c2;
        font-size: .88rem;
        margin-top: 3px;
    }
    div[data-baseweb="select"] > div,
    div[data-baseweb="input"] > div {
        background: #142b3a !important;
        border: 1px solid #365366 !important;
        border-radius: 9px !important;
    }
    div[data-baseweb="select"] *,
    div[data-baseweb="input"] input {
        color: #f2f8fb !important;
    }
    .stButton > button,
    .stFormSubmitButton > button {
        background: #0d9488 !important;
        color: white !important;
        border: 0 !important;
        border-radius: 9px !important;
        min-height: 43px;
        font-weight: 700;
    }
    .stButton > button:hover,
    .stFormSubmitButton > button:hover {
        background: #14b8a6 !important;
        color: #062a2a !important;
    }
    hr {
        border-color: #244354 !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------
# 3. LOAD DATA AND TRAINED MODEL
# ---------------------------------------------------------
@st.cache_data
def load_dataset():
    """Read the local CSV. sep=None detects comma or semicolon files."""
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset file not found: {DATA_PATH}")

    data = pd.read_csv(DATA_PATH, sep=None, engine="python")
    data.columns = data.columns.astype(str).str.strip()

    # Remove accidental whitespace around text values.
    for column in data.select_dtypes(include="object").columns:
        data[column] = data[column].str.strip()

    if "y" not in data.columns:
        raise ValueError(
            "Target column 'y' was not found. Check that data/bank-full.csv "
            "is the original Bank Marketing CSV."
        )
    return data


@st.cache_resource
def load_model_bundle():
    """Load the model pipeline saved by the notebook."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")
    return joblib.load(MODEL_PATH)


def read_report(filename):
    """Read an evaluation report if it exists."""
    path = REPORTS_DIR / filename
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


try:
    df = load_dataset()
    model_bundle = load_model_bundle()
except Exception as error:
    st.error("The project could not load one of its required files.")
    st.exception(error)
    st.stop()


model = model_bundle["model"]
model_name = model_bundle.get("model_name", "Saved ML Model")
threshold = float(model_bundle.get("threshold", 0.25))
feature_columns = model_bundle.get(
    "feature_columns",
    [
        "age", "job", "marital", "education", "default", "balance",
        "housing", "loan", "contact", "day", "month", "campaign",
        "pdays", "previous", "poutcome",
    ],
)
target_mapping = model_bundle.get("target_mapping", {"no": 0, "yes": 1})
positive_class = target_mapping.get("yes", 1)
model_classes = list(getattr(model, "classes_", [0, 1]))

if positive_class not in model_classes:
    st.error("The saved model does not contain the expected positive class 'yes'.")
    st.stop()

positive_index = model_classes.index(positive_class)


# ---------------------------------------------------------
# 4. COMMON PAGE HEADER
# ---------------------------------------------------------
def page_header(title, subtitle):
    st.markdown(
        f"""
        <div class="hero">
            <h1>{title}</h1>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------
# 5. SIDEBAR NAVIGATION
# ---------------------------------------------------------
st.sidebar.markdown("## 🏦 Bank Marketing AI")
st.sidebar.caption("Subscription Prediction System")

page = st.sidebar.radio(
    "MAIN MENU",
    [
        "Overview",
        "Predict a Customer",
        "Model Performance",
        "Explore Dataset",
        "Project Details",
    ],
)

st.sidebar.divider()
st.sidebar.markdown("**Current model**")
st.sidebar.success(model_name)
st.sidebar.caption(f"Decision threshold: {threshold:.2f}")
st.sidebar.caption("Academic machine learning project")


# ---------------------------------------------------------
# 6. OVERVIEW DASHBOARD
# ---------------------------------------------------------
if page == "Overview":
    page_header(
        "Bank Marketing Dashboard",
        "Estimate whether a customer may subscribe to a bank term deposit.",
    )

    total_customers = len(df)
    subscribed = int(
        df["y"].astype(str).str.lower().eq("yes").sum()
    )
    not_subscribed = int(
        df["y"].astype(str).str.lower().eq("no").sum()
    )
    subscription_rate = (
        subscribed / total_customers * 100 if total_customers else 0
    )

    metric1, metric2, metric3, metric4 = st.columns(4)
    metric1.metric("Total Customers", f"{total_customers:,}")
    metric2.metric("Subscribed", f"{subscribed:,}")
    metric3.metric("Not Subscribed", f"{not_subscribed:,}")
    metric4.metric("Subscription Rate", f"{subscription_rate:.2f}%")

    left, right = st.columns(2)

    with left:
        st.subheader("Subscription Outcome")
        outcome_data = pd.DataFrame(
            {
                "Outcome": ["Subscribed", "Not Subscribed"],
                "Customers": [subscribed, not_subscribed],
            }
        )
        fig = px.pie(
            outcome_data,
            names="Outcome",
            values="Customers",
            hole=0.62,
            color="Outcome",
            color_discrete_map={
                "Subscribed": "#19c79a",
                "Not Subscribed": "#0e7776",
            },
        )
        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            margin=dict(t=15, b=15, l=10, r=10),
            legend_title_text="",
        )
        st.plotly_chart(fig, use_container_width=True)

    with right:
        st.subheader("Customers by Job Category")
        job_data = (
            df["job"].value_counts().rename_axis("Job").reset_index(name="Customers")
        )
        fig = px.bar(
            job_data.sort_values("Customers"),
            x="Customers",
            y="Job",
            orientation="h",
            color_discrete_sequence=["#19c79a"],
        )
        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            margin=dict(t=15, b=15, l=10, r=10),
            yaxis_title="",
        )
        st.plotly_chart(fig, use_container_width=True)

    st.markdown(
        """
        <div class="section-card">
            <div class="section-title">Important modeling note</div>
            <div class="section-help">
                Call duration is excluded from the prediction because it is only
                known after the call. Using it for a pre-call prediction would
                introduce data leakage.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------
# 7. CUSTOMER PREDICTION FORM
# ---------------------------------------------------------
elif page == "Predict a Customer":
    page_header(
        "Predict Customer Subscription",
        "Enter the customer's details. Each field has a clear label and help text.",
    )

    st.info(
        "Choose the option that best matches the customer's information. "
        "The result is a model estimate, not a guarantee."
    )

    jobs = sorted(df["job"].dropna().astype(str).unique().tolist())
    marital_options = sorted(df["marital"].dropna().astype(str).unique().tolist())
    education_options = sorted(df["education"].dropna().astype(str).unique().tolist())
    contact_options = sorted(df["contact"].dropna().astype(str).unique().tolist())
    outcome_options = sorted(df["poutcome"].dropna().astype(str).unique().tolist())
    months = [
        "jan", "feb", "mar", "apr", "may", "jun",
        "jul", "aug", "sep", "oct", "nov", "dec",
    ]

    with st.form("customer_prediction_form"):
        st.markdown(
            """
            <div class="section-card">
                <div class="section-title">1. Customer Profile</div>
                <div class="section-help">Personal and financial information.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        col1, col2, col3 = st.columns(3)
        with col1:
            age = st.number_input(
                "Age (years)", min_value=18, max_value=100, value=35,
                help="Customer's age in years.",
            )
            job = st.selectbox(
                "Occupation / Job", jobs,
                help="Customer's job category.",
            )
        with col2:
            marital = st.selectbox(
                "Marital Status", marital_options,
                help="Customer's marital status.",
            )
            education = st.selectbox(
                "Education Level", education_options,
                help="Customer's education category.",
            )
        with col3:
            default = st.selectbox(
                "Credit in Default?", ["no", "yes"],
                help="Whether the customer has credit in default.",
            )
            balance = st.number_input(
                "Average Yearly Balance (€)",
                min_value=-100000,
                max_value=1000000,
                value=1000,
                step=100,
                help="Average yearly account balance in euros.",
            )

        st.markdown(
            """
            <div class="section-card">
                <div class="section-title">2. Existing Loans</div>
                <div class="section-help">Select whether the customer has these loans.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        loan1, loan2 = st.columns(2)
        with loan1:
            housing = st.selectbox(
                "Housing Loan?", ["no", "yes"],
                help="Does the customer have a housing loan?",
            )
        with loan2:
            loan = st.selectbox(
                "Personal Loan?", ["no", "yes"],
                help="Does the customer have a personal loan?",
            )

        st.markdown(
            """
            <div class="section-card">
                <div class="section-title">3. Campaign Contact Information</div>
                <div class="section-help">Information about current and previous marketing contacts.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        camp1, camp2, camp3 = st.columns(3)
        with camp1:
            contact = st.selectbox(
                "Contact Communication Type", contact_options,
                help="Communication channel used to contact the customer.",
            )
            day = st.number_input(
                "Last Contact Day", 1, 31, 15,
                help="Day of the month of the last contact.",
            )
            month = st.selectbox(
                "Last Contact Month", months, index=4,
                help="Month of the last contact.",
            )
        with camp2:
            campaign = st.number_input(
                "Contacts in This Campaign", 1, 100, 1,
                help="Number of contacts made during this campaign.",
            )
            pdays = st.number_input(
                "Days Since Previous Contact", -1, 999, -1,
                help="Use -1 if the customer was not previously contacted.",
            )
        with camp3:
            previous = st.number_input(
                "Previous Contacts", 0, 500, 0,
                help="Number of contacts before this campaign.",
            )
            poutcome = st.selectbox(
                "Previous Campaign Result", outcome_options,
                help="'unknown' means there is no known previous campaign result.",
            )

        submitted = st.form_submit_button(
            "Predict Subscription",
            use_container_width=True,
        )

    if submitted:
        customer_input = pd.DataFrame(
            [
                {
                    "age": age,
                    "job": job,
                    "marital": marital,
                    "education": education,
                    "default": default,
                    "balance": balance,
                    "housing": housing,
                    "loan": loan,
                    "contact": contact,
                    "day": day,
                    "month": month,
                    "campaign": campaign,
                    "pdays": pdays,
                    "previous": previous,
                    "poutcome": poutcome,
                }
            ],
            columns=feature_columns,
        )

        try:
            probability = float(
                model.predict_proba(customer_input)[0][positive_index]
            )
            likely_to_subscribe = probability >= threshold

            st.divider()
            st.subheader("Prediction Result")

            result_col, chart_col = st.columns([1, 1])
            with result_col:
                if likely_to_subscribe:
                    st.success("Likely to Subscribe")
                else:
                    st.warning("Unlikely to Subscribe")

                st.metric(
                    "Estimated Subscription Probability",
                    f"{probability * 100:.1f}%",
                )
                st.caption(
                    f"Model: {model_name} | Decision threshold: {threshold:.2f}"
                )

            with chart_col:
                probability_chart = pd.DataFrame(
                    {
                        "Result": ["Subscribe", "Not Subscribe"],
                        "Probability": [probability * 100, (1 - probability) * 100],
                    }
                )
                fig = px.pie(
                    probability_chart,
                    names="Result",
                    values="Probability",
                    hole=0.65,
                    color="Result",
                    color_discrete_map={
                        "Subscribe": "#19c79a",
                        "Not Subscribe": "#0e7776",
                    },
                )
                fig.update_layout(
                    template="plotly_dark",
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    margin=dict(t=15, b=15, l=10, r=10),
                    legend_title_text="",
                )
                st.plotly_chart(fig, use_container_width=True)

            with st.expander("Review Customer Information"):
                st.dataframe(customer_input, use_container_width=True)

            st.caption(
                "This is an academic machine-learning estimate. "
                "It does not guarantee a customer's actual decision."
            )

        except Exception as error:
            st.error("Prediction could not be completed.")
            st.exception(error)


# ---------------------------------------------------------
# 8. MODEL PERFORMANCE
# ---------------------------------------------------------
elif page == "Model Performance":
    page_header(
        "Model Performance",
        "Compare the saved machine-learning experiments and review feature importance.",
    )

    comparison = read_report("model_comparison.csv")
    threshold_report = read_report("threshold_comparison.csv")
    importance = read_report("feature_importance.csv")

    if not comparison.empty:
        st.subheader("Model Comparison")
        st.dataframe(comparison, use_container_width=True, hide_index=True)

        metric_choices = [
            metric for metric in ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]
            if metric in comparison.columns
        ]
        selected_metric = st.selectbox(
            "Choose a metric to compare",
            metric_choices,
        )
        if selected_metric:
            fig = px.bar(
                comparison,
                x="Model",
                y=selected_metric,
                color_discrete_sequence=["#19c79a"],
            )
            fig.update_layout(
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig, use_container_width=True)
    else:
        st.warning("Model comparison report was not found.")

    if not threshold_report.empty:
        st.subheader("Threshold Comparison")
        st.dataframe(threshold_report, use_container_width=True, hide_index=True)

    if not importance.empty:
        st.subheader("Feature Importance")
        if {"Feature", "Importance Mean"}.issubset(importance.columns):
            importance_sorted = importance.sort_values(
                "Importance Mean", ascending=True
            )
            fig = px.bar(
                importance_sorted,
                x="Importance Mean",
                y="Feature",
                orientation="h",
                error_x=(
                    "Importance Std"
                    if "Importance Std" in importance_sorted.columns
                    else None
                ),
                color_discrete_sequence=["#19c79a"],
            )
            fig.update_layout(
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig, use_container_width=True)
        st.dataframe(importance, use_container_width=True, hide_index=True)


# ---------------------------------------------------------
# 9. DATASET EXPLORER
# ---------------------------------------------------------
elif page == "Explore Dataset":
    page_header(
        "Dataset Explorer",
        "Preview the Bank Marketing data used by this machine-learning project.",
    )

    col1, col2 = st.columns(2)
    col1.metric("Total Records", f"{len(df):,}")
    col2.metric("Total Columns", len(df.columns))

    st.subheader("Dataset Preview")
    st.dataframe(df.head(100), use_container_width=True, hide_index=True)

    st.subheader("Missing Values")
    missing_values = (
        df.isna().sum()
        .rename_axis("Column")
        .reset_index(name="Missing Values")
    )
    st.dataframe(missing_values, use_container_width=True, hide_index=True)

    st.download_button(
        "Download Dataset CSV",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name="bank-full.csv",
        mime="text/csv",
    )


# ---------------------------------------------------------
# 10. PROJECT DETAILS
# ---------------------------------------------------------
else:
    page_header(
        "Project Details",
        "Project objective, dataset, model and limitations.",
    )

    st.markdown(
        """
        <div class="section-card">
            <div class="section-title">Project Title</div>
            Bank Marketing Subscription Prediction Using Machine Learning
        </div>

        <div class="section-card">
            <div class="section-title">Objective</div>
            Predict whether a customer may subscribe to a bank term deposit
            using customer and campaign information.
        </div>

        <div class="section-card">
            <div class="section-title">Dataset</div>
            The included Bank Marketing CSV contains 45,211 records and
            17 original columns.
        </div>

        <div class="section-card">
            <div class="section-title">Machine Learning Model</div>
            The saved model pipeline includes preprocessing and a classifier.
            The Jupyter Notebook contains the training and evaluation workflow.
        </div>

        <div class="section-card">
            <div class="section-title">Important Modeling Decision</div>
            The <code>duration</code> column is excluded because call duration
            is only known after the call. Including it in a pre-call prediction
            would cause data leakage.
        </div>

        <div class="section-card">
            <div class="section-title">Limitations</div>
            Predictions are estimates based on patterns in the supplied dataset.
            They are not guaranteed outcomes and should not be treated as
            financial or business advice.
        </div>
        """,
        unsafe_allow_html=True,
    )

st.sidebar.divider()
st.sidebar.caption("Bank Marketing AI | Academic Project")
