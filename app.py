import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go

from pathlib import Path

BASE = Path(__file__).resolve().parent

st.set_page_config(
    page_title="Customer Churn Intelligence",
    page_icon="📊",
    layout="wide"
)

# ==========================================
# LOAD DATA AND MODEL
# ==========================================

@st.cache_data
def load_data():
    return pd.read_csv(
        BASE / "data/processed/telco_churn_cleaned.csv"
    )


@st.cache_resource
def load_model():
    model = joblib.load(
        BASE / "models/final_churn_model.pkl"
    )

    threshold = joblib.load(
        BASE / "models/best_threshold.pkl"
    )

    return model, threshold


df = load_data()
model, threshold = load_model()

# ==========================================
# FEATURE ENGINEERING
# ==========================================

def engineer_features(data):

    data = data.copy()

    data["Tenure_Group"] = pd.cut(
        data["tenure"],
        bins=[-1, 12, 24, 36, 48, 60, 72],
        labels=[
            "0-12 Months",
            "13-24 Months",
            "25-36 Months",
            "37-48 Months",
            "49-60 Months",
            "61-72 Months"
        ]
    ).astype(str)

    service_columns = [
        "PhoneService",
        "MultipleLines",
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies"
    ]

    data["Total_Services"] = (
        data[service_columns] == "Yes"
    ).sum(axis=1)

    data["Avg_Charges_Per_Tenure"] = (
        data["TotalCharges"]
        .div(data["tenure"].replace(0, np.nan))
        .fillna(data["MonthlyCharges"])
    )

    data["Is_Auto_Payment"] = (
        data["PaymentMethod"].isin([
            "Bank transfer (automatic)",
            "Credit card (automatic)"
        ])
    ).astype(int)

    data["Is_New_Customer"] = (
        data["tenure"] <= 12
    ).astype(int)

    data["Is_Long_Term_Contract"] = (
        data["Contract"].isin([
            "One year",
            "Two year"
        ])
    ).astype(int)

    expected_columns = list(
        model.named_steps[
            "preprocessor"
        ].feature_names_in_
    )

    return data[expected_columns]


def get_risk(probability):

    if probability >= 0.60:
        return "High"

    elif probability >= threshold:
        return "Medium"

    return "Low"


# ==========================================
# SIDEBAR
# ==========================================

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select Page",
    [
        "Executive Dashboard",
        "Customer Analytics",
        "Churn Prediction",
        "Batch Prediction",
        "Model Performance"
    ]
)

st.sidebar.divider()

st.sidebar.metric(
    "Classification Threshold",
    f"{threshold:.0%}"
)

st.sidebar.caption(
    "Developed by Swetha Reddy Chilakala"
)

st.sidebar.caption(
    "MS Data Science | Illinois Institute of Technology"
)

st.title("📊 Customer Churn Intelligence")

st.caption(
    "Machine Learning | Customer Analytics | Retention Intelligence"
)

# ==========================================
# PAGE 1: EXECUTIVE DASHBOARD
# ==========================================

if page == "Executive Dashboard":

    st.header("Executive Overview")

    total = len(df)
    churned = (df["Churn"] == "Yes").sum()
    retained = total - churned
    churn_rate = churned / total * 100

    revenue = df["MonthlyCharges"].sum()

    churned_revenue = df.loc[
        df["Churn"] == "Yes",
        "MonthlyCharges"
    ].sum()

    c1, c2, c3 = st.columns(3)

    c1.metric("Total Customers", f"{total:,}")
    c2.metric("Churned Customers", f"{churned:,}")
    c3.metric("Retained Customers", f"{retained:,}")

    c4, c5, c6 = st.columns(3)

    c4.metric("Churn Rate", f"{churn_rate:.2f}%")

    c5.metric(
        "Monthly Charges Total",
        f"${revenue:,.2f}"
    )

    c6.metric(
        "Churned Customer Monthly Charges",
        f"${churned_revenue:,.2f}"
    )

    st.divider()

    left, right = st.columns(2)

    with left:

        fig = px.pie(
            df,
            names="Churn",
            hole=0.5,
            title="Customer Churn Distribution",
            color="Churn",
            color_discrete_map={
                "No": "#14b8a6",
                "Yes": "#ef4444"
            }
        )

        st.plotly_chart(fig)

    with right:

        fig = px.histogram(
            df,
            x="tenure",
            color="Churn",
            nbins=20,
            title="Customer Tenure Distribution"
        )

        st.plotly_chart(fig)

    left, right = st.columns(2)

    with left:

        fig = px.box(
            df,
            x="Churn",
            y="MonthlyCharges",
            color="Churn",
            title="Monthly Charges by Churn"
        )

        st.plotly_chart(fig)

    with right:

        fig = px.histogram(
            df,
            x="Contract",
            color="Churn",
            barmode="group",
            title="Churn by Contract Type"
        )

        st.plotly_chart(fig)

# ==========================================
# PAGE 2: CUSTOMER ANALYTICS
# ==========================================

elif page == "Customer Analytics":

    st.header("Customer Churn Analysis")

    feature = st.selectbox(
        "Select Customer Feature",
        [
            "Contract",
            "PaymentMethod",
            "InternetService",
            "TechSupport",
            "OnlineSecurity",
            "OnlineBackup",
            "DeviceProtection",
            "PaperlessBilling",
            "Partner",
            "Dependents",
            "SeniorCitizen",
            "gender"
        ]
    )

    analysis = df.groupby(feature).agg(
        Customers=("Churn", "size"),
        Churned=(
            "Churn",
            lambda x: (x == "Yes").sum()
        ),
        Monthly_Revenue=("MonthlyCharges", "sum")
    ).reset_index()

    analysis["Churn Rate (%)"] = (
        analysis["Churned"]
        / analysis["Customers"] * 100
    )

    analysis = analysis.sort_values(
        "Churn Rate (%)",
        ascending=False
    )

    fig = px.bar(
        analysis,
        x=feature,
        y="Churn Rate (%)",
        color=feature,
        title=f"Churn Rate by {feature}",
        text_auto=".2f"
    )

    st.plotly_chart(fig)

    st.dataframe(analysis.round(2))

    st.download_button(
        "Download Analysis",
        analysis.to_csv(index=False),
        "customer_analysis.csv",
        "text/csv"
    )

# ==========================================
# PAGE 3: INDIVIDUAL PREDICTION
# ==========================================

elif page == "Churn Prediction":

    st.header("Individual Customer Churn Prediction")

    st.info(
        "Enter customer information to estimate churn risk."
    )

    with st.form("prediction_form"):

        c1, c2, c3 = st.columns(3)

        with c1:

            st.subheader("Customer Information")

            gender = st.selectbox(
                "Gender", ["Female", "Male"]
            )

            senior = st.selectbox(
                "Senior Citizen", [0, 1]
            )

            partner = st.selectbox(
                "Partner", ["Yes", "No"]
            )

            dependents = st.selectbox(
                "Dependents", ["Yes", "No"]
            )

            tenure = st.slider(
                "Tenure (Months)", 0, 72, 12
            )

            monthly = st.number_input(
                "Monthly Charges ($)",
                min_value=0.0,
                value=70.0
            )

            total = st.number_input(
                "Total Charges ($)",
                min_value=0.0,
                value=840.0
            )

        with c2:

            st.subheader("Customer Services")

            phone = st.selectbox(
                "Phone Service", ["Yes", "No"]
            )

            multiple = st.selectbox(
                "Multiple Lines",
                ["Yes", "No", "No phone service"]
            )

            internet = st.selectbox(
                "Internet Service",
                ["DSL", "Fiber optic", "No"]
            )

            options = [
                "Yes", "No", "No internet service"
            ]

            security = st.selectbox(
                "Online Security", options
            )

            backup = st.selectbox(
                "Online Backup", options
            )

            protection = st.selectbox(
                "Device Protection", options
            )

            support = st.selectbox(
                "Tech Support", options
            )

        with c3:

            st.subheader("Contract and Billing")

            tv = st.selectbox(
                "Streaming TV", options
            )

            movies = st.selectbox(
                "Streaming Movies", options
            )

            contract = st.selectbox(
                "Contract",
                [
                    "Month-to-month",
                    "One year",
                    "Two year"
                ]
            )

            paperless = st.selectbox(
                "Paperless Billing",
                ["Yes", "No"]
            )

            payment = st.selectbox(
                "Payment Method",
                [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)"
                ]
            )

        submitted = st.form_submit_button(
            "Predict Churn Risk"
        )

    if submitted:

        if phone == "No":
            multiple = "No phone service"

        elif multiple == "No phone service":
            multiple = "No"

        if internet == "No":

            security = "No internet service"
            backup = "No internet service"
            protection = "No internet service"
            support = "No internet service"
            tv = "No internet service"
            movies = "No internet service"

        else:

            security, backup, protection, support, tv, movies = [
                "No" if x == "No internet service" else x
                for x in [
                    security, backup, protection,
                    support, tv, movies
                ]
            ]

        if tenure == 0:
            total = 0.0

        customer = pd.DataFrame([{
            "gender": gender,
            "SeniorCitizen": senior,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": phone,
            "MultipleLines": multiple,
            "InternetService": internet,
            "OnlineSecurity": security,
            "OnlineBackup": backup,
            "DeviceProtection": protection,
            "TechSupport": support,
            "StreamingTV": tv,
            "StreamingMovies": movies,
            "Contract": contract,
            "PaperlessBilling": paperless,
            "PaymentMethod": payment,
            "MonthlyCharges": monthly,
            "TotalCharges": total
        }])

        features = engineer_features(customer)

        probability = float(
            model.predict_proba(features)[0, 1]
        )

        prediction = int(
            probability >= threshold
        )

        risk = get_risk(probability)

        st.divider()
        st.header("Prediction Results")

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Churn Probability",
            f"{probability:.2%}"
        )

        c2.metric("Risk Level", risk)

        c3.metric(
            "Estimated Revenue Exposure",
            f"${monthly * probability:,.2f}"
        )

        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=probability * 100,
            number={"suffix": "%"},
            title={"text": "Customer Churn Risk"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": "#2563eb"},
                "steps": [
                    {
                        "range": [0, threshold * 100],
                        "color": "#86efac"
                    },
                    {
                        "range": [threshold * 100, 60],
                        "color": "#fde68a"
                    },
                    {
                        "range": [60, 100],
                        "color": "#fca5a5"
                    }
                ],
                "threshold": {
                    "line": {
                        "color": "red",
                        "width": 4
                    },
                    "value": threshold * 100
                }
            }
        ))

        st.plotly_chart(fig)

        if prediction == 1:

            st.warning(
                "Customer flagged for retention review."
            )

            st.subheader(
                "Suggested Retention Actions"
            )

            st.write(
                "- Offer personalized discounts\n"
                "- Review contract upgrade options\n"
                "- Provide proactive customer support\n"
                "- Review service satisfaction"
            )

        else:

            st.success(
                "Customer is below the churn "
                "classification threshold."
            )

        st.caption(
            "Predictions are estimates, not guaranteed outcomes."
        )

# ==========================================
# PAGE 4: BATCH PREDICTION
# ==========================================

elif page == "Batch Prediction":

    st.header("Batch Customer Churn Prediction")

    st.write(
        "Upload a CSV file containing customer information."
    )

    required = [
        "gender",
        "SeniorCitizen",
        "Partner",
        "Dependents",
        "tenure",
        "PhoneService",
        "MultipleLines",
        "InternetService",
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies",
        "Contract",
        "PaperlessBilling",
        "PaymentMethod",
        "MonthlyCharges",
        "TotalCharges"
    ]

    template = df[required].head(10)

    st.download_button(
        "Download Sample CSV",
        template.to_csv(index=False),
        "sample_customers.csv",
        "text/csv"
    )

    uploaded = st.file_uploader(
        "Upload Customer CSV",
        type=["csv"]
    )

    if uploaded is not None:

        try:

            batch = pd.read_csv(uploaded)

            missing = [
                col for col in required
                if col not in batch.columns
            ]

            if missing:
                raise ValueError(
                    f"Missing columns: {missing}"
                )

            if batch.empty:
                raise ValueError("CSV file is empty.")

            for col in [
                "tenure",
                "SeniorCitizen",
                "MonthlyCharges",
                "TotalCharges"
            ]:

                batch[col] = pd.to_numeric(
                    batch[col],
                    errors="raise"
                )

            if batch[required].isna().any().any():
                raise ValueError(
                    "Missing values detected."
                )

            if not batch["tenure"].between(0, 72).all():
                raise ValueError(
                    "Tenure must be between 0 and 72."
                )

            if not batch["SeniorCitizen"].isin([0, 1]).all():
                raise ValueError(
                    "SeniorCitizen must be 0 or 1."
                )

            if (batch[["MonthlyCharges", "TotalCharges"]] < 0).any().any():
                raise ValueError(
                    "Charges cannot be negative."
                )

            for col in required:

                if col not in [
                    "tenure",
                    "SeniorCitizen",
                    "MonthlyCharges",
                    "TotalCharges"
                ]:

                    if not batch[col].isin(df[col].unique()).all():
                        raise ValueError(
                            f"Invalid category in {col}."
                        )

            features = engineer_features(batch)

            probabilities = model.predict_proba(
                features
            )[:, 1]

            batch["Churn_Probability"] = probabilities

            batch["Predicted_Churn"] = (
                probabilities >= threshold
            ).astype(int)

            batch["Risk_Level"] = [
                get_risk(p) for p in probabilities
            ]

            batch["Revenue_Exposure"] = (
                batch["MonthlyCharges"]
                * probabilities
            )

            st.success(
                "Batch prediction completed successfully!"
            )

            c1, c2, c3 = st.columns(3)

            c1.metric(
                "Total Customers",
                len(batch)
            )

            c2.metric(
                "Flagged Customers",
                int(batch["Predicted_Churn"].sum())
            )

            c3.metric(
                "Estimated Revenue Exposure",
                f"${batch['Revenue_Exposure'].sum():,.2f}"
            )

            fig = px.pie(
                batch,
                names="Risk_Level",
                hole=0.4,
                title="Customer Risk Distribution"
            )

            st.plotly_chart(fig)

            st.dataframe(
                batch.round(4)
            )

            st.download_button(
                "Download Predictions",
                batch.to_csv(index=False),
                "churn_predictions.csv",
                "text/csv"
            )

        except Exception as error:

            st.error(str(error))

# ==========================================
# PAGE 5: MODEL PERFORMANCE
# ==========================================

elif page == "Model Performance":

    st.header("Machine Learning Model Performance")

    classifier = model.named_steps["classifier"]

    st.metric(
        "Selected Model",
        type(classifier).__name__
    )

    st.metric(
        "Optimized Threshold",
        f"{threshold:.2f}"
    )

    comparison_path = (
        BASE / "reports/model_comparison.csv"
    )

    evaluation_path = (
        BASE / "reports/final_model_evaluation.csv"
    )

    if comparison_path.exists():

        comparison = pd.read_csv(comparison_path)

        st.subheader("Model Comparison")

        st.dataframe(comparison.round(4))

        fig = px.bar(
            comparison,
            x="Model",
            y="ROC AUC",
            color="Model",
            title="Cross-Validation ROC-AUC Comparison"
        )

        st.plotly_chart(fig)

    else:

        st.warning("Model comparison report not found.")

    if evaluation_path.exists():

        evaluation = pd.read_csv(evaluation_path)

        st.subheader("Final Test Performance")

        st.dataframe(evaluation.round(4))

    else:

        st.warning("Final evaluation report not found.")

    st.subheader("Evaluation and Explainability")

    images = {
        "confusion_matrix.png": "Confusion Matrix",
        "roc_curve.png": "ROC Curve",
        "precision_recall_curve.png": "Precision-Recall Curve",
        "threshold_optimization.png": "Threshold Optimization",
        "shap_feature_importance.png": "SHAP Feature Importance",
        "shap_summary.png": "SHAP Summary",
        "shap_customer_explanation.png": "Individual Explanation"
    }

    for filename, caption in images.items():

        path = BASE / "reports" / filename

        if path.exists():

            st.image(
                str(path),
                caption=caption
            )