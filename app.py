
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import os
import plotly.express as px

# --------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------

st.set_page_config(
    page_title="Credit Card Fraud Detection",
    page_icon="💳",
    layout="wide"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(BASE_DIR, "models", "fraud_model.pkl")
METADATA_PATH = os.path.join(BASE_DIR, "models", "metadata.json")

# --------------------------------
# 2. LOAD MODEL AND METADATA
# --------------------------------

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

@st.cache_data
def load_metadata():
    with open(METADATA_PATH, "r") as file:
        return json.load(file)

if not os.path.exists(MODEL_PATH):
    st.error("Model file not found: models/fraud_model.pkl")
    st.stop()

if not os.path.exists(METADATA_PATH):
    st.error("Metadata file not found: models/metadata.json")
    st.stop()

model = load_model()
metadata = load_metadata()

# --------------------------------
# 3. SIDEBAR
# --------------------------------

st.sidebar.title("💳 Fraud Detection")
page = st.sidebar.radio(
    "Navigation",
    ["Dashboard", "Fraud Prediction", "Model Performance"]
)

# --------------------------------
# 4. DASHBOARD
# --------------------------------

if page == "Dashboard":

    st.title("💳 Credit Card Fraud Detection")
    st.caption("Machine Learning powered fraud detection system")

    st.success("Model loaded successfully!")

    metrics = metadata["metrics"]

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Accuracy", f"{metrics['accuracy']*100:.2f}%")
    col2.metric("Precision", f"{metrics['precision']*100:.2f}%")
    col3.metric("Recall", f"{metrics['recall']*100:.2f}%")
    col4.metric("F1 Score", f"{metrics['f1']*100:.2f}%")

    st.divider()

    st.subheader("Model Overview")

    st.write("""
    This application uses Logistic Regression with StandardScaler
    to identify potentially fraudulent credit card transactions.

    The model uses the features from the original credit card dataset.
    """)

    st.info("Use Fraud Prediction from the sidebar to test a transaction.")

# --------------------------------
# 5. FRAUD PREDICTION
# --------------------------------

elif page == "Fraud Prediction":

    st.title("Transaction Fraud Prediction")

    features = metadata["features"]

    st.write("Enter transaction feature values:")

    with st.form("prediction_form"):

        input_values = {}

        cols = st.columns(3)

        for i, feature in enumerate(features):

            with cols[i % 3]:
                input_values[feature] = st.number_input(
                    feature,
                    value=0.0,
                    format="%.6f"
                )

        submitted = st.form_submit_button(
            "Predict Transaction",
            use_container_width=True
        )

    if submitted:

        input_df = pd.DataFrame(
            [input_values],
            columns=features
        )

        prediction = model.predict(input_df)[0]

        probability = model.predict_proba(input_df)[0][1]

        if prediction == 1:
            st.error("⚠️ Potential Fraudulent Transaction")
        else:
            st.success("✅ Transaction Classified as Legitimate")

        st.metric(
            "Predicted Fraud Probability",
            f"{probability*100:.2f}%"
        )

# --------------------------------
# 6. MODEL PERFORMANCE
# --------------------------------

elif page == "Model Performance":

    st.title("Model Performance Analysis")

    metrics = metadata["metrics"]

    st.subheader("Evaluation Metrics")

    performance_df = pd.DataFrame({
        "Metric": ["Accuracy", "Precision", "Recall", "F1 Score"],
        "Score": [
            metrics["accuracy"],
            metrics["precision"],
            metrics["recall"],
            metrics["f1"]
        ]
    })

    fig = px.bar(
        performance_df,
        x="Metric",
        y="Score",
        title="Model Evaluation Scores",
        text_auto=".3f"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Confusion Matrix")

    cm = np.array(metrics["confusion_matrix"])

    fig_cm = px.imshow(
        cm,
        text_auto=True,
        labels={
            "x": "Predicted Class",
            "y": "Actual Class",
            "color": "Transactions"
        },
        x=["Legitimate", "Fraud"],
        y=["Legitimate", "Fraud"],
        title="Confusion Matrix"
    )

    st.plotly_chart(fig_cm, use_container_width=True)

    st.subheader("Classification Report")

    report = pd.DataFrame(metrics["report"]).transpose()

    st.dataframe(report, use_container_width=True)
