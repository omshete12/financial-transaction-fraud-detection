import streamlit as st
import pandas as pd
import joblib
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Fraud Detection | Analytics",
    page_icon="🔍",
    layout="wide"
)

# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>

.stApp {
    background-color: #0b1120;
    color: #e2e8f0;
}

[data-testid="stSidebar"] {
    background-color: #111827;
}

[data-testid="stMetric"] {
    background-color: #172235;
    border: 1px solid #26364f;
    padding: 18px;
    border-radius: 12px;
}

h1, h2, h3 {
    color: #f8fafc;
}

div.stButton > button {
    background-color: #2563eb;
    color: white;
    border-radius: 8px;
    border: none;
    padding: 10px 22px;
    font-weight: 600;
}

div.stButton > button:hover {
    background-color: #1d4ed8;
    color: white;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# LOAD MODEL
# --------------------------------------------------

MODEL_PATH = Path(__file__).parent / "fraud_detection_model.pkl"

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

try:
    model = load_model()
    model_available = True
except Exception as e:
    model_available = False
    st.error(f"Model could not be loaded: {e}")


# --------------------------------------------------
# SIDEBAR NAVIGATION
# --------------------------------------------------

st.sidebar.title("🔍 Fraud Detection")
st.sidebar.caption("Machine Learning Analytics Platform")

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Overview",
        "Fraud Prediction",
        "Transaction Analytics",
        "Model Performance",
        "About Project"
    ]
)

st.sidebar.divider()

st.sidebar.markdown("### Model Information")
st.sidebar.success("XGBoost Classifier" if model_available else "Model unavailable")

st.sidebar.caption("Dataset: PaySim")
st.sidebar.caption("Classification: Binary")
st.sidebar.caption("Application: Demonstration")


# --------------------------------------------------
# DATASET STATISTICS
# --------------------------------------------------

TOTAL = 6362620
LEGITIMATE = 6354407
FRAUD = 8213

transaction_data = pd.DataFrame({
    "Transaction Type": [
        "CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"
    ],
    "Total Transactions": [
        1399284, 2237500, 41432, 2151495, 532909
    ],
    "Fraud Transactions": [
        0, 4116, 0, 0, 4097
    ]
})

transaction_data["Fraud Rate (%)"] = (
    transaction_data["Fraud Transactions"]
    / transaction_data["Total Transactions"] * 100
)


# --------------------------------------------------
# PAGE 1: OVERVIEW
# --------------------------------------------------

if page == "Overview":

    st.title("Financial Fraud Detection Dashboard")

    st.caption(
        "Machine learning-based analysis of financial transaction patterns"
    )

    st.divider()

    st.subheader("Dataset Overview")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Transactions", "6.36M")
    col2.metric("Legitimate Transactions", "6.35M")
    col3.metric("Fraudulent Transactions", "8,213")
    col4.metric("Fraud Percentage", "0.129%")

    st.divider()

    left, right = st.columns(2)

    with left:

        st.subheader("Transaction Distribution")

        fig = px.pie(
            names=["Legitimate", "Fraudulent"],
            values=[LEGITIMATE, FRAUD],
            hole=0.65,
            color_discrete_sequence=["#2563eb", "#ef4444"]
        )

        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="#0b1120",
            plot_bgcolor="#0b1120"
        )

        st.plotly_chart(fig, use_container_width=True)

    with right:

        st.subheader("Fraud by Transaction Type")

        fig = px.bar(
            transaction_data,
            x="Transaction Type",
            y="Fraud Transactions",
            color="Fraud Transactions",
            color_continuous_scale="Reds"
        )

        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="#0b1120",
            plot_bgcolor="#0b1120",
            showlegend=False
        )

        st.plotly_chart(fig, use_container_width=True)

    st.info(
        "Fraudulent transactions represent only approximately "
        "0.13% of the dataset. This severe class imbalance "
        "makes fraud detection a challenging classification problem."
    )

    st.caption(
        "The figures on this page describe the complete dataset, "
        "not live application traffic."
    )


# --------------------------------------------------
# PAGE 2: FRAUD PREDICTION
# --------------------------------------------------

elif page == "Fraud Prediction":

    st.title("Transaction Fraud Prediction")

    st.write(
        "Enter transaction details to obtain a prediction "
        "from the trained XGBoost classifier."
    )

    st.divider()

    if not model_available:
        st.error("The trained model is unavailable.")
        st.stop()

    st.subheader("Transaction Details")

    col1, col2 = st.columns(2)

    with col1:

        amount = st.number_input(
            "Transaction Amount",
            min_value=0.0,
            value=1000.0,
            step=500.0
        )

        step = st.number_input(
            "Transaction Step",
            min_value=1,
            max_value=743,
            value=100
        )

    with col2:

        transaction_type = st.selectbox(
            "Transaction Type",
            ["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"]
        )

        st.markdown("**Model:** XGBoost Classifier")
        st.markdown("**Output:** Fraud / Legitimate")

    st.divider()

    if st.button("Analyze Transaction", use_container_width=True):

        hour = step % 24

        input_data = pd.DataFrame([{
            "step": step,
            "amount": amount,
            "hour": hour,
            "type_CASH_IN": int(transaction_type == "CASH_IN"),
            "type_CASH_OUT": int(transaction_type == "CASH_OUT"),
            "type_DEBIT": int(transaction_type == "DEBIT"),
            "type_PAYMENT": int(transaction_type == "PAYMENT"),
            "type_TRANSFER": int(transaction_type == "TRANSFER")
        }])

        prediction = model.predict(input_data)[0]

        probability = model.predict_proba(input_data)[0][1]

        st.divider()

        st.subheader("Prediction Result")

        col1, col2 = st.columns(2)

        with col1:

            if prediction == 1:
                st.error("⚠️ Potential Fraud Detected")
            else:
                st.success("✅ Classified as Legitimate")

        with col2:

            st.metric(
                "Estimated Fraud Probability",
                f"{probability * 100:.2f}%"
            )

        st.progress(float(probability))

        st.caption(
            "This probability is the model's estimated score, "
            "not a guarantee or independently calibrated risk estimate."
        )

        with st.expander("View Processed Model Input"):

            st.dataframe(input_data, use_container_width=True)

        st.warning(
            "This is an educational demonstration using synthetic data. "
            "Do not use its predictions for actual financial decisions."
        )


# --------------------------------------------------
# PAGE 3: TRANSACTION ANALYTICS
# --------------------------------------------------

elif page == "Transaction Analytics":

    st.title("Transaction Analytics")

    st.caption("Exploratory analysis of the PaySim dataset")

    st.divider()

    st.subheader("Transaction Type Distribution")

    fig = px.bar(
        transaction_data,
        x="Transaction Type",
        y="Total Transactions",
        color="Transaction Type",
        template="plotly_dark"
    )

    fig.update_layout(
        paper_bgcolor="#0b1120",
        plot_bgcolor="#0b1120",
        showlegend=False
    )

    st.plotly_chart(fig, use_container_width=True)

    st.divider()

    left, right = st.columns(2)

    with left:

        st.subheader("Fraud Transactions by Type")

        fig = px.bar(
            transaction_data,
            x="Transaction Type",
            y="Fraud Transactions",
            color="Fraud Transactions",
            color_continuous_scale="Reds"
        )

        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="#0b1120",
            plot_bgcolor="#0b1120",
            showlegend=False
        )

        st.plotly_chart(fig, use_container_width=True)

    with right:

        st.subheader("Fraud Rate by Transaction Type")

        fig = px.bar(
            transaction_data,
            x="Transaction Type",
            y="Fraud Rate (%)",
            color="Fraud Rate (%)",
            color_continuous_scale="OrRd"
        )

        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="#0b1120",
            plot_bgcolor="#0b1120",
            showlegend=False
        )

        st.plotly_chart(fig, use_container_width=True)

    st.divider()

    st.subheader("Transaction Statistics")

    st.dataframe(
        transaction_data,
        use_container_width=True,
        hide_index=True
    )


# --------------------------------------------------
# PAGE 4: MODEL PERFORMANCE
# --------------------------------------------------

elif page == "Model Performance":

    st.title("Model Performance")

    st.caption("Evaluation using chronological validation")

    st.divider()

    st.subheader("Selected Model: XGBoost")

    col1, col2, col3 = st.columns(3)

    col1.metric("Precision", "75.00%")
    col2.metric("Recall", "27.39%")
    col3.metric("F1-Score", "40.15%")

    st.divider()

    st.subheader("Model Comparison")

    comparison = pd.DataFrame({
        "Model": ["Random Forest", "XGBoost"],
        "Precision": [85.15, 75.00],
        "Recall": [20.80, 27.39],
        "F1-Score": [33.45, 40.15]
    })

    fig = go.Figure()

    for metric in ["Precision", "Recall", "F1-Score"]:

        fig.add_trace(
            go.Bar(
                name=metric,
                x=comparison["Model"],
                y=comparison[metric]
            )
        )

    fig.update_layout(
        barmode="group",
        template="plotly_dark",
        paper_bgcolor="#0b1120",
        plot_bgcolor="#0b1120",
        yaxis_title="Percentage"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.divider()

    st.subheader("XGBoost Confusion Matrix")

    confusion_matrix = [
        [121775, 151],
        [1201, 453]
    ]

    fig = px.imshow(
        confusion_matrix,
        text_auto=True,
        x=["Predicted Legitimate", "Predicted Fraud"],
        y=["Actual Legitimate", "Actual Fraud"],
        color_continuous_scale="Blues",
        aspect="auto"
    )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0b1120",
        plot_bgcolor="#0b1120"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.markdown("""
    ### Interpretation

    - **True Negatives:** 121,775 legitimate transactions correctly classified.
    - **False Positives:** 151 legitimate transactions incorrectly flagged.
    - **False Negatives:** 1,201 fraudulent transactions missed.
    - **True Positives:** 453 fraudulent transactions correctly detected.

    XGBoost achieved a higher recall and F1-score than Random Forest
    in chronological validation, although it still missed a substantial
    proportion of fraudulent transactions.
    """)

    st.warning(
        "The model is not production-ready. Its chronological "
        "validation recall was approximately 27.4%."
    )


# --------------------------------------------------
# PAGE 5: ABOUT PROJECT
# --------------------------------------------------

elif page == "About Project":

    st.title("About This Project")

    st.write("""
    This project explores machine learning techniques for detecting
    potentially fraudulent financial transactions using the PaySim
    synthetic mobile-money transaction dataset.
    """)

    st.divider()

    st.subheader("Project Information")

    st.markdown("""
    **Problem:** Financial Transaction Fraud Detection

    **Dataset:** PaySim Synthetic Transaction Dataset

    **Task:** Binary Classification

    **Selected Model:** XGBoost Classifier

    **Application:** Streamlit

    **Model Persistence:** Joblib
    """)

    st.divider()

    st.subheader("Technologies Used")

    st.markdown("""
    - Python
    - Pandas and NumPy
    - Scikit-learn
    - XGBoost
    - Plotly
    - Streamlit
    - Joblib
    - Jupyter Notebook
    """)

    st.divider()

    st.subheader("Project Limitations")

    st.markdown("""
    1. The dataset contains synthetic transactions.
    2. Fraudulent transactions are severely underrepresented.
    3. Chronological validation shows limited fraud recall.
    4. The model uses a limited set of transaction features.
    5. Real-world deployment would require further validation.
    """)

    st.divider()

    st.markdown(
        "**Developed as a Machine Learning portfolio project.**"
    )

    st.caption("Financial Transaction Fraud Detection | 2026")
