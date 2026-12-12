import streamlit as st
import pandas as pd
import joblib
import json
import os
import time

# --------------------------------------------------
# PAGE CONFIG
# --------------------------------------------------

st.set_page_config(
    page_title="CrediVision AI",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# --------------------------------------------------
# PATHS
# --------------------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(BASE_DIR, "models", "final_xgboost.pkl")
THRESHOLD_PATH = os.path.join(BASE_DIR, "models", "best_threshold.json")

# --------------------------------------------------
# LOAD MODEL
# --------------------------------------------------

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

@st.cache_data
def load_threshold():
    with open(THRESHOLD_PATH, "r") as file:
        return json.load(file)["best_threshold"]

try:
    model = load_model()
    threshold = load_threshold()
except Exception as e:
    st.error(f"Model loading failed: {e}")
    st.stop()

# --------------------------------------------------
# PREMIUM CSS
# --------------------------------------------------

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background:
        radial-gradient(circle at 10% 10%, #172554 0%, transparent 35%),
        radial-gradient(circle at 90% 80%, #3b0764 0%, transparent 35%),
        #080d1b;
    color: #ffffff;
}

/* Hide Streamlit branding */

#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
header {visibility: hidden;}

/* Main container */

.block-container {
    padding: 2rem 3rem;
    max-width: 1400px;
}

/* Header */

.hero {
    background: linear-gradient(120deg, #172554, #312e81, #581c87);
    padding: 35px;
    border-radius: 22px;
    border: 1px solid rgba(255,255,255,0.15);
    box-shadow: 0 15px 45px rgba(0,0,0,0.35);
    margin-bottom: 30px;
    animation: fadeIn 1s ease;
}

.hero h1 {
    font-size: 42px;
    font-weight: 800;
    color: white;
    margin-bottom: 8px;
}

.hero p {
    color: #c7d2fe;
    font-size: 16px;
}

/* Cards */

.metric-card {
    background: rgba(255,255,255,0.06);
    border: 1px solid rgba(255,255,255,0.12);
    padding: 24px;
    border-radius: 18px;
    backdrop-filter: blur(15px);
    transition: all 0.3s ease;
    min-height: 130px;
}

.metric-card:hover {
    transform: translateY(-7px);
    border-color: #818cf8;
    box-shadow: 0 10px 30px rgba(99,102,241,0.25);
}

.metric-title {
    color: #a5b4fc;
    font-size: 14px;
    font-weight: 600;
}

.metric-value {
    font-size: 29px;
    font-weight: 800;
    color: white;
    margin-top: 12px;
}

/* Section heading */

.section-heading {
    color: #c4b5fd;
    font-size: 23px;
    font-weight: 700;
    margin-top: 25px;
    margin-bottom: 15px;
}

/* Input labels */

label {
    color: #e0e7ff !important;
    font-weight: 600 !important;
}

/* Input fields */

div[data-baseweb="input"] input {
    background-color: #111827 !important;
    color: white !important;
}

div[data-baseweb="select"] {
    background-color: #111827 !important;
}

/* Button */

.stButton > button {
    background: linear-gradient(90deg, #6366f1, #a855f7);
    color: white;
    border: none;
    border-radius: 12px;
    padding: 15px 30px;
    font-size: 17px;
    font-weight: 700;
    width: 100%;
    transition: 0.3s ease;
}

.stButton > button:hover {
    transform: translateY(-3px);
    box-shadow: 0 8px 25px rgba(168,85,247,0.45);
    color: white;
}

/* Result */

.result-card {
    padding: 30px;
    border-radius: 20px;
    text-align: center;
    margin-top: 25px;
    animation: fadeIn 0.8s ease;
}

.low-risk {
    background: linear-gradient(135deg, #064e3b, #065f46);
    border: 1px solid #34d399;
}

.high-risk {
    background: linear-gradient(135deg, #7f1d1d, #991b1b);
    border: 1px solid #f87171;
}

.result-card h1 {
    font-size: 36px;
    font-weight: 800;
}

.result-card p {
    font-size: 17px;
    color: #f8fafc;
}

/* Animation */

@keyframes fadeIn {
    from {
        opacity: 0;
        transform: translateY(20px);
    }
    to {
        opacity: 1;
        transform: translateY(0);
    }
}

/* Divider */

hr {
    border-color: rgba(255,255,255,0.12);
}

</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.markdown("""
<div class="hero">
    <h1>💳 CrediVision AI</h1>
    <p>Intelligent Creditworthiness Prediction Platform</p>
    <p>Powered by Machine Learning & XGBoost</p>
</div>
""", unsafe_allow_html=True)

# --------------------------------------------------
# DASHBOARD METRICS
# --------------------------------------------------

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("""
    <div class="metric-card">
        <div class="metric-title">🤖 AI MODEL</div>
        <div class="metric-value">XGBoost</div>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-title">🎯 DECISION THRESHOLD</div>
        <div class="metric-value">{threshold:.2f}</div>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""
    <div class="metric-card">
        <div class="metric-title">⚡ PREDICTION ENGINE</div>
        <div class="metric-value">ACTIVE</div>
    </div>
    """, unsafe_allow_html=True)

# --------------------------------------------------
# INPUT FORM
# --------------------------------------------------

st.markdown('<div class="section-heading">📋 Applicant Financial Information</div>',
            unsafe_allow_html=True)

st.write("Enter the applicant's financial details to analyze credit risk.")

with st.form("credit_form"):

    st.markdown("### 💰 Financial Details")

    c1, c2, c3 = st.columns(3)

    with c1:
        revolving = st.number_input(
            "Revolving Utilization",
            min_value=0.0,
            value=0.30,
            step=0.01
        )

        age = st.number_input(
            "Age",
            min_value=18,
            max_value=100,
            value=30
        )

        debt_ratio = st.number_input(
            "Debt Ratio",
            min_value=0.0,
            value=0.30,
            step=0.01
        )

        income = st.number_input(
            "Monthly Income",
            min_value=0.0,
            value=5000.0,
            step=500.0
        )

    with c2:
        late_30 = st.number_input(
            "30-59 Days Past Due",
            min_value=0,
            value=0
        )

        open_credit = st.number_input(
            "Open Credit Lines",
            min_value=0,
            value=5
        )

        late_90 = st.number_input(
            "90 Days Late",
            min_value=0,
            value=0
        )

        real_estate = st.number_input(
            "Real Estate Loans",
            min_value=0,
            value=1
        )

    with c3:
        late_60 = st.number_input(
            "60-89 Days Past Due",
            min_value=0,
            value=0
        )

        dependents = st.number_input(
            "Number of Dependents",
            min_value=0,
            value=0
        )

        anomaly = st.number_input(
            "Late Payment Anomaly",
            min_value=0,
            value=0
        )

        total_late = st.number_input(
            "Total Late Payments",
            min_value=0,
            value=0
        )

        has_late = st.selectbox(
            "Has Late Payment History?",
            [0, 1],
            format_func=lambda x: "Yes" if x == 1 else "No"
        )

    st.markdown("---")

    submitted = st.form_submit_button(
        "🚀 ANALYZE CREDITWORTHINESS"
    )

# --------------------------------------------------
# PREDICTION
# --------------------------------------------------

if submitted:

    input_data = pd.DataFrame([{
        "RevolvingUtilizationOfUnsecuredLines": revolving,
        "age": age,
        "NumberOfTime30-59DaysPastDueNotWorse": late_30,
        "DebtRatio": debt_ratio,
        "MonthlyIncome": income,
        "NumberOfOpenCreditLinesAndLoans": open_credit,
        "NumberOfTimes90DaysLate": late_90,
        "NumberRealEstateLoansOrLines": real_estate,
        "NumberOfTime60-89DaysPastDueNotWorse": late_60,
        "NumberOfDependents": dependents,
        "LatePaymentAnomaly": anomaly,
        "TotalLatePayments": total_late,
        "HasLatePaymentHistory": has_late
    }])

    try:
        with st.spinner("🤖 AI is analyzing financial information..."):
            time.sleep(1)

            probability = model.predict_proba(input_data)[0][1]

        prediction = 1 if probability >= threshold else 0

        risk_percentage = probability * 100

        st.markdown("---")
        st.markdown(
            '<div class="section-heading">📊 AI Prediction Results</div>',
            unsafe_allow_html=True
        )

        result_col1, result_col2 = st.columns(2)

        with result_col1:
            st.metric(
                "Credit Risk Probability",
                f"{risk_percentage:.2f}%"
            )

        with result_col2:
            st.metric(
                "Decision Threshold",
                f"{threshold * 100:.0f}%"
            )

        st.progress(float(probability))

        if prediction == 1:

            st.markdown(f"""
            <div class="result-card high-risk">
                <h1>⚠️ HIGH CREDIT RISK</h1>
                <p>The applicant is predicted to have a higher
                probability of experiencing serious financial delinquency.</p>
                <h2>{risk_percentage:.2f}% Risk Probability</h2>
            </div>
            """, unsafe_allow_html=True)

        else:

            st.markdown(f"""
            <div class="result-card low-risk">
                <h1>✅ LOW CREDIT RISK</h1>
                <p>The applicant is predicted to have a lower
                probability of experiencing serious financial delinquency.</p>
                <h2>{risk_percentage:.2f}% Risk Probability</h2>
            </div>
            """, unsafe_allow_html=True)

        st.caption(
            "This is a machine-learning prediction, not a final lending decision."
        )

        st.success("Analysis completed successfully!")

    except Exception as e:
        st.error(f"Prediction Error: {e}")

# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.markdown("---")

st.markdown("""
<div style="text-align:center; padding:20px; color:#94a3b8;">
    <h4 style="color:#c4b5fd;">CrediVision AI</h4>
    Intelligent Financial Risk Analysis Platform<br>
    Built with Python • Streamlit • XGBoost
</div>
""", unsafe_allow_html=True)