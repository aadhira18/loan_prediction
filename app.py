import streamlit as st
import pandas as pd
import pickle

# Page config
st.set_page_config(page_title="Loan Predictor", layout="centered")

# Custom CSS
st.markdown("""
    <style>
    .main {
        background-color: #f5f7fa;
    }
    .title {
        text-align: center;
        font-size: 40px;
        font-weight: bold;
        color: #2c3e50;
    }
    .subtitle {
        text-align: center;
        color: gray;
        margin-bottom: 20px;
    }
    .card {
        background-color: white;
        padding: 20px;
        border-radius: 15px;
        box-shadow: 0px 0px 10px rgba(0,0,0,0.1);
        margin-bottom: 20px;
    }
    </style>
""", unsafe_allow_html=True)

# Load model
with open("model.pkl", "rb") as f:
    model, model_columns = pickle.load(f)

# Title
st.markdown('<div class="title">🏦 Loan Approval System</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">AI-powered decision support</div>', unsafe_allow_html=True)

# ===== INPUT SECTIONS =====

st.markdown('<div class="card">', unsafe_allow_html=True)
st.subheader("👤 Personal Details")

col1, col2 = st.columns(2)
with col1:
    dependents = st.number_input("Dependents", 0, 10)
    education = st.selectbox("Education", ["Graduate", "Not Graduate"])

with col2:
    self_emp = st.selectbox("Self Employed", ["Yes", "No"])
st.markdown('</div>', unsafe_allow_html=True)

st.markdown('<div class="card">', unsafe_allow_html=True)
st.subheader("💰 Financial Details")

col1, col2 = st.columns(2)
with col1:
    income = st.number_input("Annual Income", 0)
    loan_amount = st.number_input("Loan Amount", 0)
    cibil = st.number_input("CIBIL Score", 300, 900)

with col2:
    loan_term = st.number_input("Loan Term", 0)
    bank_assets = st.number_input("Bank Assets", 0)

st.markdown('</div>', unsafe_allow_html=True)

st.markdown('<div class="card">', unsafe_allow_html=True)
st.subheader("🏠 Assets")

col1, col2 = st.columns(2)
with col1:
    res_assets = st.number_input("Residential Assets", 0)
    lux_assets = st.number_input("Luxury Assets", 0)

with col2:
    com_assets = st.number_input("Commercial Assets", 0)

st.markdown('</div>', unsafe_allow_html=True)

# ===== PREDICTION =====

if st.button("🚀 Predict Loan Status"):

    input_data = {
        'no_of_dependents': [dependents],
        'income_annum': [income],
        'loan_amount': [loan_amount],
        'loan_term': [loan_term],
        'cibil_score': [cibil],
        'residential_assets_value': [res_assets],
        'commercial_assets_value': [com_assets],
        'luxury_assets_value': [lux_assets],
        'bank_asset_value': [bank_assets],
        'education': [education],
        'self_employed': [self_emp]
    }

    input_df = pd.DataFrame(input_data)

    input_df = pd.get_dummies(input_df, drop_first=True)
    input_df = input_df.reindex(columns=model_columns, fill_value=0)

    prediction = model.predict(input_df)

    st.markdown("---")

    if prediction[0] == 1:
        st.success("✅ Loan Approved")
        st.balloons()
    else:
        st.error("❌ Loan Rejected")