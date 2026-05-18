import streamlit as st
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
import xgboost as xgb

st.set_page_config(page_title="Loan Risk Analyzer", layout="wide")
st.title("🏦 Loan Default Risk Analyzer")

@st.cache_resource
def train_model():
    np.random.seed(42)
    n_samples = 1000
    X = np.random.rand(n_samples, 6)
    X[:, 0] = X[:, 0] * 50000 + 5000
    X[:, 1] = X[:, 1] * 100000 + 20000
    X[:, 2] = X[:, 2]
    X[:, 3] = X[:, 3] * 150 + 550
    X[:, 4] = X[:, 4] * 30
    X[:, 5] = X[:, 5] * 10 + 5
    
    y = ((X[:, 2] > 0.5) | (X[:, 3] < 600)).astype(int)
    y[np.random.choice(n_samples, size=int(0.15*n_samples), replace=False)] = 1
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    model = xgb.XGBClassifier(n_estimators=50, max_depth=5, random_state=42)
    model.fit(X_scaled, y)
    
    return model, scaler

model, scaler = train_model()

col1, col2 = st.columns([2, 1])
with col1:
    st.subheader("💰 Enter Your Information")
    loan_amount = st.slider("Loan Amount ($)", 5000, 100000, 15000, 1000)
    annual_income = st.slider("Annual Income ($)", 20000, 200000, 65000, 5000)
    debt_to_income = st.slider("Debt-to-Income Ratio", 0.0, 1.0, 0.35, 0.05)
    credit_score = st.slider("Credit Score", 300, 850, 700, 10)
    employment_years = st.slider("Years at Current Job", 0, 50, 5, 1)
    interest_rate = st.slider("Desired Interest Rate (%)", 2.0, 15.0, 8.0, 0.5)
    
    if st.button("📈 Analyze Loan Risk", use_container_width=True):
        features = np.array([[loan_amount/50000, annual_income/100000, debt_to_income, credit_score/150, employment_years/30, interest_rate/10]])
        features_scaled = scaler.transform(features)
        default_risk = model.predict_proba(features_scaled)[0][1]
        
        if default_risk < 0.2:
            risk_tier = "✅ LOW RISK"
        elif default_risk < 0.5:
            risk_tier = "⚠️ MODERATE RISK"
        else:
            risk_tier = "🔴 HIGH RISK"
        
        st.markdown("---")
        col_risk, col_score = st.columns(2)
        with col_risk:
            st.metric("Risk Level", risk_tier)
        with col_score:
            st.metric("Default Probability", f"{default_risk:.1%}")
        
        st.markdown("---")
        col_amount, col_income, col_dti = st.columns(3)
        with col_amount:
            st.metric("Loan Amount", f"${loan_amount:,.0f}")
        with col_income:
            st.metric("Annual Income", f"${annual_income:,.0f}")
        with col_dti:
            st.metric("Debt-to-Income", f"{debt_to_income:.1%}")

with col2:
    st.subheader("📊 Risk Scale")
    st.write("🟢 **Low**: 0-20%")
    st.write("🟡 **Moderate**: 20-50%")
    st.write("🔴 **High**: 50-100%")
