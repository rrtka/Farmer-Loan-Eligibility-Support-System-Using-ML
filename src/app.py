import streamlit as st
import pandas as pd
import joblib

# Load model and encoders
rf_model = joblib.load("../model/loan_model.pkl")
le_dict = joblib.load("../model/label_encoders.pkl")

st.title("🌾 Farmer Loan Eligibility Support System")
st.markdown("Predict loan eligibility using real financial risk analysis.")

with st.form("loan_form"):
    age = st.number_input("Age", 18, 80, 30)
    education = st.selectbox("Education Level", le_dict["education"].classes_)
    land_size = st.number_input("Land Size (acres)", 0.1, 50.0, 1.0)
    region = st.selectbox("Region", le_dict["region"].classes_)
    crop_type = st.selectbox("Crop Type", le_dict["crop_type"].classes_)
    irrigation = st.selectbox("Irrigation Type", le_dict["irrigation"].classes_)
    soil_index = st.slider("Soil Health Index", 0, 100, 50)
    avg_yield = st.number_input("Average Yield (tons/acre)", 0.1, 10.0, 1.0)
    income = st.number_input("Annual Income (INR)", 5000, 1000000, 50000)
    past_loan = st.selectbox("Past Loan Status", le_dict["past_loan_status"].classes_)
    credit_score = st.slider("Credit Score", 300, 850, 500)
    loan_requested = st.number_input("Loan Requested (INR)", 5000, 1000000, 50000)
    loan_purpose = st.selectbox("Loan Purpose", le_dict["loan_purpose"].classes_)

    submit = st.form_submit_button("Check Eligibility")

if submit:
    # Encode categorical values
    education_enc = le_dict["education"].transform([education])[0]
    region_enc = le_dict["region"].transform([region])[0]
    crop_enc = le_dict["crop_type"].transform([crop_type])[0]
    irrigation_enc = le_dict["irrigation"].transform([irrigation])[0]
    past_loan_enc = le_dict["past_loan_status"].transform([past_loan])[0]
    loan_purpose_enc = le_dict["loan_purpose"].transform([loan_purpose])[0]

    # Feature engineering
    income_per_acre = income / (land_size + 1)
    requested_to_income_ratio = loan_requested / (income + 1)

    # ✅ SAME FEATURE NAME AS TRAINING
    risk_score_continuous = (
        (850 - credit_score) / 550 +
        requested_to_income_ratio +
        (past_loan_enc / max(
            le_dict["past_loan_status"].transform(
                le_dict["past_loan_status"].classes_
            )
        ))
    )

    input_df = pd.DataFrame([{
        "age": age,
        "education": education_enc,
        "land_size_acres": land_size,
        "region": region_enc,
        "crop_type": crop_enc,
        "irrigation": irrigation_enc,
        "soil_health_index": soil_index,
        "avg_yield_t_per_acre": avg_yield,
        "annual_income_inr": income,
        "income_per_acre": income_per_acre,
        "past_loan_status": past_loan_enc,
        "credit_score": credit_score,
        "loan_requested_inr": loan_requested,
        "loan_purpose": loan_purpose_enc,
        "requested_to_income_ratio": requested_to_income_ratio,
        "risk_score_continuous": risk_score_continuous
    }])

    prediction = rf_model.predict(input_df)[0]
    probability = rf_model.predict_proba(input_df)[0][1]

    st.subheader("📊 Prediction Result")
    st.success("✅ Eligible for Loan" if prediction == 1 else "❌ Not Eligible")
    st.info(f"Approval Probability: {probability:.2%}")
