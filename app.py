import streamlit as st
import pickle
import numpy as np

# Load model & encoders
model = pickle.load(open("models/model.pkl", "rb"))
encoders = pickle.load(open("models/encoders.pkl", "rb"))

# Page config (WIDE layout = no scrolling)
st.set_page_config(page_title="Employee Performance Predictor", layout="wide")

# Title
st.title("Employee Performance Predictor using Data Analytics")
st.markdown("### HR Analytics Dashboard (Single View)")

# Create layout (LEFT = Inputs, RIGHT = Output)
col1, col2 = st.columns([2, 1])

# ================= LEFT SIDE (INPUTS) =================
with col1:
    st.subheader("Employee Details")

    c1, c2, c3 = st.columns(3)

    with c1:
        education = st.selectbox("Education", ["Bachelors", "Masters", "PHD"])
        age = st.slider("Age", 20, 60)

    with c2:
        joining_year = st.slider("Joining Year", 2010, 2020)
        gender = st.selectbox("Gender", ["Male", "Female"])

    with c3:
        city = st.selectbox("City", ["Bangalore", "Pune", "New Delhi"])
        payment = st.selectbox("Payment Tier", [1, 2, 3])

    c4, c5 = st.columns(2)

    with c4:
        bench = st.selectbox("Ever Benched", ["No", "Yes"])

    with c5:
        experience = st.slider("Experience (Years)", 0, 10)

    predict_btn = st.button("Predict Performance")

# ================= RIGHT SIDE (OUTPUT) =================
with col2:
    st.subheader("Prediction Result")

    # Default message
    result_box = st.empty()
    suggestion_box = st.empty()

# ================= MODEL PROCESS =================

# Encoding
education_enc = encoders['Education'].transform([education])[0]
city_enc = encoders['City'].transform([city])[0]
gender_enc = encoders['Gender'].transform([gender])[0]
bench_enc = encoders['EverBenched'].transform([bench])[0]

input_data = np.array([[
    education_enc,
    joining_year,
    city_enc,
    payment,
    age,
    gender_enc,
    bench_enc,
    experience
]])

# Prediction logic
if predict_btn:
    result = model.predict(input_data)

    if result[0] == 1:
        result_box.error("⚠️ High Risk Employee")
        suggestion_box.info("Improve engagement, training, and compensation")
    else:
        result_box.success("✅ Stable Employee")
        suggestion_box.info("Consider for promotion and retention programs")

# ================= FOOTER =================
st.markdown("---")
st.caption("AI-powered HR Analytics Dashboard | Employee Performance Prediction System")