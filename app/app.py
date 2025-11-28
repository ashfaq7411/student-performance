import streamlit as st
import pandas as pd
import joblib
import os

# --- Page Config ---
st.set_page_config(
    page_title="🎓 Student Performance Prediction",
    page_icon="📊",
    layout="centered",
)

# --- Custom CSS for Styling ---
st.markdown("""
    <style>
    body {
        background: linear-gradient(120deg, #a1c4fd 0%, #c2e9fb 100%);
        color: #000000;
    }
    .main {
        background-color: white;
        border-radius: 20px;
        padding: 2rem;
        box-shadow: 0px 4px 15px rgba(0,0,0,0.2);
    }
    .title {
        text-align: center;
        color: #1a1a1a;
        font-size: 2rem;
        font-weight: 700;
        margin-bottom: 10px;
    }
    .subtitle {
        text-align: center;
        color: #555555;
        font-size: 1rem;
        margin-bottom: 30px;
    }
    </style>
""", unsafe_allow_html=True)

# --- Header Section ---
st.markdown('<div class="title">🎓 Student Performance Prediction</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Enter student details below to predict marks accurately 📈</div>', unsafe_allow_html=True)

# --- Load Model ---
model_path = "../models/student_performance_model.joblib"

if not os.path.exists(model_path):
    st.error("⚠️ Model not found! Please run `main.py` first to train the model.")
else:
    model = joblib.load(model_path)

    # --- Input Fields in Columns ---
    with st.container():
        col1, col2 = st.columns(2)
        with col1:
            hours = st.number_input("📘 Hours Studied per Day", min_value=0.0, max_value=24.0, value=4.0, step=0.5)
            attendance = st.slider("🏫 Attendance (%)", 0, 100, 85)
        with col2:
            assignments = st.number_input("📝 Assignments Submitted", min_value=0, max_value=10, value=8)
            prev_score = st.number_input("📊 Previous Exam Score", min_value=0, max_value=100, value=70)

    # --- Predict Button ---
    if st.button("🚀 Predict Marks", use_container_width=True):
        input_data = pd.DataFrame({
            "Hours_Studied": [hours],
            "Attendance": [attendance],
            "Assignments_Submitted": [assignments],
            "Previous_Score": [prev_score]
        })

        predicted_marks = model.predict(input_data)[0]

        # --- Result Display ---
        st.success(f"🎯 Predicted Marks: **{predicted_marks:.2f} / 100**")

        # Optional: Add message based on performance
        if predicted_marks >= 85:
            st.balloons()
            st.info("🌟 Excellent! Keep up the great work!")
        elif predicted_marks >= 60:
            st.info("👍 Good job! You can improve even more with practice.")
        else:
            st.warning("📚 You may need to focus more on your studies.")

