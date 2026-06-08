import streamlit as st
import pandas as pd
import joblib

# =========================
# LOAD MODEL
# =========================

saved_model = joblib.load("stress_model.pkl")

# CHECK MODEL TYPE
if isinstance(saved_model, dict):

    model = saved_model["model"]
    preprocessor = saved_model["preprocessor"]
    is_naive_bayes = True

else:

    model = saved_model
    is_naive_bayes = False

# =========================
# PAGE TITLE
# =========================

st.title("Stress Detection Using Machine Learning")

st.write(
    "Fill the survey details below to predict stress level."
)

# =========================
# INPUTS
# =========================

gender = st.selectbox("Gender", ["Male", "Female"])


occupation = st.selectbox(
    "Occupation",
    ["Corporate", "Student", "Business", "Housewife", "Others"]
)

self_employed = st.selectbox(
    "Self Employed",
    ["Yes", "No", "Unknown"]
)

family_history = st.selectbox(
    "Family History",
    ["Yes", "No"]
)

treatment = st.selectbox(
    "Treatment",
    ["Yes", "No"]
)

days_indoors = st.selectbox(
    "Days Indoors",
    ["1-14 days", "15-30 days", "31-60 days", "More than 2 months"]
)

changes_habits = st.selectbox(
    "Changes Habits",
    ["Yes", "No", "Maybe"]
)

mental_health_history = st.selectbox(
    "Mental Health History",
    ["Yes", "No", "Maybe"]
)

mood_swings = st.selectbox(
    "Mood Swings",
    ["Low", "Medium", "High"]
)

coping_struggles = st.selectbox(
    "Coping Struggles",
    ["Yes", "No"]
)

work_interest = st.selectbox(
    "Work Interest",
    ["Yes", "No"]
)

social_weakness = st.selectbox(
    "Social Weakness",
    ["Yes", "No"]
)

mental_health_interview = st.selectbox(
    "Mental Health Interview",
    ["Yes", "No", "Maybe"]
)

care_options = st.selectbox(
    "Care Options",
    ["Yes", "No", "Not sure"]
)

# =========================
# PREDICTION
# =========================

if st.button("Predict Stress"):

    input_data = pd.DataFrame([{
        "Gender": gender,
        "Occupation": occupation,
        "self_employed": self_employed,
        "family_history": family_history,
        "treatment": treatment,
        "Days_Indoors": days_indoors,
        "Changes_Habits": changes_habits,
        "Mental_Health_History": mental_health_history,
        "Mood_Swings": mood_swings,
        "Coping_Struggles": coping_struggles,
        "Work_Interest": work_interest,
        "Social_Weakness": social_weakness,
        "mental_health_interview": mental_health_interview,
        "care_options": care_options
    }])

    # PREDICTION

    if is_naive_bayes:

        processed_data = preprocessor.transform(input_data).toarray()

        prediction = model.predict(processed_data)

    else:

        prediction = model.predict(input_data)

    # OUTPUT

    st.subheader("Prediction Result")

    if prediction[0] == "Yes":

        st.error("Stress Detected")

    else:

        st.success("No Stress Detected")
