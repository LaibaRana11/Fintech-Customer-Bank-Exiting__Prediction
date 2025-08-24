import streamlit as st
import numpy as np
import tensorflow as tf
import pandas as pd
import pickle

from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder

st.set_page_config(page_title="Bank Churn Prediction", page_icon="🏦", layout="centered")
st.title("Fintech Customer Bank Exiting Prediction")

# --- Load model & preprocessors once via cache ---
@st.cache_resource
def load_model_and_resources():
    model = tf.keras.models.load_model('model.h5')
    with open('label_encoder_gender.pkl', 'rb') as f:
        lbl_enc = pickle.load(f)
    with open('onehot_encoder_geo.pkl', 'rb') as f:
        geo_enc = pickle.load(f)
    with open('scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
    return model, lbl_enc, geo_enc, scaler

model, label_encoder_gender, onehot_encoder_geo, scaler = load_model_and_resources()

# --- User Inputs ---
geography = st.selectbox("Geography", onehot_encoder_geo.categories_[0])
gender = st.selectbox("Gender", label_encoder_gender.classes_)
age = st.slider("Age", 18, 92, value=30)
credit_score = st.number_input("Credit Score", min_value=300, max_value=900, step=1, value=600)
balance = st.number_input("Balance", min_value=0.0, step=100.0)
estimated_salary = st.number_input("Estimated Salary", min_value=0.0, step=100.0)
tenure = st.slider("Tenure", 0, 10, value=3)
num_of_products = st.slider("Number of Products", 1, 4, value=1)
has_cr_card = st.selectbox("Has Credit Card", [0, 1])
is_active_member = st.selectbox("Is Active Member", [0, 1])

# --- Prediction logic wrapped in button with spinner ---
if st.button("Predict Churn"):
    input_df = pd.DataFrame({
        'CreditScore': [credit_score],
        'Gender': [label_encoder_gender.transform([gender])[0]],
        'Age': [age],
        'Tenure': [tenure],
        'Balance': [balance],
        'NumOfProducts': [num_of_products],
        'HasCrCard': [has_cr_card],
        'IsActiveMember': [is_active_member],
        'EstimatedSalary': [estimated_salary]
    })

    geo_encoded = onehot_encoder_geo.transform([[geography]]).toarray()
    geo_df = pd.DataFrame(geo_encoded, columns=onehot_encoder_geo.get_feature_names_out(["Geography"]))
    input_df = pd.concat([input_df.reset_index(drop=True), geo_df], axis=1)

    input_scaled = scaler.transform(input_df)

    with st.spinner("Predicting churn probability..."):
        proba = float(model.predict(input_scaled)[0][0])

    st.write(f"**Churn Probability:** {proba:.2f}")

    if proba > 0.5:
        st.error("🔴 The customer is likely to leave the bank.")
    else:
        st.success("🟢 The customer is likely to stay.")

    # Optionally, display expanded input summary
    with st.expander("View input features"):
        st.json(input_df.to_dict(orient="records")[0])
