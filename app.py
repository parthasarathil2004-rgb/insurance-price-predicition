import streamlit as st
import pandas as pd
import numpy as np
import pickle
from sklearn.preprocessing import MinMaxScaler

# Load model
with open("gb_model.pkl", "rb") as file:
    model = pickle.load(file)

# Create scaler
scaler = MinMaxScaler()

# Title
st.title("Insurance Premium Price Prediction App")
st.write("Enter your details below and click Predict.")

# Inputs
age = st.number_input("Age", min_value=1, max_value=100, value=20)
gender = st.selectbox("Gender", ("male", "female"))
bmi = st.number_input("BMI", min_value=10.0, max_value=60.0, value=25.0)
smoker = st.selectbox("Smoker", ("yes", "no"))
children = st.number_input("Children", min_value=0, max_value=10, value=0)
region = st.selectbox(
    "Region",
    ("northeast", "northwest", "southeast", "southwest")
)

# Convert categorical values
smoker = 1 if smoker == "yes" else 0

region_dict = {
    "northeast": 0,
    "northwest": 1,
    "southeast": 2,
    "southwest": 3
}
region = region_dict[region]

sex_male = 1 if gender == "male" else 0
sex_female = 1 if gender == "female" else 0

# Create input dataframe
input_features = pd.DataFrame(
    {
        "age": [age],
        "bmi": [bmi],
        "children": [children],
        "Smoker": [smoker],
        "sex_male": [sex_male],
        "sex_female": [sex_female],
        "Region": [region]
    }
)

# Scale numerical columns
input_features[["age", "bmi"]] = scaler.fit_transform(
    input_features[["age", "bmi"]]
)

# Predict
if st.button("Predict"):
    try:
        # Rearrange columns in exact training order
        input_features = input_features[model.feature_names_in_]

        prediction = model.predict(input_features)
        output = round(float(np.exp(prediction[0])), 2)

        st.success(f"Estimated Insurance Premium Price: ₹ {output}")

    except Exception as e:
        st.error(f"Prediction Error: {e}")