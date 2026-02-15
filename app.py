import streamlit as st
import pickle
import numpy as np

# Load saved model and scaler
model = pickle.load(open("log_model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

st.title("Titanic Survival Prediction App")

st.write("Enter passenger details:")

# User Inputs
pclass = st.selectbox("Passenger Class", [1, 2, 3])
sex = st.selectbox("Sex (0 = Female, 1 = Male)", [0, 1])
age = st.number_input("Age", min_value=0, max_value=100, value=25)
sibsp = st.number_input("Siblings/Spouses Aboard", min_value=0, value=0)
parch = st.number_input("Parents/Children Aboard", min_value=0, value=0)
fare = st.number_input("Fare", min_value=0.0, value=10.0)

if st.button("Predict"):

    input_data = np.array([[pclass, sex, age, sibsp, parch, fare]])

    input_scaled = scaler.transform(input_data)

    prediction = model.predict(input_scaled)

    if prediction[0] == 1:
        st.success("Passenger Survived 🚢")
    else:
        st.error("Passenger Did Not Survive ❌")
