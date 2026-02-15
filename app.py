import streamlit as st
import pickle
import numpy as np

# Load model and scaler
model = pickle.load(open("log_model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

st.title("Titanic Survival Prediction App")

st.write("Enter Passenger Details")

# Inputs
pclass = st.selectbox("Passenger Class", [1, 2, 3])
sex = st.selectbox("Sex", ["Male", "Female"])
age = st.number_input("Age", min_value=0, max_value=100, value=25)
sibsp = st.number_input("Siblings/Spouses Aboard", min_value=0, value=0)
parch = st.number_input("Parents/Children Aboard", min_value=0, value=0)
fare = st.number_input("Fare", min_value=0.0, value=10.0)
embarked = st.selectbox("Embarked", ["C", "Q", "S"])

# Convert categorical values

# Sex encoding (based on your LabelEncoder)
# Check: if Female was 0 and Male was 1 during training
sex_encoded = 1 if sex == "Male" else 0

# One-hot encoding for Embarked
embarked_q = 1 if embarked == "Q" else 0
embarked_s = 1 if embarked == "S" else 0

if st.button("Predict"):

    # IMPORTANT: Order must match training order
    input_data = np.array([[pclass,
                            sex_encoded,
                            age,
                            sibsp,
                            parch,
                            fare,
                            embarked_q,
                            embarked_s]])

    # Scale input
    input_scaled = scaler.transform(input_data)

    # Predict
    prediction = model.predict(input_scaled)

    if prediction[0] == 1:
        st.success("Passenger Survived 🚢")
    else:
        st.error("Passenger Did Not Survive ❌")
