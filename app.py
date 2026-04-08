import streamlit as st
import pickle
import numpy as np

# Load model
model = pickle.load(open('model.pkl','rb'))
scaler = pickle.load(open('scaler.pkl','rb'))

st.title("Titanic Survival Prediction")

# Inputs
pclass = st.selectbox("Passenger Class", [1,2,3])
sex = st.selectbox("Sex (0=Female, 1=Male)", [0,1])
age = st.slider("Age", 1, 80)
sibsp = st.slider("Siblings/Spouses", 0, 5)
parch = st.slider("Parents/Children", 0, 5)
fare = st.number_input("Fare", value=50.0)
embarked = st.selectbox("Embarked (0=C,1=Q,2=S)", [0,1,2])

# Feature engineering
family = sibsp + parch + 1

# Prediction
if st.button("Predict"):
    input_data = np.array([[pclass, sex, age, sibsp, parch, fare, embarked, family]])
    input_scaled = scaler.transform(input_data)
    
    result = model.predict(input_scaled)
    
    if result[0] == 1:
        st.success("Passenger Survived ✅")
    else:
        st.error("Passenger Did Not Survive ❌")