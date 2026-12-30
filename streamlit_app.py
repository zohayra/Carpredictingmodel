import streamlit as st
import pandas as pd
import streamlit as st

# 1. Load the trained model
mlr_model = joblib.load("car_price_model.pkl")

st.set_page_config(page_title="Car Price Predictor", page_icon="🚗")
st.title("🚗 Car Price Predictor - Using Linear Regression Model")
st.write("Enter the vehicle details below to estimate its price.")

# 2. Create input widgets matching your dataset columns
col1, col2 = st.columns(2)

with col1:
    make = st.selectbox("Make", ["Toyota", "Suzuki", "Honda", "KIA", "Nissan", "Daihatsu", "Hyundai", "Changan", "Mercedes" ])  # Add all makes from your dataset
    city = st.selectbox("City", ["Karachi", "Lahore", "Islamabad", "Peshawar", "Quetta", "Faisalabad", "Rawalpindi", "Sargodha", "Sialkot", "Multan"])  # Add all cities
    body = st.selectbox("Body Type", ["Sedan", "Hatchback", "SUV", "Crossover", "Mini Van", "Compact Sedan"])  # Add all body types
    fuel = st.selectbox("Fuel Type", ["Petrol", "Diesel", "Hybrid", "CNG"])

with col2:
    transmission = st.selectbox("Transmission", ["Automatic", "Manual"])
    vehicle_age = st.number_input("Vehicle Age (Years)", min_value=0, max_value=50, value=3)
    mileage = st.number_input("Mileage (km)", min_value=0, max_value=1000000, value=45000, step=1000)
    engine = st.number_input("Engine Capacity (cc)", min_value=500, max_value=6000, value=1300, step=100)

# 3. Predict when the button is clicked
if st.button("Predict Price", type="primary"):
    input_df = pd.DataFrame([{
        "vehicle_age": vehicle_age,
        "mileage": mileage,
        "engine": engine,
        "city": city,
        "make": make,
        "transmission": transmission,
        "fuel": fuel,
        "body": body
    }])

    try:
        prediction = model.predict(input_df)[0]
        st.success(f"Estimated Price: PKR {prediction:,.0f}")
    except Exception as e:
        st.error(f"Prediction failed: {e}")
