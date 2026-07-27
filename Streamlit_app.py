"""
app.py
-------
Streamlit web app for the Used Car Price Prediction project.

Run locally:
    streamlit run app.py

Deploy on Streamlit Community Cloud:
    1. Push this whole folder to a public GitHub repo (include car_price_model.pkl,
       car_data.csv, requirements.txt, app.py).
    2. Go to https://share.streamlit.io -> "New app" -> select your repo/branch
       -> set main file path to app.py -> Deploy.
"""

import joblib
import numpy as np
import pandas as pd
import streamlit as st

# -----------------------------------------------------------------
# Page config
# -----------------------------------------------------------------
st.set_page_config(
    page_title="Car Price Predictor",
    page_icon="🚗",
    layout="centered",
)

# -----------------------------------------------------------------
# Load model (cached so it only loads once per session)
# -----------------------------------------------------------------
@st.cache_resource
def load_model():
    saved = joblib.load("car_price_model.pkl")
    return saved["pipeline"], saved["metadata"]

pipeline, meta = load_model()

# -----------------------------------------------------------------
# Header
# -----------------------------------------------------------------
st.title("🚗 Used Car Price Predictor")
st.write(
    "Estimate the resale value of a used car based on its brand, age, "
    "mileage, fuel type, and other specs. Powered by a Random Forest "
    "model trained on used-car listing data."
)

with st.expander("ℹ️ About this model"):
    st.markdown(f"""
    - **Model**: Random Forest Regressor
    - **R² score** on held-out test data: `{meta['r2']:.3f}`
    - **Mean Absolute Error**: ₹{meta['mae']:,.0f}
    - Trained on {len(meta['brand_options'])} car brands and thousands of listings.
    """)

st.divider()

# -----------------------------------------------------------------
# Input form
# -----------------------------------------------------------------
st.subheader("Enter Car Details")

col1, col2 = st.columns(2)

with col1:
    brand = st.selectbox("Brand", meta["brand_options"])
    year = st.slider("Manufacturing Year", 2000, meta["current_year"], 2018)
    km_driven = st.number_input("Kilometers Driven", min_value=0, max_value=400000, value=40000, step=1000)
    fuel = st.selectbox("Fuel Type", meta["fuel_options"])
    transmission = st.selectbox("Transmission", meta["transmission_options"])

with col2:
    owner = st.selectbox("Ownership", meta["owner_options"])
    seller_type = st.selectbox("Seller Type", meta["seller_type_options"])
    engine_cc = st.number_input("Engine Capacity (cc)", min_value=600, max_value=5000, value=1200, step=100)
    max_power_bhp = st.number_input("Max Power (bhp)", min_value=30.0, max_value=400.0, value=85.0, step=1.0)
    mileage_kmpl = st.number_input("Mileage (km/l)", min_value=3.0, max_value=35.0, value=18.0, step=0.5)

seats = st.select_slider("Seats", options=[2, 4, 5, 6, 7, 8], value=5)

st.divider()

# -----------------------------------------------------------------
# Prediction
# -----------------------------------------------------------------
if st.button("🔮 Predict Price", use_container_width=True, type="primary"):
    car_age = meta["current_year"] - year

    input_df = pd.DataFrame([{
        "car_age": car_age,
        "km_driven": km_driven,
        "engine_cc": engine_cc,
        "max_power_bhp": max_power_bhp,
        "mileage_kmpl": mileage_kmpl,
        "seats": seats,
        "brand": brand,
        "fuel": fuel,
        "seller_type": seller_type,
        "transmission": transmission,
        "owner": owner,
    }])

    predicted_price = pipeline.predict(input_df)[0]
    low = predicted_price * 0.9
    high = predicted_price * 1.1

    st.success(f"### Estimated Price: ₹{predicted_price:,.0f}")
    st.caption(f"Likely range: ₹{low:,.0f} — ₹{high:,.0f}")

    st.write("**Input summary:**")
    st.dataframe(input_df, use_container_width=True, hide_index=True)

st.divider()
st.caption(
    "⚠️ This tool provides an estimate based on a trained ML model using "
    "synthetic/sample data patterns. For real-world use, retrain on an "
    "actual market dataset (e.g. CarDekho / Kaggle used-car data) for "
    "accurate local pricing."
)
