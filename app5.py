
import streamlit as st
import pandas as pd
import pickle

# Page configuration
st.set_page_config(
    page_title="Weather Prediction System",
    page_icon="🌦️",
    layout="wide"
)

# Load trained model
with open("best_model.pkl", "rb") as file:
    model = pickle.load(file)

# Application title
st.title("🌦️ Weather Type Prediction System")

st.write(
    "Enter the weather conditions below "
    "to predict the weather type."
)

st.divider()

# Input section
st.subheader("Enter Weather Details")

col1, col2 = st.columns(2)

with col1:

    temperature = st.number_input(
        "Temperature (°C)",
        value=25.0
    )

    humidity = st.number_input(
        "Humidity (%)",
        min_value=0.0,
        max_value=100.0,
        value=50.0
    )

    wind_speed = st.number_input(
        "Wind Speed",
        min_value=0.0,
        value=10.0
    )

    precipitation = st.number_input(
        "Precipitation (%)",
        min_value=0.0,
        max_value=100.0,
        value=10.0
    )

    atmospheric_pressure = st.number_input(
        "Atmospheric Pressure",
        value=1013.0
    )

with col2:

    uv_index = st.number_input(
        "UV Index",
        min_value=0.0,
        value=5.0

    visibility = st.number_input(
        "Visibility (km)",
        min_value=0.0,
        value=8.0
    )

    cloud_cover = st.selectbox(
        "Cloud Cover",
        ["clear", "partly cloudy", "overcast"]
    )

    season = st.selectbox(
        "Season",
        ["Spring", "Summer", "Autumn", "Winter"]
    )

    location = st.selectbox(
        "Location",
        ["coastal", "inland", "mountain"]
    )

st.divider()

# Prediction button
if st.button("Predict Weather", type="primary"):

    input_data = pd.DataFrame([{
        "Temperature": temperature,
        "Humidity": humidity,
        "Wind Speed": wind_speed,
        "Precipitation (%)": precipitation,
        "Atmospheric Pressure": atmospheric_pressure,
        "UV Index": uv_index,
        "Visibility (km)": visibility,
        "Cloud Cover": cloud_cover,
        "Season": season,
        "Location": location
    }])

    # Prediction
    prediction = model.predict(input_data)

    st.subheader("Prediction Result")

    st.success(
        f"Predicted Weather Type: {prediction[0]}"
    )

    # Prediction probabilities if supported
    if hasattr(model, "predict_proba"):

        probabilities = model.predict_proba(input_data)[0]

        probability_df = pd.DataFrame({
            "Weather Type": model.classes_,
            "Probability (%)": probabilities * 100
        })

        st.subheader("Prediction Probabilities")

        st.bar_chart(
            probability_df.set_index("Weather Type")
        )
