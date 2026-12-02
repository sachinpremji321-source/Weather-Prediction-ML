
import streamlit as st
import pandas as pd
import pickle

# ---------------- PAGE CONFIGURATION ----------------

st.set_page_config(
    page_title="Weather Prediction System",
    page_icon="🌦️",
    layout="wide"
)

# ---------------- LOAD TRAINED MODEL ----------------

@st.cache_resource
def load_model():
    with open("best_model.pkl", "rb") as file:
        model = pickle.load(file)
    return model

model = load_model()

# ---------------- INITIALIZE HISTORY ----------------

if "history" not in st.session_state:
    st.session_state.history = []

# ---------------- SIDEBAR NAVIGATION ----------------

st.sidebar.title("🌦️ Weather App")
st.sidebar.write("Machine Learning Dashboard")

page = st.sidebar.radio(
    "Navigation",
    ["Home", "Prediction", "Prediction History", "About"]
)

st.sidebar.divider()
st.sidebar.caption("Weather Prediction System")

# ---------------- HOME PAGE ----------------

if page == "Home":

    st.title("🌦️ Weather Type Prediction System")

    st.write(
        "Welcome to the Weather Prediction System. "
        "Predict weather types using Machine Learning."
    )

    st.divider()

    col1, col2, col3 = st.columns(3)

    col1.metric("Input Features", "10")
    col2.metric("Model Status", "Loaded")
    col3.metric(
        "Total Predictions",
        len(st.session_state.history)
    )

    st.divider()

    st.subheader("🌤️ Project Overview")

    st.write("""
    This application predicts weather types based on
    atmospheric and environmental conditions.

    Enter weather details and get a machine learning
    prediction with probability results.
    """)

    st.info("Select Prediction from the sidebar to get started.")

# ---------------- PREDICTION PAGE ----------------

elif page == "Prediction":

    st.title("🌦️ Weather Type Prediction System")

    st.write(
        "Enter the weather conditions below "
        "to predict the weather type."
    )

    st.divider()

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
        )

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

    # ---------------- PREDICTION BUTTON ----------------

    if st.button("🔍 Predict Weather", type="primary"):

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

        try:

            prediction = model.predict(input_data)

            st.subheader("Prediction Result")

            st.success(
                f"🌤️ Predicted Weather Type: {prediction[0]}"
            )

            # SAVE PREDICTION HISTORY

            st.session_state.history.append({
                "Temperature": temperature,
                "Humidity": humidity,
                "Wind Speed": wind_speed,
                "Precipitation": precipitation,
                "Atmospheric Pressure": atmospheric_pressure,
                "UV Index": uv_index,
                "Visibility": visibility,
                "Cloud Cover": cloud_cover,
                "Season": season,
                "Location": location,
                "Predicted Weather": str(prediction[0])
            })

            st.toast("Prediction saved successfully!")

            # PREDICTION PROBABILITIES

            if hasattr(model, "predict_proba"):

                probabilities = model.predict_proba(input_data)[0]

                probability_df = pd.DataFrame({
                    "Weather Type": model.classes_,
                    "Probability (%)": probabilities * 100
                })

                st.subheader("📊 Prediction Probabilities")

                st.bar_chart(
                    probability_df.set_index("Weather Type")
                )

                st.dataframe(
                    probability_df,
                    use_container_width=True
                )

        except Exception as e:

            st.error(f"Prediction error: {e}")

# ---------------- PREDICTION HISTORY PAGE ----------------

elif page == "Prediction History":

    st.title("📜 Prediction History")

    st.write("View your previous weather predictions.")

    if len(st.session_state.history) > 0:

        history_df = pd.DataFrame(
            st.session_state.history
        )

        col1, col2 = st.columns(2)

        col1.metric(
            "Total Predictions",
            len(history_df)
        )

        col2.metric(
            "Weather Types",
            history_df["Predicted Weather"].nunique()
        )

        st.divider()

        st.subheader("Previous Predictions")

        st.dataframe(
            history_df,
            use_container_width=True
        )

        # DOWNLOAD HISTORY

        csv = history_df.to_csv(index=False)

        st.download_button(
            label="⬇️ Download History CSV",
            data=csv,
            file_name="weather_prediction_history.csv",
            mime="text/csv"
        )

        st.divider()

        # CLEAR HISTORY

        if st.button("🗑️ Clear History"):

            st.session_state.history = []

            st.success("Prediction history cleared!")

            st.rerun()

    else:

        st.info(
            "No prediction history available. "
            "Please make a weather prediction first."
        )

# ---------------- ABOUT PAGE ----------------

elif page == "About":

    st.title("📖 About Weather Prediction System")

    st.subheader("🌦️ Project Overview")

    st.write("""
    The Weather Prediction System is a Machine Learning
    project designed to predict weather types based on
    different atmospheric conditions.
    """)

    st.divider()

    st.subheader("🎯 Objectives")

    st.markdown("""
    - Predict weather types using Machine Learning.
    - Analyze different weather conditions.
    - Provide an easy-to-use prediction interface.
    - Display prediction probabilities.
    """)

    st.divider()

    st.subheader("📊 Input Features")

    st.markdown("""
    - Temperature
    - Humidity
    - Wind Speed
    - Precipitation
    - Atmospheric Pressure
    - UV Index
    - Visibility
    - Cloud Cover
    - Season
    - Location
    """)

    st.divider()

    st.subheader("🛠️ Technologies Used")

    st.markdown("""
    - Python
    - Pandas
    - NumPy
    - Scikit-learn
    - Streamlit
    - Matplotlib
    - Seaborn
    """)

    st.divider()

    st.subheader("🚀 Future Scope")

    st.markdown("""
    - Real-time weather data integration.
    - Weather forecasting.
    - Interactive weather visualization.
    - Improved prediction accuracy.
    """)

    st.success(
        "Developed as a Machine Learning project."
    )

# ---------------- FOOTER ----------------

st.sidebar.divider()
st.sidebar.caption("🌦️ Weather Prediction System | ML Project")
