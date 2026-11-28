
import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="FlightDelay AI",
    page_icon="✈️",
    layout="wide"
)


@st.cache_resource
def load_model():
    data = joblib.load("model/flight_delay_model.pkl")
    return data["preprocessor"], data["model"]


try:
    preprocessor, model = load_model()
except Exception as e:
    st.error(f"Model loading failed: {e}")
    st.stop()

st.title("✈️ FlightDelay AI")
st.subheader("Flight Departure Delay Prediction")
st.write("Predict the probability of a departure delay of 15 minutes or more.")

st.divider()

st.header("Enter Flight Information")

col1, col2 = st.columns(2)

with col1:
    month = st.selectbox("Month", range(1, 13))
    day = st.number_input("Day", 1, 31, 15)
    day_of_week = st.selectbox("Day of Week", range(1, 8))
    airline = st.text_input("Airline Code", "AA")
    origin = st.text_input("Origin Airport", "JFK")

with col2:
    destination = st.text_input("Destination Airport", "LAX")
    distance = st.number_input("Distance (miles)", 1, 10000, 2475)
    hour = st.slider("Departure Hour", 0, 23, 10)
    minute = st.selectbox("Departure Minute", [0, 15, 30, 45])

if st.button("Predict Flight Delay", type="primary"):
    flight = pd.DataFrame([{
        "MONTH": month,
        "DAY": day,
        "DAY_OF_WEEK": day_of_week,
        "AIRLINE": airline.upper(),
        "ORIGIN_AIRPORT": origin.upper(),
        "DESTINATION_AIRPORT": destination.upper(),
        "DISTANCE": distance,
        "DEPARTURE_HOUR": hour,
        "DEPARTURE_MINUTE": minute
    }])

    try:
        prepared = preprocessor.transform(flight)
        probability = model.predict_proba(prepared)[0][1]

        st.divider()
        st.header("Prediction Result")
        st.metric("Probability of Delay", f"{probability * 100:.1f}%")

        if probability >= 0.60:
            st.error("🔴 High Delay Risk")
        elif probability >= 0.30:
            st.warning("🟠 Medium Delay Risk")
        else:
            st.success("🟢 Low Delay Risk")

        st.caption("Educational prediction based on a model trained on historical flight data.")

    except Exception as e:
        st.error(f"Prediction failed: {e}")
