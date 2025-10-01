import streamlit as st
import pandas as pd
import joblib
from geopy.geocoders import Nominatim
from geopy.distance import geodesic
import numpy as np

# Load model, scaler, and features
hybrid_model = joblib.load('hybrid_model/hybrid_model.pkl')
scaler = joblib.load('hybrid_model/scaler.pkl')
selected_features = joblib.load('hybrid_model/selected_features.pkl')

crime_types = [
    'Anti-social behaviour', 'Bicycle theft', 'Burglary', 'Criminal damage and arson',
    'Drugs', 'Other crime', 'Other theft', 'Possession of weapons', 'Public order',
    'Robbery', 'Shoplifting', 'Theft from the person', 'Vehicle crime',
    'Violence and sexual offences'
]

# Center point (London)
center_point = (51.5074, -0.1278)

# Streamlit UI
st.title("Crime Prediction System")
st.write("Enter an address to predict crime type based on location and other factors.")

# Input fields
address = st.text_input("Address (e.g., Buckingham Palace, London, UK)", value="London, UK")
month = st.number_input("Month (1-12)", min_value=1, max_value=12, value=1)

# Geocode address to lat/long
if st.button("Geocode and Predict"):
    try:
        geolocator = Nominatim(user_agent="crime_prediction_app")
        location = geolocator.geocode(address)
        if location:
            latitude = location.latitude
            longitude = location.longitude
            distance = geodesic((latitude, longitude), center_point).km
            st.write(f"Geocoded Location: Lat {latitude}, Long {longitude}, Distance from Center: {distance:.2f} km")

            # Prepare input DataFrame with all selected features
            input_data = pd.DataFrame(0.0, index=[0], columns=selected_features)
            input_data['Month_num'] = month
            input_data['Longitude'] = longitude
            input_data['Latitude'] = latitude
            input_data['Distance_from_center_km'] = distance

            # Bin lat/long based on existing bin ranges
            for feature in selected_features:
                if feature.startswith('Lat_bin__'):
                    parts = feature.split('_')
                    lower = float(parts[2])
                    upper = float(parts[4].rstrip('_'))
                    input_data[feature] = 1 if lower <= latitude < upper else 0
                elif feature.startswith('Long_bin__'):
                    parts = feature.split('_')
                    lower = float(parts[2])
                    upper = float(parts[4].rstrip('_'))
                    input_data[feature] = 1 if lower <= longitude < upper else 0

            # Ensure all numerical columns are present and convert to float
            numerical_cols = ['Longitude', 'Latitude', 'Distance_from_center_km', 'Month_num']
            for col in numerical_cols:
                if col in input_data.columns:
                    input_data[col] = pd.to_numeric(input_data[col], errors='coerce').fillna(0.0)

            # Scale numerical
            input_data[numerical_cols] = scaler.transform(input_data[numerical_cols])

            # Predict
            pred = hybrid_model.predict(input_data)[0]
            crime_type = crime_types[pred]
            st.success(f"Predicted Crime Type: **{crime_type}**")
        else:
            st.error("Invalid address. Please include 'UK' (e.g., 'Buckingham Palace, London, UK') for better results.")
    except Exception as e:
        st.error(f"Prediction failed: {str(e)}")

# Optional: Show model details
if st.checkbox("Show Model Details"):
    st.write("Selected Features:", selected_features.tolist())