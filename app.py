import streamlit as st
import numpy as np
import joblib
import tensorflow as tf

# Load saved files
model = tf.keras.models.load_model("score_prediction_model.h5")
scaler = joblib.load("scaler.pkl")
label_encoders = joblib.load("encoders.pkl")

st.title("🏏 IPL Score Prediction App")

# Dropdowns
venue = st.selectbox("Select Venue", label_encoders['venue'].classes_)
batting_team = st.selectbox("Select Batting Team", label_encoders['bat_team'].classes_)
bowling_team = st.selectbox("Select Bowling Team", label_encoders['bowl_team'].classes_)
striker = st.selectbox("Select Striker", label_encoders['batsman'].classes_)
bowler = st.selectbox("Select Bowler", label_encoders['bowler'].classes_)

runs = st.number_input("Current Runs", min_value=0)
wickets = st.number_input("Wickets", min_value=0)
overs = st.number_input("Overs", min_value=0.0)
striker_ind = st.number_input("Striker Indicator (0 or 1)", min_value=0, max_value=1)

if st.button("Predict Score"):

    encoded_venue = label_encoders['venue'].transform([venue])[0]
    encoded_batting_team = label_encoders['bat_team'].transform([batting_team])[0]
    encoded_bowling_team = label_encoders['bowl_team'].transform([bowling_team])[0]
    encoded_striker = label_encoders['batsman'].transform([striker])[0]
    encoded_bowler = label_encoders['bowler'].transform([bowler])[0]

    input_features = [
        encoded_batting_team,
        encoded_bowling_team,
        encoded_venue,
        runs,
        wickets,
        overs,
        striker_ind,
        encoded_striker,
        encoded_bowler
    ]

    input_array = np.array(input_features).reshape(1, -1)
    input_array = scaler.transform(input_array)

    prediction = model.predict(input_array)

    st.success(f"🏏 Predicted Total Score: {int(prediction[0][0])}")