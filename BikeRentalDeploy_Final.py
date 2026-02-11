#!/usr/bin/env python
# coding: utf-8

# In[1]:


import streamlit as st
import pickle
import pandas as pd
import warnings
warnings.filterwarnings("ignore")


# In[2]:


### Load Trained Model
with open("bike_model.pkl", "rb") as file:
    model = pickle.load(file)


# In[3]:


### Page and Title
st.set_page_config(page_title="Bike Rental Demand Prediction", layout="wide")

st.title("🏍️ Bike Rental Demand Prediction")
st.write("Predict total bike rentals using machine learning")


# In[2]:


def user_input_variables():

    season_map = {
        "Spring": 1,
        "Summer": 2,
        "Fall": 3,
        "Winter": 4
    }

    season_label = st.sidebar.selectbox("Season", list(season_map.keys()))
    season = season_map[season_label]

    year_map = {
        "2011": 0,
        "2012": 1
    }

    year_label = st.sidebar.selectbox("Year", list(year_map.keys()))
    yr = year_map[year_label]

    mnth = st.sidebar.slider("Month", 1, 12, 6)
    hr = st.sidebar.slider("Hour", 0, 23, 12)

    holiday_label = st.sidebar.selectbox("Holiday", ["No", "Yes"])
    holiday = 1 if holiday_label == "Yes" else 0

    weekday_map = {
        "Sunday": 0,
        "Monday": 1,
        "Tuesday": 2,
        "Wednesday": 3,
        "Thursday": 4,
        "Friday": 5,
        "Saturday": 6
    }

    weekday_label = st.sidebar.selectbox("Weekday", list(weekday_map.keys()))
    weekday = weekday_map[weekday_label]

    workingday_label = st.sidebar.selectbox("Working Day", ["No", "Yes"])
    workingday = 1 if workingday_label == "Yes" else 0

    weather_map = {
        "Clear": 1,
        "Mist": 2,
        "Light Snow": 3,
        "Heavy Rain": 4
    }

    weather_label = st.sidebar.selectbox("Weather Situation", list(weather_map.keys()))
    weathersit = weather_map[weather_label]

    temp = st.sidebar.slider("Temperature (Normalized)", 0.0, 1.0, 0.30, 0.01)
    hum = st.sidebar.slider("Humidity (Normalized)", 0.0, 1.0, 0.50, 0.01)
    windspeed = st.sidebar.slider("Windspeed (Normalized)", 0.0, 1.0, 0.10, 0.01)

    data = {
        'season': season,
        'yr': yr,
        'mnth': mnth,
        'hr': hr,
        'holiday': holiday,
        'weekday': weekday,
        'workingday': workingday,
        'weathersit': weathersit,
        'temp': temp,
        'hum': hum,
        'windspeed': windspeed
    }

    return pd.DataFrame(data, index=[0])


# In[5]:


### Get User Input
df = user_input_variables()

st.subheader("Input Features")
st.dataframe(df, use_container_width=True)


# In[6]:


### Prediction
if st.button("Predict Bike Rentals"):
    prediction = model.predict(df)

    st.subheader("Predicted Bike Rentals")
    st.success(f"🚴 {int(prediction[0])}")


# In[ ]:




