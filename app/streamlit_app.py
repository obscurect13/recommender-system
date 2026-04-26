import os
import streamlit as st
import joblib
import requests

st.set_page_config(page_title="Movie Recommender", layout="centered")

# Read API URL from environment variable (set in docker-compose), fallback to localhost
API_URL = os.getenv("API_URL", "http://localhost:8000/recommend")

# Load movie titles and genre labels from saved artifacts
item_labels = joblib.load("models/item_labels.pkl")
genre_labels = joblib.load("models/genre_labels.pkl")

st.title("🎬 Movie Recommender")

# Movie selection
selected_movies = st.multiselect("Select movies you liked:", item_labels)

# Optional genre filter
genres_filter = st.multiselect("Filter recommendations by genre (optional):", genre_labels)

if st.button("Recommend"):
    if not selected_movies:
        st.warning("Please select at least one movie!")
    else:
        response = requests.post(API_URL, json={
            "selected_movies": selected_movies,
            "genres_filter": genres_filter if genres_filter else None
        })

        if response.status_code == 200:
            result = response.json()
            st.write("### You might also like:")
            for title in result['recommendations']:
                st.write(f"- {title}")
        else:
            st.error(f"API Error {response.status_code}: {response.text}")
