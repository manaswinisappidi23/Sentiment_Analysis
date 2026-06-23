import streamlit as st
import joblib

# Load model and vectorizer
model = joblib.load("sentiment_model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

# Title
st.title("😊 Sentiment Analysis App")

st.write("Enter a review and predict its sentiment.")

# User Input
review = st.text_area("Enter Review")

# Button
if st.button("Analyze Sentiment"):

    if review.strip() == "":
        st.warning("Please enter a review.")
    else:

        review_vector = vectorizer.transform([review])

        prediction = model.predict(review_vector)

        if prediction[0] == "Positive":
            st.success("😊 Positive Sentiment")
        else:
            st.error("😞 Negative Sentiment")