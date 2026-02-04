import streamlit as st
import pickle
import re
import nltk
from nltk.corpus import stopwords

st.set_page_config(page_title="NLP Text Classifier", layout="centered")

nltk.download("stopwords")
stop_words = set(stopwords.words("english"))

def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z\s]", "", text)
    return " ".join(word for word in text.split() if word not in stop_words)

st.title("🧠 NLP Text Classification App")
st.write("Classify text into **Positive / Negative / Neutral**")

# Load model
try:
    with open("model.pkl", "rb") as f:
        model, tfidf = pickle.load(f)
except:
    st.error("❌ model.pkl not found or empty. Train the model first.")
    st.stop()

text_input = st.text_area("Enter your text here")

if st.button("Predict"):
    if text_input.strip() == "":
        st.warning("Please enter some text")
    else:
        cleaned = clean_text(text_input)
        vector = tfidf.transform([cleaned])
        prediction = model.predict(vector)[0]
        st.success(f"Prediction: **{prediction.upper()}**")
