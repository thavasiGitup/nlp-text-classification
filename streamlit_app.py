import streamlit as st
import pickle
import os
import sys

# Fix path
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(BASE_DIR)

from src.insights import predict_text

st.set_page_config(page_title="Sentiment Analysis App", layout="centered")

st.title("🧠 NLP Sentiment Analysis")
st.write("Enter a sentence and predict sentiment")

text = st.text_area("Enter text here:")

if st.button("Predict"):
    if text.strip() == "":
        st.warning("Please enter some text")
    else:
        result = predict_text(text)
        st.success(f"Prediction: **{result.upper()}**")
 