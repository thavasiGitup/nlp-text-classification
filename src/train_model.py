import pandas as pd
import re
import pickle
import nltk
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# Download stopwords
nltk.download("stopwords")
stop_words = set(stopwords.words("english"))

def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z\s]", "", text)
    return " ".join(word for word in text.split() if word not in stop_words)

print("Loading data...")
df = pd.read_csv("data/text_data.csv")
df["clean_text"] = df["text"].apply(clean_text)

X = df["clean_text"]
y = df["label"]

print("Vectorizing text...")
tfidf = TfidfVectorizer(max_features=300)
X_tfidf = tfidf.fit_transform(X)

print("Training model...")
model = LogisticRegression(max_iter=1000)
model.fit(X_tfidf, y)

with open("model.pkl", "wb") as f:
    pickle.dump((model, tfidf), f)

print("Model trained and saved successfully!")
