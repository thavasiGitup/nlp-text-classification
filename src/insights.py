import pickle
import os

# Get project root directory
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "model.pkl")

def predict_text(text):
    with open(MODEL_PATH, "rb") as f:
        model, tfidf = pickle.load(f)

    vector = tfidf.transform([text])
    prediction = model.predict(vector)

    return prediction[0]
