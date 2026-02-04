print("EVALUATE FILE STARTED")

import os
import sys
import pickle
from sklearn.metrics import classification_report

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_DIR)

from src.data_preprocessing import load_data

def evaluate():
    print("Loading data...")
    X, y = load_data()

    model_path = os.path.join(BASE_DIR, "model.pkl")
    print("Loading model from:", model_path)

    with open(model_path, "rb") as f:
        model, tfidf = pickle.load(f)

    print("Transforming text...")
    X_tfidf = tfidf.transform(X)

    print("Predicting...")
    y_pred = model.predict(X_tfidf)

    print("\n📊 MODEL EVALUATION RESULT")
    print("--------------------------------")
    print(classification_report(y, y_pred))

if __name__ == "__main__":
    evaluate()
