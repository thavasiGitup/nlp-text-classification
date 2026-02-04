import pandas as pd

def load_data(path="data/text_data.csv"):
    print("Reading CSV data...")
    df = pd.read_csv(path)

    if "text" not in df.columns or "label" not in df.columns:
        raise ValueError("File must contain 'text' and 'label' columns")

    X = df["text"].astype(str)
    y = df["label"].astype(str)

    print(f"Loaded {len(df)} rows")
    return X, y
