import re
import numpy as np
import pandas as pd
import joblib
from sentence_transformers import SentenceTransformer

import sys, types
if sys.platform == "win32":
    sys.modules["fcntl"] = types.SimpleNamespace()


MODEL_PATH = "models/transaction_model.pkl"
EMB_PATH = "models/embedding_model"

# Load once (module-level)
clf = joblib.load(MODEL_PATH)
embed_model = SentenceTransformer(EMB_PATH)

def clean_text(text: str) -> str:
    text = str(text).upper()
    text = re.sub(r'[^A-Z0-9\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def make_features_single(description: str, amount: float = 0.0, time_str: str = None, date_str: str = None):
    # prepare numeric features: Hour, Weekday
    hour = 0
    weekday = 0
    if time_str:
        try:
            hour = int(pd.to_datetime(time_str, format="%H:%M", errors='coerce').hour or 0)
        except Exception:
            hour = 0
    if date_str:
        try:
            weekday = int(pd.to_datetime(date_str, format="%d-%m-%Y", errors='coerce').weekday() or 0)
        except Exception:
            weekday = 0

    desc_clean = clean_text(description)
    emb = embed_model.encode([desc_clean])  # (1, D)
    numeric = np.array([[amount, hour, weekday]], dtype=float)
    X = np.hstack([emb, numeric])
    return X, desc_clean

def predict_single(description: str, amount: float = 0.0, time_str: str = None, date_str: str = None):
    X, desc_clean = make_features_single(description, amount, time_str, date_str)
    # predict
    pred = clf.predict(X)[0]
    proba = clf.predict_proba(X).max()
    # optionally return class probabilities as dict
    probas = dict(zip(clf.classes_, clf.predict_proba(X)[0].tolist()))
    return {"description": desc_clean, "predicted": pred, "confidence": float(proba), "probas": probas}

def make_features_batch(df: pd.DataFrame):
    """Preprocess a batch of transactions for model prediction."""
    # Clean text
    df['Description_Clean'] = df['Description'].apply(clean_text)

    # Convert date/time features
    df['Hour'] = pd.to_datetime(df['Time'], format="%H:%M", errors='coerce').dt.hour.fillna(0).astype(int)
    df['Weekday'] = pd.to_datetime(df['Date'], format="%d-%m-%Y", errors='coerce').dt.weekday.fillna(0).astype(int)

    # Embed descriptions
    emb = embed_model.encode(df['Description_Clean'].tolist())

    # Combine embeddings + numeric features
    numeric = df[['Amount', 'Hour', 'Weekday']].to_numpy(dtype=float)
    X = np.hstack([emb, numeric])
    return X, df


def predict_batch(df: pd.DataFrame):
    """Predict categories and confidence scores for a DataFrame."""
    X, df_proc = make_features_batch(df)

    preds = clf.predict(X)
    probs = clf.predict_proba(X)
    conf = probs.max(axis=1)

    df_proc['Predicted_Category'] = preds
    df_proc['Confidence'] = conf

    result = df_proc[['Date', 'Time', 'Description', 'Amount', 'Predicted_Category', 'Confidence']].copy()
    
    # Convert time objects to strings for JSON serialization
    result['Time'] = result['Time'].astype(str)
    result['Date'] = result['Date'].astype(str)
    result['Confidence'] = result['Confidence'].apply(lambda x: f"{x:.2%}")
    
    return result

