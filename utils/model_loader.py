import os
import numpy as np
import joblib
import streamlit as st

from utils.preprocessing import preprocess

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "emotion_model.pkl")
VECTOR_PATH = os.path.join(BASE_DIR, "models", "vector.pkl")

_ensemble = None
_vectorizer = None

def _load():
    global _ensemble, _vectorizer
    if _ensemble is not None:
        return
    if not os.path.exists(MODEL_PATH) or not os.path.exists(VECTOR_PATH):
        st.error("Model files not found. Run `python models/train_sentiment.py` first.")
        st.stop()
    try:
        _ensemble = joblib.load(MODEL_PATH)
        _vectorizer = joblib.load(VECTOR_PATH)
    except Exception as e:
        st.error(f"Failed to load model: {e}. Retrain with `python models/train_sentiment.py`")
        st.stop()

def predict(text):
    _load()
    cleaned = preprocess(text)
    if not cleaned:
        return "neutral"
    vec = _vectorizer.transform([cleaned])
    return _ensemble.predict(vec)[0]

def predict_with_confidence(text):
    _load()
    cleaned = preprocess(text)
    if not cleaned:
        return "neutral", 0.0, [("neutral", 1.0)]
    vec = _vectorizer.transform([cleaned])
    pred = _ensemble.predict(vec)[0]
    if hasattr(_ensemble, "predict_proba"):
        proba = _ensemble.predict_proba(vec)[0]
        confidence = float(np.max(proba))
        classes = list(_ensemble.classes_)
        top3_idx = np.argsort(proba)[::-1][:3]
        top3 = [(classes[i], float(proba[i])) for i in top3_idx]
    else:
        confidence = 0.0
        top3 = [(pred, 1.0)]
    return pred, confidence, top3
