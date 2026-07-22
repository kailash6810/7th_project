"""
Model Loader Module
Loads the trained model and vectorizer, and provides prediction functionality.
"""

import os
import re
import html
import joblib
import pandas as pd
from pathlib import Path

# Path to models directory (one level up from ml-service/)
BASE_DIR = Path(__file__).parent.parent
MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "logistic_regression_model.pkl"
VECTORIZER_PATH = MODEL_DIR / "tfidf_vectorizer.pkl"

# Define stop words manually (matching text_preprocessing.py)
STOP_WORDS = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an",
    "and", "any", "are", "as", "at", "be", "because", "been", "before",
    "being", "below", "between", "both", "but", "by", "can", "did", "do",
    "does", "doing", "down", "during", "each", "few", "for", "from",
    "further", "had", "has", "have", "having", "he", "her", "here", "hers",
    "herself", "him", "himself", "his", "how", "i", "if", "in", "into",
    "is", "it", "its", "itself", "just", "me", "might", "more", "most",
    "must", "my", "myself", "of", "off", "on", "once", "only", "or",
    "other", "our", "ours", "ourselves", "out", "over", "own", "s", "same",
    "she", "should", "some", "such", "t", "than", "that", "the", "their",
    "theirs", "them", "themselves", "then", "there", "these", "they",
    "this", "those", "through", "to", "under", "until", "up", "was", "we",
    "were", "what", "when", "where", "which", "while", "who", "whom",
    "why", "will", "with", "would", "you", "your", "yours", "yourself",
    "yourselves",
}

KEEP_WORDS = {
    "not", "no", "never", "none", "nobody", "nothing", "neither", "nor",
    "very", "really", "so", "too",
}


def clean_text(text):
    """
    Basic text cleaning - MUST match text_preprocessing.py exactly.
    """
    if pd.isna(text):
        return ""

    text = str(text).lower()
    text = html.unescape(text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"@\w+", "<user>", text)
    text = re.sub(r"http\S+|www\S+", "<url>", text)
    text = re.sub(r"#", "", text)
    text = re.sub(r"[^\w\s!?.]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    return text


def advanced_preprocessing(text):
    """
    Advanced preprocessing with selective stop word removal.
    MUST match text_preprocessing.py exactly.
    """
    tokens = text.split()
    stop_words = STOP_WORDS - KEEP_WORDS
    tokens = [word for word in tokens if word not in stop_words or len(word) > 2]
    return " ".join(tokens)


def preprocess(text):
    """Full preprocessing pipeline."""
    return advanced_preprocessing(clean_text(text))


# Load model and vectorizer once at module import time
print(f"Loading model from: {MODEL_PATH}")
print(f"Loading vectorizer from: {VECTORIZER_PATH}")

try:
    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)
    print("✓ Model and vectorizer loaded successfully")
except Exception as e:
    print(f"✗ Error loading model/vectorizer: {e}")
    raise


def predict(text: str) -> dict:
    """
    Predict cyberbullying label and confidence for the given text.
    
    Args:
        text: Raw input text
        
    Returns:
        dict with keys:
            - label: "cyberbullying" or "not_cyberbullying"
            - confidence: float between 0 and 1
    """
    # Preprocess text exactly as training did
    processed_text = preprocess(text)
    
    # Vectorize
    vectorized = vectorizer.transform([processed_text])
    
    # Predict
    prediction = model.predict(vectorized)[0]
    probabilities = model.predict_proba(vectorized)[0]
    
    # Get confidence (max probability)
    confidence = float(probabilities.max())
    
    # Map binary output to label
    label = "cyberbullying" if prediction == 1 else "not_cyberbullying"
    
    return {
        "label": label,
        "confidence": confidence
    }
