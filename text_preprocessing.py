"""
Shared Text Preprocessing Module
SafeNet Analytics - Cyberbullying Detection

IMPORTANT: This module is imported by BOTH the training script
(cyberbullying_analysis.py) and the live dashboard (streamlit_dashboard.py).

This is intentional and required: the TF-IDF vectorizer learns its vocabulary
from text cleaned this exact way during training. If the dashboard cleaned
text even slightly differently at prediction time, the vectorizer would
produce mismatched/garbage feature vectors and predictions would be wrong.
Keeping ONE copy of this logic guarantees train/serve consistency.
"""

import re
import html
import pandas as pd

# Define stop words manually (avoiding NLTK network issues)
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

# Words we deliberately keep even though they'd normally be "stop words",
# because they carry sentiment/negation meaning that matters for detection.
KEEP_WORDS = {
    "not", "no", "never", "none", "nobody", "nothing", "neither", "nor",
    "very", "really", "so", "too",
}


def clean_text(text):
    """
    Basic text cleaning with careful consideration of context.
    - Preserves some emotionally significant words
    - Anonymizes usernames
    - Handles URLs and special characters
    - Decodes HTML entities and strips HTML tags (e.g. Formspring's
      "Q: ...<br>A: ..." format uses &quot;, &amp;, &#039;, <br>, etc.)
    """
    if pd.isna(text):
        return ""

    text = str(text).lower()
    text = html.unescape(text)                       # &quot; -> ", &amp; -> &, etc.
    text = re.sub(r"<[^>]+>", " ", text)              # Strip HTML tags like <br>
    text = re.sub(r"@\w+", "<user>", text)            # Anonymize usernames
    text = re.sub(r"http\S+|www\S+", "<url>", text)   # Remove URLs
    text = re.sub(r"#", "", text)                     # Keep hashtag word, drop symbol
    text = re.sub(r"[^\w\s!?.]", " ", text)           # Strip special chars, keep !?.
    text = re.sub(r"\s+", " ", text).strip()          # Collapse whitespace

    return text


def advanced_preprocessing(text):
    """
    Advanced preprocessing with selective stop word removal.
    - Keeps negations (not, never, no) as they're crucial for meaning
    - Keeps intensifiers (very, really, so)
    """
    tokens = text.split()
    stop_words = STOP_WORDS - KEEP_WORDS
    tokens = [word for word in tokens if word not in stop_words or len(word) > 2]
    return " ".join(tokens)


def preprocess(text):
    """Convenience function: runs the full cleaning pipeline in one call."""
    return advanced_preprocessing(clean_text(text))
