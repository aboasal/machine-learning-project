# Shared text cleaning helper for Part C training and the GUI

import re
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

CLASSES = ["ham", "spam"]


def clean_text(text):
    if not isinstance(text, str):
        return ""

    # 1. Lowercase so words like "FREE" and "free" count as the same token
    text = text.lower()
    # 2. Strip HTML tags so markup never becomes vocabulary features
    text = re.sub(r"<[^>]+>", " ", text)
    # 3. Remove numbers to reduce vocabulary noise across unique IDs/amounts
    text = re.sub(r"\d+", " ", text)
    # 4. Remove punctuation and underscores so words are split cleanly
    text = re.sub(r"[^\w\s]|_", " ", text)
    # 5. Drop common English stopwords that carry little spam/ham signal
    tokens = [w for w in text.split() if w not in ENGLISH_STOP_WORDS]
    return " ".join(tokens)
