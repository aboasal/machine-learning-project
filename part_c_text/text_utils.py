import math
import re

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

CLASSES = ["ham", "spam"]
LABEL_TO_INT = {"ham": 0, "spam": 1}
STOP_WORDS = set(ENGLISH_STOP_WORDS)

_HTML_RE = re.compile(r"<[^>]+>")
_DIGITS_RE = re.compile(r"\d+")
_PUNCT_RE = re.compile(r"[^\w\s]|_")
_SPACE_RE = re.compile(r"\s+")


def clean_text(text: str) -> str:
    if text is None:
        return ""
    if isinstance(text, float) and math.isnan(text):
        return ""

    cleaned = str(text).lower()
    cleaned = _HTML_RE.sub(" ", cleaned)
    cleaned = _DIGITS_RE.sub(" ", cleaned)
    cleaned = _PUNCT_RE.sub(" ", cleaned)
    cleaned = _SPACE_RE.sub(" ", cleaned).strip()

    tokens = [tok for tok in cleaned.split() if tok not in STOP_WORDS]
    return " ".join(tokens)
