"""The single Assignment 1 text-cleaning function shared by later phases."""

from __future__ import annotations

import re
import unicodedata
from functools import lru_cache

import nltk
from nltk.corpus import stopwords, wordnet
from nltk.stem import WordNetLemmatizer


@lru_cache(maxsize=1)
def _cleaning_resources() -> tuple[set[str], WordNetLemmatizer]:
    """Load the same NLTK data and negation-preserving stopword set once."""
    for package in ("stopwords", "wordnet", "omw-1.4"):
        locations = (f"corpora/{package}", f"corpora/{package}.zip")
        if not any(_resource_exists(location) for location in locations):
            nltk.download(package, quiet=True)
    excluded = {
        "no", "not", "nor", "don't", "didn't", "doesn't", "isn't",
        "wasn't", "weren't", "won't", "wouldn't", "couldn't",
        "shouldn't", "can't", "cannot",
    }
    return set(stopwords.words("english")) - excluded, WordNetLemmatizer()


def _resource_exists(location: str) -> bool:
    """Recognize both expanded NLTK data folders and their zip archives."""
    try:
        nltk.data.find(location)
        return True
    except LookupError:
        return False


def clean_text(text: str) -> str:
    """Apply the original Assignment 1 normalization and lemmatization steps."""
    stop_words, lemmatizer = _cleaning_resources()
    value = unicodedata.normalize("NFKC", str(text)).lower()
    value = re.sub(r"<[^>]+>", "", value)
    value = re.sub(r"https?://\S+|www\.\S+", "", value)
    value = re.sub(r"[^\w\s'!?]", " ", value)
    words = re.sub(r"\s+", " ", value).strip().split()
    return " ".join(
        lemmatizer.lemmatize(word, wordnet.VERB)
        for word in words
        if word not in stop_words
    )
