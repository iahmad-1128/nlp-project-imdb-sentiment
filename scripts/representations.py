"""Train, save, load, and use Assignment 2 text representations."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import nltk
from nltk.corpus import stopwords, wordnet
from nltk.stem import WordNetLemmatizer
import re
import unicodedata
from gensim.models import FastText, Word2Vec
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_FILE = PROJECT_ROOT / "data" / "cleaned_imdb_dataset.csv"
MODEL_DIR = PROJECT_ROOT / "models"
VECTOR_SIZE = 100
WINDOW = 5
MIN_COUNT = 2
EPOCHS = 10
SEED = 42


def clean_text(text: str) -> str:
    """Apply the Assignment 1 cleaning steps to a new raw document."""
    for package in ("stopwords", "wordnet", "omw-1.4"):
        try:
            nltk.data.find(f"corpora/{package}")
        except LookupError:
            nltk.download(package, quiet=True)

    stop_words = set(stopwords.words("english"))
    stop_words -= {
        "no", "not", "nor", "don't", "didn't", "doesn't", "isn't",
        "wasn't", "weren't", "won't", "wouldn't", "couldn't",
        "shouldn't", "can't", "cannot",
    }
    text = unicodedata.normalize("NFKC", str(text)).lower()
    text = re.sub(r"<[^>]+>", "", text)
    text = re.sub(r"https?://\S+|www\.\S+", "", text)
    text = re.sub(r"[^\w\s'!?]", " ", text)
    words = re.sub(r"\s+", " ", text).strip().split()
    lemmatizer = WordNetLemmatizer()
    return " ".join(
        lemmatizer.lemmatize(word, wordnet.VERB)
        for word in words
        if word not in stop_words
    )


def train_and_save(data_file: Path = DATA_FILE, model_dir: Path = MODEL_DIR) -> None:
    """Fit all Assignment 2 vectorizers and embedding models on cleaned data."""
    if not data_file.exists():
        raise FileNotFoundError(f"Cleaned dataset not found: {data_file}")
    df = pd.read_csv(data_file)
    if "cleaned_review" not in df:
        raise ValueError("Dataset must contain a 'cleaned_review' column.")
    texts = df["cleaned_review"].dropna().astype(str).tolist()
    texts = [text for text in texts if text.strip()]
    if not texts:
        raise ValueError("The cleaned dataset contains no non-empty reviews.")
    tokenized = [text.split() for text in texts]
    model_dir.mkdir(parents=True, exist_ok=True)

    vectorizers: dict[str, Any] = {
        "bow": CountVectorizer(ngram_range=(1, 1)),
        "tfidf": TfidfVectorizer(ngram_range=(1, 1)),
        "unigram": CountVectorizer(ngram_range=(1, 1)),
        "bigram": CountVectorizer(ngram_range=(2, 2)),
        "trigram": CountVectorizer(ngram_range=(3, 3)),
    }
    for name, vectorizer in vectorizers.items():
        vectorizer.fit(texts)
        joblib.dump(vectorizer, model_dir / f"{name}_vectorizer.pkl")

    common = dict(
        sentences=tokenized,
        vector_size=VECTOR_SIZE,
        window=WINDOW,
        min_count=MIN_COUNT,
        workers=4,
        epochs=EPOCHS,
        seed=SEED,
    )
    Word2Vec(**common, sg=0).save(str(model_dir / "cbow.model"))
    Word2Vec(**common, sg=1).save(str(model_dir / "skipgram.model"))
    FastText(**common, sg=0, min_n=3, max_n=6).save(
        str(model_dir / "fasttext.model")
    )
    print(f"Saved 5 vectorizers and 3 embedding models under {model_dir}")


def load_artifacts(model_dir: Path = MODEL_DIR) -> dict[str, Any]:
    """Load the saved Assignment 2 representations without retraining."""
    artifacts: dict[str, Any] = {}
    for name in ("bow", "tfidf", "unigram", "bigram", "trigram"):
        artifacts[name] = joblib.load(model_dir / f"{name}_vectorizer.pkl")
    artifacts["cbow"] = Word2Vec.load(str(model_dir / "cbow.model"))
    artifacts["skipgram"] = Word2Vec.load(str(model_dir / "skipgram.model"))
    artifacts["fasttext"] = FastText.load(str(model_dir / "fasttext.model"))
    return artifacts


def vectorize_document(
    raw_document: str,
    representation: str,
    artifacts: dict[str, Any] | None = None,
) -> Any:
    """Vectorize raw text as bow/tfidf/ngram or a mean embedding vector."""
    supported = {"bow", "tfidf", "unigram", "bigram", "trigram", "cbow", "skipgram", "fasttext"}
    if representation not in supported:
        raise ValueError(f"representation must be one of: {', '.join(sorted(supported))}")
    loaded = artifacts if artifacts is not None else load_artifacts()
    cleaned = clean_text(raw_document)
    if representation in {"bow", "tfidf", "unigram", "bigram", "trigram"}:
        return loaded[representation].transform([cleaned])

    model = loaded[representation]
    tokens = cleaned.split()
    if representation == "fasttext":
        vectors = [model.wv.get_vector(token) for token in tokens]
    else:
        vectors = [model.wv[token] for token in tokens if token in model.wv]
    if not vectors:
        return np.zeros(model.vector_size, dtype=np.float32)
    return np.mean(vectors, axis=0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_FILE)
    parser.add_argument("--output", type=Path, default=MODEL_DIR)
    args = parser.parse_args()
    train_and_save(args.data, args.output)


if __name__ == "__main__":
    main()
