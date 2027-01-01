"""Create the cleaned Assignment 1 IMDb dataset."""

from pathlib import Path

import pandas as pd

try:  # Package import for `python -m`; local import for `python scripts/clean_data.py`.
    from scripts.text_preprocessing import clean_text
except ModuleNotFoundError:
    from text_preprocessing import clean_text


BASE_DIR = Path(__file__).resolve().parent.parent
INPUT_FILE = BASE_DIR / "data" / "IMDB Dataset.csv"
OUTPUT_FILE = BASE_DIR / "data" / "cleaned_imdb_dataset.csv"


def main() -> None:
    if not INPUT_FILE.is_file():
        raise FileNotFoundError(f"IMDb source data not found: {INPUT_FILE}")
    df = pd.read_csv(INPUT_FILE)
    if "review" not in df or "sentiment" not in df:
        raise ValueError("Input data must contain 'review' and 'sentiment' columns.")

    print("Original Dataset Shape:", df.shape)
    # This is also the function Member 2 uses for raw-text inference.
    df["cleaned_review"] = df["review"].apply(clean_text)

    original_words: set[str] = set()
    for review in df["review"].fillna(""):
        original_words.update(str(review).lower().split())
    cleaned_words: set[str] = set()
    for review in df["cleaned_review"]:
        cleaned_words.update(review.split())

    print("\nVocabulary Before Cleaning:", len(original_words))
    print("Vocabulary After Cleaning:", len(cleaned_words))
    print("Vocabulary Reduction:", len(original_words) - len(cleaned_words))
    df[["cleaned_review", "sentiment"]].to_csv(OUTPUT_FILE, index=False)
    print("\nCleaned dataset saved successfully!")
    print("Output:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
