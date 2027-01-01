# IMDb Movie Reviews Sentiment Analysis

## 1. Project Overview

This project focuses on Sentiment Analysis of IMDb movie reviews using Natural Language Processing (NLP).

The objective is to explore, tokenize, and clean movie reviews to prepare textual data for positive and negative sentiment classification.

## 2. Dataset

We use the **IMDb Dataset of 50K Movie Reviews**.

- Total reviews: 50,000
- Positive reviews: 25,000
- Negative reviews: 25,000
- Columns: `review`, `sentiment`
- Language: English

**Dataset source:**  
https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews

**Original research dataset:**  
Andrew L. Maas et al. (2011), *Learning Word Vectors for Sentiment Analysis*.  
https://ai.stanford.edu/~amaas/data/sentiment/

**Licence information:**  
The Kaggle dataset page lists its licence as "Other (specified in description)". Users should check the dataset page and its applicable terms before reusing or redistributing the data.

### Dataset Setup

The dataset is not stored in this GitHub repository because of its large file size.

1. Download the dataset from the Kaggle link above.
2. Extract the downloaded file.
3. Create a folder named `data` in the project root.
4. Place `IMDB Dataset.csv` inside the `data` folder.

The expected file path is:

`data/IMDB Dataset.csv`

## 3. Project Structure

```text
nlp-project-imdb-sentiment/
│
├── data/                         # Local datasets (not tracked by Git)
│   ├── IMDB Dataset.csv
│   └── cleaned_imdb_dataset.csv
│
├── notebooks/
│   ├── exploration_tokenization.ipynb
│   └── text_cleaning.ipynb
│
├── scripts/
│   ├── load_data.py
│   ├── clean_data.py
│   ├── text_preprocessing.py
│   └── representations.py
├── Assignment3/
│   ├── member1.py
│   └── member2.py
│
├── requirements.txt
├── README.md
└── .gitignore
```

## 4. Project Tasks

### Member 1: Dataset Exploration and Tokenization

- Loaded and explored the IMDb dataset.
- Analyzed positive and negative sentiment distribution.
- Examined examples of messy text.
- Performed tokenization using NLTK and regular expressions.
- Explored tokenization challenges.

### Member 2: Text Preprocessing and Cleaning

- Applied Unicode normalization.
- Converted text to lowercase.
- Removed HTML tags, URLs, and unnecessary special characters.
- Removed stopwords while preserving negation words.
- Applied lemmatization.
- Created a reusable `clean_text()` function.
- Compared vocabulary size before and after cleaning.
- Generated a cleaned dataset.
- Created reusable data-loading and cleaning scripts.

## 5. Installation and Setup

Clone the repository:

```bash
git clone https://github.com/iahmad-1128/nlp-project-imdb-sentiment.git
```

Move into the project directory:

```bash
cd nlp-project-imdb-sentiment
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it in Windows PowerShell:

```powershell
.venv\Scripts\Activate
```

Install the required packages:

```bash
pip install -r requirements.txt
```

Download the IMDb dataset and place it inside the `data/` folder as explained in Section 2.

## 6. Running the Project

Run commands from the project root directory.

### Step 1: Load and Explore the Dataset

```bash
python scripts/load_data.py
```

This script displays:

- Dataset shape
- Column names
- First five records
- Missing values
- Sentiment distribution

### Step 2: Clean the Dataset

```bash
python scripts/clean_data.py
```

This script:

- Normalizes Unicode text.
- Converts reviews to lowercase.
- Removes HTML tags and URLs.
- Removes unnecessary special characters.
- Removes stopwords while preserving negation.
- Applies lemmatization.
- Calculates vocabulary reduction.
- Saves the cleaned dataset.

### Step 3: Run the Notebooks

Open the notebooks in Jupyter Notebook or VS Code and execute their cells.

Run them in this order:

1. `notebooks/exploration_tokenization.ipynb`
2. `notebooks/text_cleaning.ipynb`

Make sure the original dataset is available inside the `data/` folder.


## Assignment 2: Word Representations

The Assignment 2 notebooks are in `Assignment2/`. They use the same `data/cleaned_imdb_dataset.csv` produced in Phase 1. The representation script fits BoW, TF-IDF, unigram, bigram, and trigram vectorizers, and trains Word2Vec CBOW, Word2Vec Skip-gram, and fastText using the same corpus. It saves artifacts locally under `models/`; the `.gitignore` excludes the dataset and model files, so a clean checkout can regenerate them.

From the project root, after installing requirements and placing the cleaned dataset in `data/`, run:

```bash
python scripts/representations.py
```

The default embedding settings are vector size 100, window 5, minimum count 2, and 10 epochs; CBOW and Skip-gram differ only in `sg`. To load saved models and vectorize a raw document:

```python
from scripts.representations import load_artifacts, vectorize_document

artifacts = load_artifacts()
vector = vectorize_document("A raw movie review", "tfidf", artifacts)
embedding = vectorize_document("A raw movie review", "fasttext", artifacts)
```

Supported representation names are `bow`, `tfidf`, `unigram`, `bigram`, `trigram`, `cbow`, `skipgram`, and `fasttext`. Count and TF-IDF representations return sparse matrices; embedding representations return mean word vectors. Word2Vec ignores OOV tokens; fastText builds vectors from character n-grams.

## Assignment 3: Neural Network Models

Assignment 3 uses the cleaned Assignment 1 dataset and the saved Assignment 2 CBOW model. The shared data preparation creates one stratified 70/15/15 train/validation/test split (seed 42), the common frozen embedding matrix, mean-pooled document vectors, and padded token sequences. It removes empty or missing rows, keeps one copy of same-label exact duplicates, and removes texts with conflicting labels. Model selection uses validation data; the test split is not used by Part 1.

On Windows, install the CPU build of PyTorch into the active virtual environment, then install the remaining project dependencies:

```powershell
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

Run the Part 1 preparation and ANN training from the project root:

```bash
python -m Assignment3.member1
```

The shared inputs, configuration, saved ANN checkpoint, validation history, and training curves are written under `models/assignment3/`. Model and dataset files stay local because `models/` and `data/` are ignored by Git. Part 2 should import `load_prepared()` from `Assignment3.member1` and the same `embedding_matrix.npy`, `label_mapping.json`, and saved split indices in `prepared_data.npz` for the Simple RNN and LSTM.

Member 2's script reuses those shared arrays, trains the Simple RNN and LSTM with frozen CBOW vectors and packed (PAD-masked) sequences, evaluates all three checkpoints on the same held-out test split, and writes the comparison table, class metrics, confusion matrices, error examples, and five raw-text predictions. Raw-text prediction imports `clean_text()` from the shared Assignment 1 preprocessing module. It uses CUDA when available and otherwise falls back to CPU:

```bash
python -m Assignment3.member2
```

To rerun only evaluation and prediction from existing checkpoints:

```bash
python -m Assignment3.member2 --evaluate-only
```

## 7. Output

The cleaning script generates:

`data/cleaned_imdb_dataset.csv`

The output contains two columns:

- `cleaned_review`
- `sentiment`

The cleaned dataset contains 50,000 reviews.

## 8. Cleaning Results

| Metric | Result |
|---|---:|
| Vocabulary before cleaning | 390,931 |
| Vocabulary after cleaning | 131,728 |
| Vocabulary reduction | 259,203 |
| Reduction percentage | Approximately 66.3% |

## 9. Technologies and Libraries

- Python
- Jupyter Notebook
- Pandas
- NumPy
- NLTK
- Regular Expressions (Regex)
- spaCy
- Matplotlib
- Git and GitHub

## 10. Reproducibility

To reproduce the project:

1. Clone the GitHub repository.
2. Install the required packages.
3. Download and place the original dataset in the `data/` folder.
4. Run `python scripts/load_data.py`.
5. Run `python scripts/clean_data.py`.
6. Open and execute the exploration and cleaning notebooks.

GitHub Repository:  
https://github.com/iahmad-1128/nlp-project-imdb-sentiment

## 11. Academic Integrity and AI Assistance

AI assistance was used for guidance, debugging, and support during the development and documentation of the project. The team reviewed and tested the project code and is responsible for understanding the submitted work.

## 12. Team Members

- Member 1: Ahmad Iftikhar L1F23BSCS1128
- Member 2: Aiza Shafiq  L1F23BSCS1135
