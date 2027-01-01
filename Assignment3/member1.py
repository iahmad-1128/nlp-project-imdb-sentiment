"""Shared dataset and embedding preparation for Assignment 3."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from gensim.models import Word2Vec
from sklearn.model_selection import train_test_split


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "cleaned_imdb_dataset.csv"
EMBEDDING_PATH = PROJECT_ROOT / "models" / "cbow.model"
OUTPUT_DIR = PROJECT_ROOT / "models" / "assignment3"
RANDOM_SEED = 42
TRAIN_FRACTION = 0.70
VALIDATION_FRACTION = 0.15
TEST_FRACTION = 0.15
EMBEDDING_NAME = "Word2Vec CBOW"


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def prepare_assignment3_data(
    data_path: Path = DATA_PATH,
    embedding_path: Path = EMBEDDING_PATH,
    output_dir: Path = OUTPUT_DIR,
) -> dict[str, Any]:
    """Validate data, make the fixed split, and save shared model inputs.

    The Assignment 1 cleaned text is used as-is. Exact duplicate reviews with
    the same label are reduced to one row before splitting. If an exact text
    appears with conflicting labels, all copies are removed as ambiguous.
    """
    if not data_path.is_file():
        raise FileNotFoundError(f"Cleaned Assignment 1 data not found: {data_path}")
    if not embedding_path.is_file():
        raise FileNotFoundError(
            f"Saved Assignment 2 CBOW model not found: {embedding_path}. "
            "Run `python scripts/representations.py` first."
        )

    # Keep the Assignment 1 cleaned text unchanged; only validate/drop rows below.
    source = pd.read_csv(data_path)
    required = {"cleaned_review", "sentiment"}
    missing_columns = required - set(source.columns)
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing_columns)}")

    missing_text = int(source["cleaned_review"].isna().sum())
    missing_label = int(source["sentiment"].isna().sum())
    usable = source.dropna(subset=["cleaned_review", "sentiment"]).copy()
    usable["cleaned_review"] = usable["cleaned_review"].astype(str).str.strip()
    usable["sentiment"] = usable["sentiment"].astype(str).str.strip().str.lower()
    empty_text = int(usable["cleaned_review"].eq("").sum())
    usable = usable[usable["cleaned_review"].ne("")].reset_index(drop=True)

    label_counts_by_text = usable.groupby("cleaned_review", sort=False)["sentiment"].nunique()
    conflicting_texts = set(label_counts_by_text[label_counts_by_text > 1].index)
    conflicting_rows = int(usable["cleaned_review"].isin(conflicting_texts).sum())
    usable = usable[~usable["cleaned_review"].isin(conflicting_texts)].copy()
    duplicate_rows = int(usable.duplicated(subset=["cleaned_review"], keep="first").sum())
    usable = usable.drop_duplicates(subset=["cleaned_review"], keep="first").reset_index(drop=True)

    labels = sorted(usable["sentiment"].unique().tolist())
    if len(labels) < 2:
        raise ValueError(f"Expected at least two classes, found {labels}")
    label_to_index = {label: i for i, label in enumerate(labels)}
    y = usable["sentiment"].map(label_to_index).to_numpy(dtype=np.int64)
    texts = usable["cleaned_review"].to_numpy(dtype=str)
    indices = np.arange(len(texts), dtype=np.int64)

    # Split once, stratified, then divide the held-out portion equally for validation/test.
    train_indices, held_out_indices = train_test_split(
        indices,
        test_size=VALIDATION_FRACTION + TEST_FRACTION,
        random_state=RANDOM_SEED,
        stratify=y,
    )
    validation_indices, test_indices = train_test_split(
        held_out_indices,
        test_size=TEST_FRACTION / (VALIDATION_FRACTION + TEST_FRACTION),
        random_state=RANDOM_SEED,
        stratify=y[held_out_indices],
    )

    # CBOW was trained on the full cleaned corpus without using sentiment labels.
    embedding_model = Word2Vec.load(str(embedding_path))
    embedding_dim = int(embedding_model.vector_size)
    train_tokens = [texts[i].split() for i in train_indices]
    train_vocabulary = {token for row in train_tokens for token in row}
    known_train_tokens = sorted(token for token in train_vocabulary if token in embedding_model.wv)
    word_to_index = {"<PAD>": 0, "<UNK>": 1}
    word_to_index.update({word: i + 2 for i, word in enumerate(known_train_tokens)})

    embedding_matrix = np.zeros((len(word_to_index), embedding_dim), dtype=np.float32)
    if known_train_tokens:
        embedding_matrix[1] = np.mean(
            np.stack([embedding_model.wv[word] for word in known_train_tokens]), axis=0
        )
    for word, index in word_to_index.items():
        if index >= 2:
            embedding_matrix[index] = embedding_model.wv[word]
    embedding_matrix[0] = 0.0

    train_lengths = np.asarray([len(row) for row in train_tokens], dtype=np.int64)
    max_sequence_length = max(1, int(np.ceil(np.percentile(train_lengths, 95))))
    sequence_ids = np.zeros((len(texts), max_sequence_length), dtype=np.int64)
    ann_vectors = np.zeros((len(texts), embedding_dim), dtype=np.float32)
    for row_index, text in enumerate(texts):
        tokens = text.split()
        sequence = [word_to_index.get(token, 1) for token in tokens[:max_sequence_length]]
        if sequence:
            sequence_ids[row_index, :len(sequence)] = sequence
        vectors = [embedding_model.wv[token] for token in tokens if token in embedding_model.wv]
        if vectors:
            ann_vectors[row_index] = np.mean(vectors, axis=0)

    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_dir / "prepared_data.npz",
        texts=texts,
        labels=y,
        ann_vectors=ann_vectors,
        sequence_ids=sequence_ids,
        train_indices=train_indices,
        validation_indices=validation_indices,
        test_indices=test_indices,
    )
    np.save(output_dir / "embedding_matrix.npy", embedding_matrix)
    _write_json(output_dir / "vocabulary.json", word_to_index)
    _write_json(output_dir / "label_mapping.json", label_to_index)

    split_sizes = {
        "train": int(len(train_indices)),
        "validation": int(len(validation_indices)),
        "test": int(len(test_indices)),
    }
    split_label_counts = {
        split: {
            label: int(np.sum(y[index_set] == label_to_index[label]))
            for label in labels
        }
        for split, index_set in (
            ("train", train_indices),
            ("validation", validation_indices),
            ("test", test_indices),
        )
    }
    manifest = {
        "source_dataset": str(data_path.relative_to(PROJECT_ROOT)),
        "source_rows": int(len(source)),
        "documents_after_checks": int(len(texts)),
        "missing_text_rows_dropped": missing_text,
        "missing_label_rows_dropped": missing_label,
        "empty_text_rows_dropped": empty_text,
        "conflicting_duplicate_rows_dropped": conflicting_rows,
        "same_label_duplicate_rows_dropped": duplicate_rows,
        "class_count": int(len(labels)),
        "class_counts": {label: int((usable["sentiment"] == label).sum()) for label in labels},
        "label_to_index": label_to_index,
        "random_seed": RANDOM_SEED,
        "split_proportions": {"train": TRAIN_FRACTION, "validation": VALIDATION_FRACTION, "test": TEST_FRACTION},
        "split_sizes": split_sizes,
        "split_class_counts": split_label_counts,
        "embedding_model": EMBEDDING_NAME,
        "embedding_path": str(embedding_path.relative_to(PROJECT_ROOT)),
        "embedding_training_corpus": "full cleaned Assignment 1 corpus; labels were not used",
        "embedding_frozen": True,
        "embedding_dimension": embedding_dim,
        "training_vocabulary_size": int(len(train_vocabulary)),
        "known_training_vocabulary_size": int(len(known_train_tokens)),
        "unk_policy": "Word2Vec OOV tokens map to index 1; its row is initialized to the mean training-vocabulary vector",
        "ann_oov_policy": "OOV tokens are excluded from mean pooling; empty valid-token sets map to the zero vector",
        "padding_index": 0,
        "unknown_index": 1,
        "padding_vector_is_zero": True,
        "max_sequence_length": max_sequence_length,
        "sequence_length_rule": "ceil of the training-set 95th percentile; truncate on the right, post-pad with index 0",
    }
    _write_json(output_dir / "manifest.json", manifest)
    print(json.dumps(manifest, indent=2))
    return manifest


def load_prepared(output_dir: Path = OUTPUT_DIR) -> dict[str, np.ndarray]:
    """Load the shared arrays created by prepare_assignment3_data."""
    with np.load(output_dir / "prepared_data.npz", allow_pickle=False) as archive:
        return {name: archive[name] for name in archive.files}

# Part 1 ANN training implementation.
import json
import random
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset



SEED = 42
BATCH_SIZE = 64
MAX_EPOCHS = 20
PATIENCE = 3
LEARNING_RATE = 1e-3
HIDDEN_SIZE = 128
DROPOUT = 0.30


class ANNClassifier(nn.Module):
    """One hidden ReLU layer with dropout and class logits."""

    def __init__(self, input_size: int, hidden_size: int, class_count: int, dropout: float) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, class_count),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.layers(inputs)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _evaluate(model: nn.Module, features: torch.Tensor, labels: torch.Tensor, criterion: nn.Module) -> tuple[float, float]:
    model.eval()
    with torch.no_grad():
        logits = model(features)
        loss = float(criterion(logits, labels).item())
        accuracy = float((logits.argmax(dim=1) == labels).float().mean().item())
    return loss, accuracy


def train_ann(output_dir: Path = OUTPUT_DIR) -> dict[str, object]:
    """Fit on training data, choose the checkpoint by validation loss only."""
    set_seed(SEED)
    torch.set_num_threads(max(1, min(8, torch.get_num_threads())))
    prepared = load_prepared(output_dir)
    features = torch.from_numpy(prepared["ann_vectors"].astype(np.float32, copy=False))
    labels = torch.from_numpy(prepared["labels"].astype(np.int64, copy=False))
    train_indices = torch.from_numpy(prepared["train_indices"].astype(np.int64, copy=False))
    validation_indices = torch.from_numpy(prepared["validation_indices"].astype(np.int64, copy=False))

    input_size = int(features.shape[1])
    class_count = int(labels.max().item()) + 1
    model = ANNClassifier(input_size, HIDDEN_SIZE, class_count, DROPOUT)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    generator = torch.Generator().manual_seed(SEED)
    training_loader = DataLoader(
        TensorDataset(features[train_indices], labels[train_indices]),
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=generator,
    )

    # The test indices are deliberately not read by this training loop.
    best_validation_loss = float("inf")
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    wait = 0
    history: list[dict[str, float | int]] = []
    started = time.perf_counter()
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        total_loss = 0.0
        total_correct = 0
        total_examples = 0
        for batch_features, batch_labels in training_loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch_features)
            loss = criterion(logits, batch_labels)
            loss.backward()
            optimizer.step()
            size = int(batch_labels.shape[0])
            total_loss += float(loss.item()) * size
            total_correct += int((logits.argmax(dim=1) == batch_labels).sum().item())
            total_examples += size

        training_loss = total_loss / max(1, total_examples)
        training_accuracy = total_correct / max(1, total_examples)
        validation_loss, validation_accuracy = _evaluate(
            model, features[validation_indices], labels[validation_indices], criterion
        )
        history.append({
            "epoch": epoch,
            "train_loss": training_loss,
            "train_accuracy": training_accuracy,
            "validation_loss": validation_loss,
            "validation_accuracy": validation_accuracy,
        })
        print(
            f"Epoch {epoch:02d}/{MAX_EPOCHS}: "
            f"train_loss={training_loss:.4f} train_accuracy={training_accuracy:.4f} "
            f"val_loss={validation_loss:.4f} val_accuracy={validation_accuracy:.4f}"
        )

        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss
            best_epoch = epoch
            best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= PATIENCE:
                print(f"Early stopping after {epoch} epochs; best checkpoint is epoch {best_epoch}.")
                break

    training_time_seconds = time.perf_counter() - started
    if best_state is None:
        raise RuntimeError("Training did not produce a validation checkpoint.")
    model.load_state_dict(best_state)
    best_validation_loss, best_validation_accuracy = _evaluate(
        model, features[validation_indices], labels[validation_indices], criterion
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / "ann_model.pt"
    config = {
        "model_name": "ANN",
        "framework": "PyTorch",
        "input_dimension": input_size,
        "hidden_dimension": HIDDEN_SIZE,
        "class_count": class_count,
        "hidden_activation": "ReLU",
        "output": "class logits; softmax applied for probabilities",
        "dropout": DROPOUT,
        "loss": "CrossEntropyLoss (sparse categorical cross-entropy equivalent)",
        "optimizer": "Adam",
        "learning_rate": LEARNING_RATE,
        "batch_size": BATCH_SIZE,
        "maximum_epochs": MAX_EPOCHS,
        "early_stopping": {"monitor": "validation_loss", "patience": PATIENCE, "restore_best_checkpoint": True},
        "seed": SEED,
        "trainable_parameters": int(sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)),
        "best_epoch": best_epoch,
        "training_time_seconds": training_time_seconds,
        "best_validation_loss": best_validation_loss,
        "best_validation_accuracy": best_validation_accuracy,
        "test_set_used": False,
    }
    torch.save({"state_dict": model.state_dict(), "config": config}, checkpoint_path)
    (output_dir / "ann_history.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
    (output_dir / "ann_config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")

    epochs = [row["epoch"] for row in history]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].plot(epochs, [row["train_loss"] for row in history], label="Train")
    axes[0].plot(epochs, [row["validation_loss"] for row in history], label="Validation")
    axes[0].set(title="ANN loss", xlabel="Epoch", ylabel="Cross-entropy")
    axes[1].plot(epochs, [row["train_accuracy"] for row in history], label="Train")
    axes[1].plot(epochs, [row["validation_accuracy"] for row in history], label="Validation")
    axes[1].set(title="ANN accuracy", xlabel="Epoch", ylabel="Accuracy")
    for axis in axes:
        axis.grid(alpha=0.25)
        axis.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "ann_training_curves.png", dpi=160)
    plt.close(fig)
    print(json.dumps(config, indent=2))
    return config



def main() -> None:
    """Run all Part 1 work, or select a single reproducible stage."""
    import argparse

    parser = argparse.ArgumentParser(description="Prepare Assignment 3 data and train Member 1's ANN.")
    stages = parser.add_mutually_exclusive_group()
    stages.add_argument("--prepare-only", action="store_true", help="build shared data and embedding inputs")
    stages.add_argument("--train-only", action="store_true", help="train the ANN from existing prepared inputs")
    args = parser.parse_args()

    if args.train_only:
        train_ann()
        return
    prepare_assignment3_data()
    if not args.prepare_only:
        train_ann()


if __name__ == "__main__":
    main()
