"""Member 2: train/evaluate the Simple RNN and LSTM and finish Assignment 3."""

from __future__ import annotations

import argparse
import json
import random
import time
from functools import lru_cache
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence
from torch.utils.data import DataLoader, TensorDataset

from Assignment3.member1 import (
    BATCH_SIZE,
    DROPOUT,
    HIDDEN_SIZE,
    LEARNING_RATE,
    MAX_EPOCHS,
    OUTPUT_DIR,
    PATIENCE,
    SEED,
    ANNClassifier,
    load_prepared,
)


EXAMPLE_REVIEWS = [
    "The story was gripping, and the performances were excellent.",
    "I wanted to like it, but the pacing felt slow and the ending was weak.",
    "The movie was hilarious, clever, and worth watching again.",
    "The plot made no sense, and the dialogue was painfully bad.",
    "A quiet film with a moving performance and a satisfying conclusion.",
]


class SequenceClassifier(nn.Module):
    """Frozen pretrained word vectors followed by a SimpleRNN or LSTM."""

    def __init__(
        self,
        embedding_matrix: np.ndarray,
        hidden_size: int,
        class_count: int,
        dropout: float,
        model_type: str,
    ) -> None:
        super().__init__()
        if model_type not in {"rnn", "lstm"}:
            raise ValueError("model_type must be 'rnn' or 'lstm'")
        weights = torch.as_tensor(embedding_matrix, dtype=torch.float32)
        self.embedding = nn.Embedding.from_pretrained(
            weights, freeze=True, padding_idx=0
        )
        recurrent_type = nn.RNN if model_type == "rnn" else nn.LSTM
        self.recurrent = recurrent_type(
            input_size=int(weights.shape[1]),
            hidden_size=hidden_size,
            batch_first=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size, class_count)
        self.model_type = model_type

    def forward(self, token_ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        # Packing makes both recurrent layers skip PAD positions entirely.
        embedded = self.embedding(token_ids)
        packed = pack_padded_sequence(
            embedded,
            lengths.detach().cpu().clamp(min=1),
            batch_first=True,
            enforce_sorted=False,
        )
        recurrent_output = self.recurrent(packed)
        if self.model_type == "lstm":
            hidden = recurrent_output[1][0][-1]
        else:
            hidden = recurrent_output[1][-1]
        return self.classifier(self.dropout(hidden))


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _get_lengths(sequences: np.ndarray) -> np.ndarray:
    return np.maximum((sequences != 0).sum(axis=1), 1).astype(np.int64)


def _evaluate_sequence_model(
    model: SequenceClassifier,
    sequences: torch.Tensor,
    lengths: torch.Tensor,
    labels: torch.Tensor,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    model.eval()
    with torch.no_grad():
        logits = model(sequences.to(device), lengths)
        labels_on_device = labels.to(device)
        loss = float(criterion(logits, labels_on_device).item())
        accuracy = float((logits.argmax(dim=1) == labels_on_device).float().mean().item())
    return loss, accuracy


def _plot_history(history: list[dict[str, float | int]], model_name: str, output_dir: Path) -> None:
    epochs = [row["epoch"] for row in history]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].plot(epochs, [row["train_loss"] for row in history], label="Train")
    axes[0].plot(epochs, [row["validation_loss"] for row in history], label="Validation")
    axes[0].set(title=f"{model_name} loss", xlabel="Epoch", ylabel="Cross-entropy")
    axes[1].plot(epochs, [row["train_accuracy"] for row in history], label="Train")
    axes[1].plot(epochs, [row["validation_accuracy"] for row in history], label="Validation")
    axes[1].set(title=f"{model_name} accuracy", xlabel="Epoch", ylabel="Accuracy")
    for axis in axes:
        axis.grid(alpha=0.25)
        axis.legend()
    fig.tight_layout()
    fig.savefig(output_dir / f"{model_name.lower()}_training_curves.png", dpi=160)
    plt.close(fig)


def train_sequence_model(
    model_type: str,
    prepared: dict[str, np.ndarray] | None = None,
    embedding_matrix: np.ndarray | None = None,
    output_dir: Path = OUTPUT_DIR,
) -> dict[str, Any]:
    """Train one recurrent model and restore its best validation checkpoint."""
    model_type = model_type.lower()
    if model_type not in {"rnn", "lstm"}:
        raise ValueError("model_type must be 'rnn' or 'lstm'")
    set_seed(SEED)
    torch.set_num_threads(max(1, min(8, torch.get_num_threads())))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    prepared = prepared if prepared is not None else load_prepared(output_dir)
    embedding_matrix = (
        embedding_matrix
        if embedding_matrix is not None
        else np.load(output_dir / "embedding_matrix.npy")
    )

    sequence_array = prepared["sequence_ids"].astype(np.int64, copy=False)
    length_array = _get_lengths(sequence_array)
    sequences = torch.from_numpy(sequence_array)
    lengths = torch.from_numpy(length_array)
    labels = torch.from_numpy(prepared["labels"].astype(np.int64, copy=False))
    train_indices = prepared["train_indices"].astype(np.int64, copy=False)
    validation_indices = prepared["validation_indices"].astype(np.int64, copy=False)

    class_count = int(labels.max().item()) + 1
    model = SequenceClassifier(
        embedding_matrix,
        hidden_size=HIDDEN_SIZE,
        class_count=class_count,
        dropout=DROPOUT,
        model_type=model_type,
    ).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    loader_generator = torch.Generator().manual_seed(SEED)
    training_loader = DataLoader(
        TensorDataset(sequences[train_indices], lengths[train_indices], labels[train_indices]),
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=loader_generator,
    )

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
        for batch_sequences, batch_lengths, batch_labels in training_loader:
            batch_sequences = batch_sequences.to(device)
            batch_labels = batch_labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch_sequences, batch_lengths)
            loss = criterion(logits, batch_labels)
            loss.backward()
            optimizer.step()
            batch_size = int(batch_labels.shape[0])
            total_loss += float(loss.item()) * batch_size
            total_correct += int((logits.argmax(dim=1) == batch_labels).sum().item())
            total_examples += batch_size

        training_loss = total_loss / max(1, total_examples)
        training_accuracy = total_correct / max(1, total_examples)
        validation_loss, validation_accuracy = _evaluate_sequence_model(
            model,
            sequences[validation_indices],
            lengths[validation_indices],
            labels[validation_indices],
            criterion,
            device,
        )
        history.append({
            "epoch": epoch,
            "train_loss": training_loss,
            "train_accuracy": training_accuracy,
            "validation_loss": validation_loss,
            "validation_accuracy": validation_accuracy,
        })
        print(
            f"{model_type.upper()} epoch {epoch:02d}/{MAX_EPOCHS}: "
            f"train_loss={training_loss:.4f} train_accuracy={training_accuracy:.4f} "
            f"val_loss={validation_loss:.4f} val_accuracy={validation_accuracy:.4f}",
            flush=True,
        )

        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss
            best_epoch = epoch
            best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= PATIENCE:
                print(f"{model_type.upper()} early stop; best checkpoint is epoch {best_epoch}.", flush=True)
                break

    training_time = time.perf_counter() - started
    if best_state is None:
        raise RuntimeError(f"{model_type} training did not produce a validation checkpoint.")
    model.load_state_dict(best_state)
    best_validation_loss, best_validation_accuracy = _evaluate_sequence_model(
        model,
        sequences[validation_indices],
        lengths[validation_indices],
        labels[validation_indices],
        criterion,
        device,
    )
    trainable_parameters = int(
        sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    )
    config = {
        "model_name": "Simple RNN" if model_type == "rnn" else "LSTM",
        "model_type": model_type,
        "framework": "PyTorch",
        "training_device": str(device),
        "embedding_source": "frozen Assignment 2 Word2Vec CBOW",
        "embedding_dimension": int(embedding_matrix.shape[1]),
        "hidden_dimension": HIDDEN_SIZE,
        "class_count": class_count,
        "padding_policy": "packed sequences; PAD index 0 is skipped by the recurrent layer",
        "dropout": DROPOUT,
        "loss": "CrossEntropyLoss (sparse categorical cross-entropy equivalent)",
        "optimizer": "Adam",
        "learning_rate": LEARNING_RATE,
        "batch_size": BATCH_SIZE,
        "maximum_epochs": MAX_EPOCHS,
        "early_stopping": {"monitor": "validation_loss", "patience": PATIENCE, "restore_best_checkpoint": True},
        "seed": SEED,
        "trainable_parameters": trainable_parameters,
        "best_epoch": best_epoch,
        "training_time_seconds": training_time,
        "best_validation_loss": best_validation_loss,
        "best_validation_accuracy": best_validation_accuracy,
        "test_set_used": False,
    }
    checkpoint = {
        "state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
        "config": config,
    }
    torch.save(checkpoint, output_dir / f"{model_type}_model.pt")
    (output_dir / f"{model_type}_history.json").write_text(
        json.dumps(history, indent=2) + "\n", encoding="utf-8"
    )
    (output_dir / f"{model_type}_config.json").write_text(
        json.dumps(config, indent=2) + "\n", encoding="utf-8"
    )
    _plot_history(history, model_type, output_dir)
    return config


def _load_label_names(output_dir: Path) -> list[str]:
    label_to_index = json.loads((output_dir / "label_mapping.json").read_text(encoding="utf-8"))
    return [label for label, _ in sorted(label_to_index.items(), key=lambda item: item[1])]


def _predict_logits(model: nn.Module, model_type: str, arrays: dict[str, np.ndarray], indices: np.ndarray) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        if model_type == "ann":
            features = torch.from_numpy(arrays["ann_vectors"][indices].astype(np.float32, copy=False))
            return model(features).argmax(dim=1).numpy()
        sequences = arrays["sequence_ids"][indices].astype(np.int64, copy=False)
        sequence_tensor = torch.from_numpy(sequences)
        lengths = torch.from_numpy(_get_lengths(sequences))
        return model(sequence_tensor, lengths).argmax(dim=1).numpy()


def _load_trained_model(
    model_type: str,
    output_dir: Path,
    embedding_matrix: np.ndarray,
    class_count: int,
) -> tuple[nn.Module, dict[str, Any]]:
    checkpoint_path = output_dir / f"{model_type}_model.pt"
    if not checkpoint_path.is_file():
        checkpoint_path = output_dir / "ann_model.pt" if model_type == "ann" else checkpoint_path
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Saved {model_type} checkpoint not found: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    if model_type == "ann":
        model: nn.Module = ANNClassifier(
            input_size=int(config["input_dimension"]),
            hidden_size=int(config["hidden_dimension"]),
            class_count=int(config["class_count"]),
            dropout=float(config["dropout"]),
        )
    else:
        model = SequenceClassifier(
            embedding_matrix,
            hidden_size=int(config["hidden_dimension"]),
            class_count=class_count,
            dropout=float(config["dropout"]),
            model_type=model_type,
        )
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, config


def evaluate_all_models(output_dir: Path = OUTPUT_DIR) -> dict[str, Any]:
    """Evaluate ANN, RNN, and LSTM on the same held-out test indices."""
    prepared = load_prepared(output_dir)
    embedding_matrix = np.load(output_dir / "embedding_matrix.npy")
    label_names = _load_label_names(output_dir)
    class_count = len(label_names)
    test_indices = prepared["test_indices"].astype(np.int64, copy=False)
    true_labels = prepared["labels"][test_indices].astype(np.int64, copy=False)
    summary: dict[str, Any] = {}
    predictions_by_model: dict[str, np.ndarray] = {}
    rows: list[dict[str, Any]] = []

    for model_type in ("ann", "rnn", "lstm"):
        model, config = _load_trained_model(model_type, output_dir, embedding_matrix, class_count)
        predictions = _predict_logits(model, model_type, prepared, test_indices)
        predictions_by_model[model_type] = predictions
        matrix = confusion_matrix(true_labels, predictions, labels=np.arange(class_count))
        report = classification_report(
            true_labels,
            predictions,
            labels=np.arange(class_count),
            target_names=label_names,
            output_dict=True,
            zero_division=0,
        )
        metrics = {
            "accuracy": float(accuracy_score(true_labels, predictions)),
            "precision_macro": float(precision_score(true_labels, predictions, average="macro", zero_division=0)),
            "recall_macro": float(recall_score(true_labels, predictions, average="macro", zero_division=0)),
            "f1_macro": float(f1_score(true_labels, predictions, average="macro", zero_division=0)),
            "precision_weighted": float(precision_score(true_labels, predictions, average="weighted", zero_division=0)),
            "recall_weighted": float(recall_score(true_labels, predictions, average="weighted", zero_division=0)),
            "f1_weighted": float(f1_score(true_labels, predictions, average="weighted", zero_division=0)),
            "confusion_matrix": matrix.tolist(),
            "class_metrics": {name: report[name] for name in label_names},
            "trainable_parameters": int(config["trainable_parameters"]),
            "training_time_seconds": float(config["training_time_seconds"]),
        }
        summary[model_type] = metrics
        rows.append({"model": config["model_name"], **{k: v for k, v in metrics.items() if k != "confusion_matrix" and k != "class_metrics"}})
        pd.DataFrame(matrix, index=label_names, columns=label_names).to_csv(
            output_dir / f"{model_type}_confusion_matrix.csv"
        )
        pd.DataFrame(report).transpose().to_csv(output_dir / f"{model_type}_classification_report.csv")

        fig, ax = plt.subplots(figsize=(5.4, 4.6))
        image = ax.imshow(matrix, cmap="Blues")
        ax.set(
            title=f"{config['model_name']} confusion matrix",
            xlabel="Predicted label",
            ylabel="True label",
            xticks=np.arange(class_count),
            yticks=np.arange(class_count),
            xticklabels=label_names,
            yticklabels=label_names,
        )
        for row_index in range(class_count):
            for col_index in range(class_count):
                ax.text(col_index, row_index, str(matrix[row_index, col_index]), ha="center", va="center")
        fig.colorbar(image, ax=ax, fraction=0.045)
        fig.tight_layout()
        fig.savefig(output_dir / f"{model_type}_confusion_matrix.png", dpi=160)
        plt.close(fig)

    comparison = pd.DataFrame(rows).sort_values("f1_macro", ascending=False)
    comparison.to_csv(output_dir / "model_comparison.csv", index=False)
    (output_dir / "test_metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (output_dir / "best_model.json").write_text(
        json.dumps({"best_by_macro_f1": str(comparison.iloc[0]["model"])}, indent=2) + "\n",
        encoding="utf-8",
    )
    _write_error_analysis(prepared, predictions_by_model, label_names, output_dir)
    print(comparison.to_string(index=False))
    return summary


def _write_error_analysis(
    prepared: dict[str, np.ndarray],
    predictions_by_model: dict[str, np.ndarray],
    label_names: list[str],
    output_dir: Path,
) -> None:
    """Save five shared test examples with at least one model error and review cues."""
    test_indices = prepared["test_indices"].astype(np.int64, copy=False)
    true = prepared["labels"][test_indices]
    all_errors = np.zeros(len(test_indices), dtype=bool)
    for predictions in predictions_by_model.values():
        all_errors |= predictions != true
    error_positions = np.flatnonzero(all_errors)[:5]
    max_length = int(json.loads((output_dir / "manifest.json").read_text(encoding="utf-8"))["max_sequence_length"])
    rows: list[dict[str, Any]] = []
    for position in error_positions:
        source_index = int(test_indices[position])
        text = str(prepared["texts"][source_index])
        wrong_models = [
            model_type.upper()
            for model_type, predictions in predictions_by_model.items()
            if int(predictions[position]) != int(true[position])
        ]
        tokens = text.split()
        if len(tokens) > max_length:
            reason = "Long review was truncated to the shared maximum sequence length; later sentiment context may be lost."
        elif any(token in {"not", "no", "never", "nor", "but", "although"} for token in tokens):
            reason = "Negation or contrast may make the sentiment cues ambiguous."
        else:
            reason = "Mixed or context-dependent wording is a plausible source; inspect the excerpt manually."
        row: dict[str, Any] = {
            "text_excerpt": text[:400],
            "true_label": label_names[int(true[position])],
            "incorrect_models": ", ".join(wrong_models),
            "review_note": reason,
        }
        for model_type, predictions in predictions_by_model.items():
            row[f"{model_type}_prediction"] = label_names[int(predictions[position])]
        rows.append(row)
    pd.DataFrame(rows).to_csv(output_dir / "error_analysis.csv", index=False)


def _load_vocabulary(output_dir: Path) -> dict[str, int]:
    raw = json.loads((output_dir / "vocabulary.json").read_text(encoding="utf-8"))
    return {word: int(index) for word, index in raw.items()}


@lru_cache(maxsize=1)
def _load_prediction_resources(output_dir_string: str) -> dict[str, Any]:
    """Cache vocab, frozen vectors, and saved models for repeated predictions."""
    output_dir = Path(output_dir_string)
    manifest = json.loads((output_dir / "manifest.json").read_text(encoding="utf-8"))
    label_to_index = json.loads((output_dir / "label_mapping.json").read_text(encoding="utf-8"))
    label_names = [label for label, _ in sorted(label_to_index.items(), key=lambda item: item[1])]
    embedding_matrix = np.load(output_dir / "embedding_matrix.npy")
    vocab = _load_vocabulary(output_dir)
    models = {
        name: _load_trained_model(name, output_dir, embedding_matrix, len(label_names))[0]
        for name in ("ann", "rnn", "lstm")
    }
    return {
        "manifest": manifest,
        "embedding_matrix": embedding_matrix,
        "vocabulary": vocab,
        "label_names": label_names,
        "models": models,
    }


def predict_document(raw_text: str, model_name: str, output_dir: Path = OUTPUT_DIR) -> str:
    """Predict a label from raw text using saved artifacts, without training."""
    model_type = model_name.strip().lower()
    if model_type not in {"ann", "rnn", "lstm"}:
        raise ValueError("model_name must be 'ann', 'rnn', or 'lstm'")
    # This is the same Assignment 1 cleaning logic used for Phase 1/2 inference.
    from scripts.text_preprocessing import clean_text

    resources = _load_prediction_resources(str(output_dir.resolve()))
    cleaned = clean_text(raw_text)
    tokens = cleaned.split()
    vocab = resources["vocabulary"]
    sequence_length = int(resources["manifest"]["max_sequence_length"])
    token_ids = [vocab.get(token, 1) for token in tokens[:sequence_length]]
    token_ids += [0] * (sequence_length - len(token_ids))
    model = resources["models"][model_type]
    with torch.no_grad():
        if model_type == "ann":
            valid_ids = [index for index in token_ids if index >= 2]
            if valid_ids:
                vector = resources["embedding_matrix"][valid_ids].mean(axis=0, keepdims=True)
            else:
                vector = np.zeros((1, resources["embedding_matrix"].shape[1]), dtype=np.float32)
            logits = model(torch.from_numpy(vector.astype(np.float32, copy=False)))
        else:
            sequence = torch.tensor([token_ids], dtype=torch.long)
            length = torch.tensor([max(1, sum(index != 0 for index in token_ids))], dtype=torch.long)
            logits = model(sequence, length)
        # CrossEntropyLoss trains from logits; softmax converts them to class probabilities here.
        predicted_index = int(torch.softmax(logits, dim=1).argmax(dim=1).item())
    return resources["label_names"][predicted_index]


def demonstrate_predictions(output_dir: Path = OUTPUT_DIR) -> pd.DataFrame:
    """Run five raw reviews through each saved model and persist the labels."""
    records: list[dict[str, str]] = []
    for example_id, raw_text in enumerate(EXAMPLE_REVIEWS, start=1):
        row = {"example": str(example_id), "raw_text": raw_text}
        for model_name in ("ann", "rnn", "lstm"):
            row[model_name] = predict_document(raw_text, model_name, output_dir)
        records.append(row)
    result = pd.DataFrame(records)
    result.to_csv(output_dir / "prediction_examples.csv", index=False)
    return result


def run_part2(output_dir: Path = OUTPUT_DIR, skip_training: bool = False) -> None:
    """Train the sequence models, then complete shared evaluation and inference."""
    output_dir.mkdir(parents=True, exist_ok=True)
    prepared = load_prepared(output_dir)
    embedding_matrix = np.load(output_dir / "embedding_matrix.npy")
    if not skip_training:
        train_sequence_model("rnn", prepared, embedding_matrix, output_dir)
        train_sequence_model("lstm", prepared, embedding_matrix, output_dir)
    evaluate_all_models(output_dir)
    print("\nPredictions on five raw text examples:")
    print(demonstrate_predictions(output_dir).to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluate-only", action="store_true", help="evaluate saved ANN/RNN/LSTM checkpoints")
    args = parser.parse_args()
    run_part2(skip_training=args.evaluate_only)


if __name__ == "__main__":
    main()
