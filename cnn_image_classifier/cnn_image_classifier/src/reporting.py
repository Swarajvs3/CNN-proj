"""Metrics reports and plots."""

from pathlib import Path
from typing import Dict, List, Sequence

import matplotlib
matplotlib.use("Agg")  # headless backend: safe on servers without a display
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix


def save_classification_report(
    y_true: np.ndarray, y_pred: np.ndarray, class_names: Sequence[str], out_path: Path
) -> str:
    """Print and save precision / recall / F1 per class."""
    report = classification_report(y_true, y_pred, target_names=class_names, digits=4)
    out_path.write_text(report)
    return report


def plot_confusion_matrix(
    y_true: np.ndarray, y_pred: np.ndarray, class_names: Sequence[str], out_path: Path
) -> None:
    cm = confusion_matrix(y_true, y_pred)
    fig, axes = plt.subplots(1, 2, figsize=(18, 7))
    for ax, data, fmt, title in (
        (axes[0], cm, "d", "Confusion matrix (counts)"),
        (axes[1], cm / cm.sum(axis=1, keepdims=True), ".2f", "Confusion matrix (row-normalised)"),
    ):
        sns.heatmap(data, annot=True, fmt=fmt, cmap="Blues", cbar=False,
                    xticklabels=class_names, yticklabels=class_names, ax=ax)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(title)
        ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_history(history: Dict[str, List[float]], out_path: Path) -> None:
    """Plot loss and accuracy curves for train vs. validation."""
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, key, label in ((axes[0], "loss", "Loss"), (axes[1], "acc", "Accuracy")):
        ax.plot(epochs, history[f"train_{key}"], label="train")
        ax.plot(epochs, history[f"val_{key}"], label="validation")
        ax.set_xlabel("Epoch")
        ax.set_ylabel(label)
        ax.set_title(f"{label} per epoch")
        ax.legend()
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
