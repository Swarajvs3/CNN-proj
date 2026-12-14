"""Train a CNN on CIFAR-10 and evaluate it on the held-out test set.

Usage:
    python train.py                         # defaults: up to 50 epochs, early stopping
    python train.py --epochs 30 --lr 1e-3   # custom settings
"""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from src.data import CLASS_NAMES, get_dataloaders
from src.engine import EarlyStopping, evaluate, train_one_epoch
from src.model import SimpleCNN
from src.reporting import plot_confusion_matrix, plot_history, save_classification_report

MIN_EPOCHS = 10  # assignment requirement: always train at least this many epochs


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="CIFAR-10 CNN classifier")
    p.add_argument("--data-dir", default="data", help="where CIFAR-10 is downloaded")
    p.add_argument("--output-dir", default="outputs", help="where results are saved")
    p.add_argument("--epochs", type=int, default=50, help="maximum number of epochs")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--dropout", type=float, default=0.4)
    p.add_argument("--patience", type=int, default=7, help="early-stopping patience (epochs)")
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def main() -> None:
    args = parse_args()
    if args.epochs < MIN_EPOCHS:
        raise ValueError(f"--epochs must be at least {MIN_EPOCHS}")

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Device: {device}")

    train_loader, val_loader, test_loader = get_dataloaders(
        args.data_dir, args.batch_size, num_workers=args.num_workers, seed=args.seed
    )

    model = SimpleCNN(num_classes=len(CLASS_NAMES), dropout=args.dropout).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: {n_params:,}")

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)
    checkpoint_path = out_dir / "best_model.pt"
    early_stopping = EarlyStopping(args.patience, checkpoint_path)

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc, _, _ = evaluate(model, val_loader, criterion, device)
        scheduler.step(val_loss)

        for key, value in zip(history, (train_loss, train_acc, val_loss, val_acc)):
            history[key].append(value)

        improved = early_stopping.step(val_loss, model)
        print(
            f"Epoch {epoch:02d}/{args.epochs} | "
            f"train loss {train_loss:.4f} acc {train_acc:.4f} | "
            f"val loss {val_loss:.4f} acc {val_acc:.4f}"
            f"{'  *best*' if improved else ''}"
        )

        # Early stopping only becomes active once the minimum epoch count is reached.
        if early_stopping.should_stop and epoch >= MIN_EPOCHS:
            print(f"Early stopping at epoch {epoch} (no val-loss improvement for {args.patience} epochs).")
            break

    # Final evaluation with the best checkpoint (lowest validation loss).
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    test_loss, test_acc, y_true, y_pred = evaluate(model, test_loader, criterion, device)
    print(f"\nTest loss: {test_loss:.4f} | Test accuracy: {test_acc:.4f}\n")

    report = save_classification_report(y_true, y_pred, CLASS_NAMES, out_dir / "classification_report.txt")
    print(report)
    plot_confusion_matrix(y_true, y_pred, CLASS_NAMES, out_dir / "confusion_matrix.png")
    plot_history(history, out_dir / "training_curves.png")
    (out_dir / "history.json").write_text(json.dumps(history, indent=2))
    print(f"Results saved to: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
