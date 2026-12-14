# CNN Image Classifier (CIFAR-10, PyTorch)

A CNN built from scratch to classify the 10 classes of CIFAR-10 (60,000 32x32 colour images),
with data augmentation, early stopping, and a full evaluation report.

## Project structure

```
cnn_image_classifier/
├── train.py            # entry point: train, early-stop, evaluate, save results
├── requirements.txt
└── src/
    ├── data.py         # dataset loading, train/val/test split, augmentation
    ├── model.py        # CNN architecture
    ├── engine.py       # train/eval loops + EarlyStopping
    └── reporting.py    # classification report, confusion matrix, curves
```

## Quick start

```bash
python -m venv venv && source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
python train.py
```

CIFAR-10 downloads automatically into `data/` on first run. A GPU is used if available
(CPU works too, just slower). Options: `python train.py --help`.

## Model

| Block | Layers | Output (C x H x W) |
|------|--------|--------------------|
| 1 | Conv3x3(3→32) · BatchNorm · ReLU · MaxPool | 32 x 16 x 16 |
| 2 | Conv3x3(32→64) · BatchNorm · ReLU · MaxPool | 64 x 8 x 8 |
| 3 | Conv3x3(64→128) · BatchNorm · ReLU · MaxPool | 128 x 4 x 4 |
| 4 | Conv3x3(128→256) · BatchNorm · ReLU · MaxPool | 256 x 2 x 2 |
| Head | Flatten · Dropout · Linear(1024→256) · ReLU · Dropout · Linear(256→10) | 10 logits |

Four convolutional layers (requirement: at least three), each followed by activation and pooling,
and a fully connected output layer.

## Training setup

- **Data split:** 45,000 train / 5,000 validation (from the training set) / 10,000 test.
- **Augmentation (train only):** random crop with padding, horizontal flip, rotation (±15°),
  zoom (scale 0.9–1.1), colour jitter. Validation and test images are never augmented.
- **Regularization:** BatchNorm, Dropout (0.4), AdamW weight decay.
- **Optimization:** AdamW + ReduceLROnPlateau on validation loss, cross-entropy loss.
- **Early stopping:** monitors validation loss (patience 7), restores the best checkpoint.
  Training always runs at least 10 epochs (default maximum: 50).

## Outputs (saved to `outputs/`)

- `best_model.pt` – weights with the lowest validation loss
- `classification_report.txt` – precision, recall, F1-score per class (+ macro/weighted averages)
- `confusion_matrix.png` – counts and row-normalised
- `training_curves.png` / `history.json` – loss and accuracy per epoch

## Expected results

Typically around 85–88% test accuracy on CIFAR-10. Exact numbers vary with hardware and seed;
the commonly confused classes are cat/dog and automobile/truck.

## Possible extensions

Deeper residual blocks, learning-rate warmup/OneCycle, mixed-precision training,
or swapping in Fashion-MNIST (change the dataset class, 1 input channel, and normalisation constants).
