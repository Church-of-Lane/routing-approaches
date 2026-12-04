"""
Trains the machine learning routing model (Keras), and writes its weights, checkpoints and training curve.

Task: given an IRC chat, score from 0 to 1 whether a candidate (someone who spoke in the last
CANDIDATE_POOL messages, other than the speaker) replies to the latest message. Each training point is
one (message, candidate) pair from the irc-disentanglement train split, labeled by whether that
candidate replied. About 6% of points are positive.

Model (the 3 hidden layer, features-only model from the layer sweep in models/models.md, the one submitted):
    37 hand-made features per (message, candidate), from up to the last 100 messages:
    mentions of the candidate, how recently they and the speaker spoke and addressed each other,
    how much they've been talking, topic overlap, and what the message looks like
    (MachineLearning.compute_features in machine_learning.py lists all of them)
        -> Dense 64 relu -> Dense 32 relu -> Dense 16 relu -> Dense 1 sigmoid
    5,057 parameters. The text branch (embedding + LSTM over the last 20 messages) is turned off:
    with it, the model had ~478k parameters and did no better on dev (models.md, v4 mute vs slowpoke).
    2, 3 and 4 hidden layers tied on dev, and 3 had the best F1 (models.md, layer sweep without the text branch).
    The layers are built by MachineLearning.get_model_architecture in machine_learning.py.

Outputs (in weights/):
    ml.weights.h5               the final weights (the best epoch by val loss), loaded by ml_inference.py
    checkpoints/                a checkpoint every time val loss improves, so a crash doesn't lose the run
    ml_history.json             loss and metrics per epoch
    ml_training_curve.png       the training curve: train vs validation loss, F1 and AUC per epoch

Usage: python ml_train.py
"""

import json
import random
from pathlib import Path
from time import time

import keras
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from tqdm.keras import TqdmCallback

from machine_learning import FEATURE_COUNT, ROUTING_CUTOFF, SEED, VALIDATION_SPLIT, MachineLearning
from util import FOLDER, load_messaged_split

# === Architecture ===
USE_TEXT       = False     # features only. The text branch added ~470k parameters and nothing on dev
FEATURE_LAYERS = (64,)     # dense layers on the features (before the join with the text branch, when there is one)
HEAD_LAYERS    = (32, 16)  # dense layers after the join

# === Training ===
EPOCHS          = 100      # upper limit. Early stopping ends training well before this
BATCH_SIZE      = 512
LEARNING_RATE   = 1e-4     # Adam. 1e-3 learned almost everything in the first epoch, so the curve couldn't be seen
POSITIVE_WEIGHT = 3.0      # class weight on positives. Moves the F1-optimal threshold of the unweighted model (~0.25) to ROUTING_CUTOFF
PATIENCE        = 5        # epochs without a better val loss before stopping (the best epoch's weights are restored)
LOSS            = "binary_crossentropy"

# === Outputs ===
WEIGHTS_DIR    = FOLDER / "weights"
WEIGHTS_PATH   = WEIGHTS_DIR / "ml.weights.h5"
CHECKPOINT_DIR = WEIGHTS_DIR / "checkpoints"
HISTORY_PATH   = WEIGHTS_DIR / "ml_history.json"
CURVE_PATH     = WEIGHTS_DIR / "ml_training_curve.png"


def fit(model: MachineLearning, x_train: dict[str, np.ndarray], t_train: np.ndarray, x_valid: dict[str, np.ndarray],
        t_valid: np.ndarray, feature_count: int = FEATURE_COUNT, feature_layers: tuple[int, ...] = FEATURE_LAYERS,
        head_layers: tuple[int, ...] = HEAD_LAYERS, checkpoint_dir: Path | None = None) -> tuple[keras.Model, keras.callbacks.History]:
    """
    Builds a fresh model and fits it on already formatted data. Early stopping watches val loss, and restores the
    best epoch's weights at the end. With a checkpoint_dir, the weights are also written there whenever val loss improves
    """
    print(f"=== Training up to {EPOCHS} epochs ===")

    network = model.get_model_architecture(feature_count, feature_layers, head_layers)
    network.summary()

    network.compile(
        optimizer = keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss      = LOSS,
        metrics   = [keras.metrics.Precision(), keras.metrics.F1Score(threshold=ROUTING_CUTOFF, average="micro"), keras.metrics.AUC()],
    )

    callbacks = [
        TqdmCallback(verbose=1),
        keras.callbacks.EarlyStopping(monitor="val_loss", mode="min", patience=PATIENCE, restore_best_weights=True),
    ]

    if checkpoint_dir is not None:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        callbacks.append(keras.callbacks.ModelCheckpoint(
            filepath          = str(checkpoint_dir / "epoch_{epoch:03d}.weights.h5"),
            monitor           = "val_loss",
            mode              = "min",
            save_best_only    = True,
            save_weights_only = True,
        ))

    history = network.fit(
        x_train,
        t_train,

        validation_data = (x_valid, t_valid),
        epochs          = EPOCHS,
        batch_size      = BATCH_SIZE,
        verbose         = 0,
        callbacks       = callbacks,
        class_weight    = {0: 1.0, 1: POSITIVE_WEIGHT},
    )

    return network, history


def plot_training_curve(history: dict[str, list[float]], path: Path) -> None:
    """
    Three panels: loss, F1 and AUC per epoch. Train is dashed blue and validation solid orange, and the restored
    (best) epoch is marked. The train loss is class weighted (POSITIVE_WEIGHT), but the train metrics are not
    """
    epochs = np.arange(1, len(history["loss"]) + 1)
    best   = int(np.argmin(history["val_loss"])) + 1

    train_color, valid_color = "#257de0", "#f47230"
    text, muted, grid        = "#191919", "#666666", "#e5e5e5"

    plt.rcParams.update({"font.size": 9, "text.color": text, "axes.labelcolor": muted,
                         "xtick.color": muted, "ytick.color": muted, "axes.edgecolor": muted})

    fig, axes = plt.subplots(1, 3, figsize=(6.5, 2.6))

    panels = (
        ("loss",     "Loss"),
        ("f1_score", f"F1 (cutoff {ROUTING_CUTOFF})"),
        ("auc",      "AUC"),
    )

    for ax, (metric, title) in zip(axes, panels):
        ax.plot(epochs, history[metric],          "--", color=train_color, linewidth=2, label="train")
        ax.plot(epochs, history[f"val_{metric}"], "-",  color=valid_color, linewidth=2, label="validation")
        ax.axvline(best, color=muted, linestyle=":", linewidth=1, label=f"best epoch ({best})")

        ax.set_title(title, fontsize=10, loc="left")
        ax.grid(axis="y", color=grid, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)

        ax.set_xlabel("epoch")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(path, dpi=300)
    plt.close(fig)


def clean_history(history: keras.callbacks.History) -> dict[str, list[float]]:
    return {key: np.asarray(values).tolist() for key, values in history.history.items()}


if __name__ == "__main__":
    random.seed(SEED)
    keras.utils.set_random_seed(SEED)

    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)

    model = MachineLearning(True, use_text=USE_TEXT)

    print("=== Formatting data ===")
    start = time()

    x_train, t_train = model.format_data(model.training_data)
    x_valid, t_valid = model.format_data(load_messaged_split(VALIDATION_SPLIT))

    print(f"=== Formatted data (took {time() - start:.1f}s) ===")
    print(f"Train points {len(t_train)}, validation points {len(t_valid)}, positive rate {np.mean(t_train):.4f}")

    model.model, history = fit(model, x_train, t_train, x_valid, t_valid, checkpoint_dir=CHECKPOINT_DIR)
    history = clean_history(history)

    model.save_weights(str(WEIGHTS_PATH))
    HISTORY_PATH.write_text(json.dumps(history))
    plot_training_curve(history, CURVE_PATH)

    if USE_TEXT:
        model.save_token_map(str(WEIGHTS_DIR / "token_map.json"))

    best = int(np.argmin(history["val_loss"]))
    print(f"=== Stopped after {len(history['val_loss'])} epochs; restored epoch {best + 1} "
          f"(val loss {history['val_loss'][best]:.4f}, val AUC {history['val_auc'][best]:.4f}) ===")
    print(f"=== Saved weights to {WEIGHTS_PATH}, history to {HISTORY_PATH}, training curve to {CURVE_PATH} ===")
