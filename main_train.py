"""
Project 3 – Image Classification with CNN vs MLP
=================================================
Improvements over the baseline version
---------------------------------------
Architecture
  - 3 convolutional blocks (16 → 32 → 64 filters) with BatchNormalization
  - GlobalAveragePooling2D replaces Flatten + Dense(64) head
  - L2 regularization on the Dense(64) hidden layer
  - Fewer trainable parameters than the MLP baseline

Training
  - Cosine-decay learning rate schedule (replaces ReduceLROnPlateau)
  - EarlyStopping patience raised to 8 epochs; epoch cap raised to 60
  - tf.data augmentation pipeline: RandomTranslation + GaussianNoise

Analysis
  - Grad-CAM heatmaps on misclassified test examples
  - t-SNE embedding of the penultimate CNN layer
  - Expected Calibration Error (ECE) reliability diagram
  - Full classification report for both CNN and MLP
  - Version-stamped metrics.json with relative paths

Usage
-----
    python main_train.py

Outputs (in ./figures/ and project root)
-----------------------------------------
  figures/sample_images.png
  figures/class_distribution.png
  figures/training_curves.png
  figures/confusion_matrix.png
  figures/per_class_f1.png
  figures/sample_predictions.png
  figures/filter_visualization.png
  figures/gradcam.png
  figures/tsne_embeddings.png
  figures/calibration.png
  cnn_project3.keras
  mlp_project3.keras
  metrics.json
"""

from __future__ import annotations

import json
import os
import platform
import sys
from pathlib import Path

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import tensorflow as tf
from sklearn.manifold import TSNE
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from tensorflow import keras
from tensorflow.keras import layers, regularizers

from dataset_generator import CLASS_NAMES, NOISE_STD, NUM_CLASSES, generate_dataset

# ──────────────────────────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────────────────────────

SEED = 42
PROJECT_DIR = Path(__file__).resolve().parent
FIGURES_DIR = PROJECT_DIR / "figures"
METRICS_PATH = PROJECT_DIR / "metrics.json"
CNN_MODEL_PATH = PROJECT_DIR / "cnn_project3.keras"
MLP_MODEL_PATH = PROJECT_DIR / "mlp_project3.keras"
FIGURES_DIR.mkdir(exist_ok=True)

np.random.seed(SEED)
tf.random.set_seed(SEED)

TRAIN_PER_CLASS = 600
VAL_PER_CLASS   = 150
TEST_PER_CLASS  = 300
EPOCHS          = 60     # raised — early stopping governs actual length
BATCH           = 64
L2_REG          = 1e-4


# ──────────────────────────────────────────────────────────────────────────────
# Model definitions
# ──────────────────────────────────────────────────────────────────────────────

def build_cnn(input_shape: tuple = (28, 28, 1),
              num_classes: int = NUM_CLASSES) -> keras.Model:
    """3-block CNN with BatchNorm, GlobalAveragePooling, and L2 regularization.

    Block 1: Conv2D(16) → BN → ReLU → MaxPool(2×2)  →  14×14×16
    Block 2: Conv2D(32) → BN → ReLU → MaxPool(2×2)  →   7×7×32
    Block 3: Conv2D(64) → BN → ReLU                 →   7×7×64
    GAP                                              →      64
    Dense(64, ReLU, L2) → Dropout(0.20)
    Dense(num_classes, Softmax)

    GlobalAveragePooling2D averages each of the 64 feature maps to a single
    scalar, giving translation tolerance and acting as strong regularization
    without extra learned parameters.
    """
    return keras.Sequential(
        [
            keras.Input(shape=input_shape),

            # Block 1
            layers.Conv2D(16, (3, 3), padding="same", use_bias=False),
            layers.BatchNormalization(),
            layers.Activation("relu"),
            layers.MaxPooling2D((2, 2)),

            # Block 2
            layers.Conv2D(32, (3, 3), padding="same", use_bias=False),
            layers.BatchNormalization(),
            layers.Activation("relu"),
            layers.MaxPooling2D((2, 2)),

            # Block 3 (no pooling — preserves 7×7 spatial resolution for Grad-CAM)
            layers.Conv2D(64, (3, 3), padding="same", use_bias=False),
            layers.BatchNormalization(),
            layers.Activation("relu"),

            layers.Dropout(0.25),

            # Spatial → vector
            layers.GlobalAveragePooling2D(),

            # Classifier head
            layers.Dense(64, activation="relu",
                         kernel_regularizer=regularizers.l2(L2_REG)),
            layers.Dropout(0.20),
            layers.Dense(num_classes, activation="softmax"),
        ],
        name="CNN",
    )


def build_mlp(input_shape: tuple = (28, 28, 1),
              num_classes: int = NUM_CLASSES) -> keras.Model:
    """Flat MLP baseline — unchanged from the original experiment."""
    return keras.Sequential(
        [
            keras.Input(shape=input_shape),
            layers.Flatten(),
            layers.Dense(256, activation="relu"),
            layers.Dropout(0.30),
            layers.Dense(128, activation="relu"),
            layers.Dropout(0.30),
            layers.Dense(num_classes, activation="softmax"),
        ],
        name="MLP",
    )


# ──────────────────────────────────────────────────────────────────────────────
# Training utilities
# ──────────────────────────────────────────────────────────────────────────────

def make_lr_schedule(n_train: int, epochs: int = EPOCHS,
                     batch: int = BATCH) -> keras.optimizers.schedules.CosineDecay:
    """Cosine decay: 1e-3 → 1e-5 over all training steps."""
    steps_per_epoch = int(np.ceil(n_train / batch))
    return keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=1e-3,
        decay_steps=epochs * steps_per_epoch,
        alpha=1e-2,   # final LR = alpha × initial = 1e-5
    )


def make_callbacks() -> list:
    return [
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=8,                  # raised from 5
            restore_best_weights=True,
            verbose=1,
        ),
    ]


def make_augmented_ds(X: np.ndarray, y: np.ndarray,
                      batch: int = BATCH) -> tf.data.Dataset:
    """tf.data pipeline with online augmentation (training only)."""
    augment = keras.Sequential(
        [
            # Small translations — dataset already has baked-in shifts,
            # so this adds diversity without creating out-of-distribution samples.
            layers.RandomTranslation(0.08, 0.08,
                                     fill_mode="constant", fill_value=0.0),
            # Light extra noise on top of the baked-in NOISE_STD=0.24.
            layers.GaussianNoise(0.03),
        ],
        name="augmentation",
    )
    ds = (
        tf.data.Dataset.from_tensor_slices((X, y))
        .shuffle(buffer_size=len(y), seed=SEED)
        .batch(batch)
        .map(lambda x, lbl: (augment(x, training=True), lbl),
             num_parallel_calls=tf.data.AUTOTUNE)
        .prefetch(tf.data.AUTOTUNE)
    )
    return ds


def best_epoch(history: keras.callbacks.History) -> int:
    return int(np.argmin(history.history["val_loss"])) + 1


def rounded_history(history: keras.callbacks.History) -> dict:
    return {
        key: [round(float(v), 6) for v in vals]
        for key, vals in history.history.items()
    }


# ──────────────────────────────────────────────────────────────────────────────
# Visualizations
# ──────────────────────────────────────────────────────────────────────────────

def save_sample_images(X_train: np.ndarray, y_train: np.ndarray) -> None:
    fig, axes = plt.subplots(3, NUM_CLASSES, figsize=(NUM_CLASSES * 1.5, 5))
    for row in range(3):
        for col in range(NUM_CLASSES):
            idx = np.where(y_train == col)[0][row]
            axes[row, col].imshow(X_train[idx, :, :, 0], cmap="gray")
            axes[row, col].axis("off")
            if row == 0:
                axes[row, col].set_title(CLASS_NAMES[col],
                                         fontsize=6.5, fontweight="bold")
    plt.suptitle("3 Samples per Class — Harder Synthetic Dataset",
                 fontsize=12, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "sample_images.png", dpi=150, bbox_inches="tight")
    plt.close()


def save_class_distribution(y_train: np.ndarray) -> None:
    fig, ax = plt.subplots(figsize=(12, 4))
    counts = np.bincount(y_train, minlength=NUM_CLASSES)
    colors = plt.cm.tab20.colors[:NUM_CLASSES]
    bars = ax.bar(CLASS_NAMES, counts, color=colors)
    ax.set_xlabel("Class")
    ax.set_ylabel("Count")
    ax.set_title("Training Set Class Distribution")
    ax.set_xticks(np.arange(NUM_CLASSES))
    ax.set_xticklabels(CLASS_NAMES, rotation=35, ha="right", fontsize=9)
    for bar, count in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 5, str(count),
                ha="center", va="bottom", fontsize=8)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "class_distribution.png", dpi=150, bbox_inches="tight")
    plt.close()


def save_training_curves(cnn_history: keras.callbacks.History,
                         mlp_history: keras.callbacks.History) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for history, label, color in [
        (cnn_history, "CNN", "#2196F3"),
        (mlp_history, "MLP", "#FF5722"),
    ]:
        ep = range(1, len(history.history["accuracy"]) + 1)
        axes[0].plot(ep, history.history["accuracy"],
                     label=f"{label} Train", color=color)
        axes[0].plot(ep, history.history["val_accuracy"],
                     label=f"{label} Val", color=color, linestyle="--")
        axes[1].plot(ep, history.history["loss"],
                     label=f"{label} Train", color=color)
        axes[1].plot(ep, history.history["val_loss"],
                     label=f"{label} Val", color=color, linestyle="--")
    for ax, title, ylabel in [
        (axes[0], "Accuracy per Epoch", "Accuracy"),
        (axes[1], "Cross-Entropy Loss per Epoch", "Loss"),
    ]:
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    plt.suptitle("Training History: CNN vs MLP", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "training_curves.png", dpi=150, bbox_inches="tight")
    plt.close()


def save_confusion_matrix(y_test: np.ndarray,
                           y_pred_cnn: np.ndarray) -> np.ndarray:
    cm = confusion_matrix(y_test, y_pred_cnn)
    cm_norm = cm.astype("float") / cm.sum(axis=1, keepdims=True)
    fig, axes = plt.subplots(1, 2, figsize=(18, 8))
    for ax, data, title, fmt in [
        (axes[0], cm, "Confusion Matrix (Counts)", "d"),
        (axes[1], cm_norm, "Confusion Matrix (Normalized)", ".2f"),
    ]:
        sns.heatmap(data, annot=True, fmt=fmt, cmap="Blues", ax=ax,
                    xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
                    linewidths=0.4, cbar=True)
        ax.set_xlabel("Predicted", fontweight="bold")
        ax.set_ylabel("True", fontweight="bold")
        ax.set_title(title, fontweight="bold")
        ax.set_xticklabels(CLASS_NAMES, rotation=35, ha="right", fontsize=7.5)
        ax.set_yticklabels(CLASS_NAMES, rotation=0, fontsize=7.5)
    plt.suptitle("CNN — Test Set Confusion Matrices", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "confusion_matrix.png", dpi=150, bbox_inches="tight")
    plt.close()
    return cm


def save_per_class_f1(f1_cnn: np.ndarray, f1_mlp: np.ndarray) -> None:
    x = np.arange(NUM_CLASSES)
    w = 0.35
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.bar(x - w / 2, f1_cnn, w, label="CNN",  color="#2196F3", alpha=0.85)
    ax.bar(x + w / 2, f1_mlp, w, label="MLP",  color="#FF5722", alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(CLASS_NAMES, rotation=35, ha="right", fontsize=8.5)
    ax.set_ylabel("F1 Score")
    ax.set_ylim(0, 1.08)
    ax.set_title("Per-Class F1 Score: CNN vs MLP", fontweight="bold")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "per_class_f1.png", dpi=150, bbox_inches="tight")
    plt.close()


def save_sample_predictions(X_test: np.ndarray, y_test: np.ndarray,
                             y_pred_cnn: np.ndarray) -> None:
    rng = np.random.default_rng(7)
    sample_idx = rng.choice(len(X_test), 33, replace=False)  # 3×11 grid
    fig, axes = plt.subplots(3, 11, figsize=(16, 5))
    for i, idx in enumerate(sample_idx):
        row, col = divmod(i, 11)
        pred, true = y_pred_cnn[idx], y_test[idx]
        color = "#2ecc71" if pred == true else "#e74c3c"
        axes[row, col].imshow(X_test[idx, :, :, 0], cmap="gray")
        axes[row, col].axis("off")
        axes[row, col].set_title(
            f"P:{CLASS_NAMES[pred][:5]}\nT:{CLASS_NAMES[true][:5]}",
            fontsize=5.5, color=color, fontweight="bold")
    plt.suptitle("CNN Predictions — Green: Correct, Red: Wrong",
                 fontsize=11, fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "sample_predictions.png", dpi=150, bbox_inches="tight")
    plt.close()


def save_filter_visualization(cnn: keras.Model) -> None:
    """Visualize the 16 learned first-layer convolutional filters."""
    weights = cnn.layers[0].get_weights()[0]   # shape (3, 3, 1, 16)
    fig, axes = plt.subplots(2, 8, figsize=(12, 3.5))
    for i, ax in enumerate(axes.flat):
        f = weights[:, :, 0, i]
        f_norm = (f - f.min()) / (f.max() - f.min() + 1e-8)
        ax.imshow(f_norm, cmap="viridis")
        ax.set_title(f"F{i}", fontsize=8)
        ax.axis("off")
    plt.suptitle("CNN Layer 1 — Learned Convolutional Filters",
                 fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "filter_visualization.png", dpi=150, bbox_inches="tight")
    plt.close()


def save_gradcam(cnn: keras.Model, X_test: np.ndarray,
                 y_test: np.ndarray, y_pred_cnn: np.ndarray) -> None:
    """Grad-CAM heatmaps for up to 8 misclassified CNN examples.

    The last Conv2D layer (Block 3, 64 filters at 7×7) is used as the
    target activation map. Gradients of the predicted class score with
    respect to these activations identify which spatial regions were most
    influential in the (wrong) prediction.
    """
    # Build a sub-model that outputs (last_conv_activations, final_predictions)
    last_conv = next(
        layer for layer in reversed(cnn.layers)
        if isinstance(layer, layers.Conv2D)
    )
    grad_model = keras.Model(
        inputs=cnn.inputs,
        outputs=[last_conv.output, cnn.output],
    )

    error_idx = np.where(y_pred_cnn != y_test)[0]
    if len(error_idx) == 0:
        print("  No misclassifications — skipping Grad-CAM.")
        return

    n_show = min(8, len(error_idx))
    rng = np.random.default_rng(99)
    chosen = rng.choice(error_idx, n_show, replace=False)

    fig, axes = plt.subplots(2, n_show, figsize=(n_show * 2.2, 5))
    for col, idx in enumerate(chosen):
        img = X_test[idx]
        img_batch = img[np.newaxis, ...]   # (1, 28, 28, 1)

        with tf.GradientTape() as tape:
            conv_out, preds = grad_model(img_batch, training=False)
            tape.watch(conv_out)
            pred_class = int(tf.argmax(preds[0]))
            class_score = preds[:, pred_class]

        grads = tape.gradient(class_score, conv_out)           # (1, 7, 7, 64)
        pooled = tf.reduce_mean(grads, axis=(0, 1, 2))         # (64,)
        heatmap = tf.reduce_sum(
            conv_out[0] * pooled, axis=-1).numpy()             # (7, 7)
        heatmap = np.maximum(heatmap, 0)
        heatmap /= (heatmap.max() + 1e-8)

        # Upsample 7×7 → 28×28 with nearest-neighbour
        heatmap_up = np.kron(heatmap, np.ones((4, 4)))

        axes[0, col].imshow(img[:, :, 0], cmap="gray")
        axes[0, col].axis("off")
        axes[0, col].set_title(
            f"True: {CLASS_NAMES[y_test[idx]][:7]}\nPred: {CLASS_NAMES[pred_class][:7]}",
            fontsize=6.5, color="#e74c3c", fontweight="bold")

        axes[1, col].imshow(img[:, :, 0], cmap="gray", alpha=0.5)
        axes[1, col].imshow(heatmap_up, cmap="jet", alpha=0.6,
                            vmin=0, vmax=1)
        axes[1, col].axis("off")

    axes[0, 0].set_ylabel("Input", fontsize=9, fontweight="bold")
    axes[1, 0].set_ylabel("Grad-CAM", fontsize=9, fontweight="bold")
    plt.suptitle("Grad-CAM: CNN Attention on Misclassified Examples",
                 fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "gradcam.png", dpi=150, bbox_inches="tight")
    plt.close()


def save_tsne(cnn: keras.Model, X_test: np.ndarray,
              y_test: np.ndarray) -> None:
    """t-SNE of the 64-dim Dense(64) embeddings coloured by true class."""
    # Extract the penultimate layer (Dense(64, relu)) output
    embed_layer = next(
        layer for layer in reversed(cnn.layers)
        if isinstance(layer, layers.Dense) and layer.units == 64
    )
    embed_model = keras.Model(inputs=cnn.inputs, outputs=embed_layer.output)
    embeddings = embed_model.predict(X_test, batch_size=256, verbose=0)

    print("  Running t-SNE (this may take ~30 s)...")
    tsne = TSNE(n_components=2, perplexity=30, random_state=SEED, n_iter=1000)
    proj = tsne.fit_transform(embeddings)

    fig, ax = plt.subplots(figsize=(10, 8))
    cmap = plt.cm.get_cmap("tab20", NUM_CLASSES)
    for cls in range(NUM_CLASSES):
        mask = y_test == cls
        ax.scatter(proj[mask, 0], proj[mask, 1],
                   label=CLASS_NAMES[cls], s=12, alpha=0.65,
                   color=cmap(cls))
    ax.legend(fontsize=7.5, markerscale=2.0, bbox_to_anchor=(1.01, 1),
              loc="upper left")
    ax.set_title("t-SNE of CNN Penultimate Layer (Dense 64) — Test Set",
                 fontweight="bold")
    ax.set_xlabel("t-SNE 1")
    ax.set_ylabel("t-SNE 2")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "tsne_embeddings.png", dpi=150, bbox_inches="tight")
    plt.close()


def save_calibration(cnn: keras.Model, mlp: keras.Model,
                     X_test: np.ndarray, y_test: np.ndarray) -> None:
    """Expected Calibration Error (ECE) reliability diagrams for CNN and MLP.

    ECE measures whether the model's confidence matches its empirical accuracy.
    A perfectly calibrated model has all points on the diagonal.
    A model above the diagonal is under-confident; below is over-confident.
    """
    n_bins = 10
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for ax, model, name, color in [
        (axes[0], cnn, "CNN", "#2196F3"),
        (axes[1], mlp, "MLP", "#FF5722"),
    ]:
        probs = model.predict(X_test, batch_size=256, verbose=0)   # (N, C)
        confidence = probs.max(axis=1)
        predicted  = probs.argmax(axis=1)
        correct    = (predicted == y_test).astype(float)

        bin_edges  = np.linspace(0.0, 1.0, n_bins + 1)
        bin_acc    = np.zeros(n_bins)
        bin_conf   = np.zeros(n_bins)
        bin_count  = np.zeros(n_bins, dtype=int)

        for b in range(n_bins):
            lo, hi = bin_edges[b], bin_edges[b + 1]
            mask = (confidence > lo) & (confidence <= hi)
            if mask.sum() > 0:
                bin_acc[b]   = correct[mask].mean()
                bin_conf[b]  = confidence[mask].mean()
                bin_count[b] = mask.sum()

        ece = float(np.sum(bin_count * np.abs(bin_acc - bin_conf)) / len(y_test))

        bw = 1.0 / n_bins
        ax.bar(bin_edges[:-1], bin_acc, width=bw, align="edge",
               alpha=0.75, color=color, label="Accuracy per bin")
        ax.plot([0, 1], [0, 1], "k--", lw=1.5, label="Perfect calibration")
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.set_xlabel("Confidence")
        ax.set_ylabel("Accuracy")
        ax.set_title(f"{name} Reliability Diagram\nECE = {ece:.4f}",
                     fontweight="bold")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)

    plt.suptitle("Model Calibration — CNN vs MLP", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "calibration.png", dpi=150, bbox_inches="tight")
    plt.close()


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

def main() -> None:
    # ── Dataset ────────────────────────────────────────────────────────────────
    print("\n=== Dataset Generation ===")
    (X_train, y_train), (X_val, y_val), (X_test, y_test) = generate_dataset(
        n_per_class_train=TRAIN_PER_CLASS,
        n_per_class_val=VAL_PER_CLASS,
        n_per_class_test=TEST_PER_CLASS,
        seed=SEED,
    )
    assert X_train.min() >= 0.0 and X_train.max() <= 1.0, "Normalization error"
    print(f"  Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")
    print(f"  Pixel range: [{X_train.min():.3f}, {X_train.max():.3f}]")

    save_sample_images(X_train, y_train)
    save_class_distribution(y_train)
    print("  Saved dataset figures.")

    # ── Models ─────────────────────────────────────────────────────────────────
    print("\n=== Model Summaries ===")
    cnn = build_cnn()
    mlp = build_mlp()
    cnn.summary()
    mlp.summary()

    # ── Training — CNN ─────────────────────────────────────────────────────────
    print("\n=== Training CNN ===")
    train_ds = make_augmented_ds(X_train, y_train, batch=BATCH)
    cnn_lr   = make_lr_schedule(len(y_train), epochs=EPOCHS, batch=BATCH)
    cnn.compile(
        optimizer=keras.optimizers.Adam(learning_rate=cnn_lr),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    cnn_history = cnn.fit(
        train_ds,
        epochs=EPOCHS,
        validation_data=(X_val, y_val),
        callbacks=make_callbacks(),
        verbose=1,
    )

    # ── Training — MLP ─────────────────────────────────────────────────────────
    print("\n=== Training MLP ===")
    mlp_lr = make_lr_schedule(len(y_train), epochs=EPOCHS, batch=BATCH)
    mlp.compile(
        optimizer=keras.optimizers.Adam(learning_rate=mlp_lr),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    mlp_history = mlp.fit(
        X_train, y_train,
        epochs=EPOCHS,
        batch_size=BATCH,
        validation_data=(X_val, y_val),
        callbacks=make_callbacks(),
        verbose=1,
    )

    # ── Save models ────────────────────────────────────────────────────────────
    cnn.save(CNN_MODEL_PATH)
    mlp.save(MLP_MODEL_PATH)
    print(f"\n  Saved CNN → {CNN_MODEL_PATH.name}")
    print(f"  Saved MLP → {MLP_MODEL_PATH.name}")

    # ── Evaluation ─────────────────────────────────────────────────────────────
    print("\n=== Test Set Evaluation ===")
    y_pred_cnn = np.argmax(cnn.predict(X_test, verbose=0), axis=1)
    y_pred_mlp = np.argmax(mlp.predict(X_test, verbose=0), axis=1)

    cnn_acc  = accuracy_score(y_test, y_pred_cnn)
    cnn_prec = precision_score(y_test, y_pred_cnn, average="macro")
    cnn_rec  = recall_score(y_test, y_pred_cnn, average="macro")
    cnn_f1   = f1_score(y_test, y_pred_cnn, average="macro")
    f1_cnn   = f1_score(y_test, y_pred_cnn, average=None)

    mlp_acc  = accuracy_score(y_test, y_pred_mlp)
    mlp_prec = precision_score(y_test, y_pred_mlp, average="macro")
    mlp_rec  = recall_score(y_test, y_pred_mlp, average="macro")
    mlp_f1   = f1_score(y_test, y_pred_mlp, average="macro")
    f1_mlp   = f1_score(y_test, y_pred_mlp, average=None)

    print(f"\n  CNN — Acc: {cnn_acc:.4f}  Prec: {cnn_prec:.4f}  "
          f"Rec: {cnn_rec:.4f}  F1: {cnn_f1:.4f}")
    print(f"  MLP — Acc: {mlp_acc:.4f}  Prec: {mlp_prec:.4f}  "
          f"Rec: {mlp_rec:.4f}  F1: {mlp_f1:.4f}")
    print(f"\n  Accuracy gap: {(cnn_acc - mlp_acc) * 100:.2f} pp")

    print("\n--- CNN Classification Report ---")
    print(classification_report(y_test, y_pred_cnn, target_names=CLASS_NAMES))
    print("\n--- MLP Classification Report ---")
    print(classification_report(y_test, y_pred_mlp, target_names=CLASS_NAMES))

    # ── Figures ────────────────────────────────────────────────────────────────
    print("\n=== Saving Figures ===")
    save_training_curves(cnn_history, mlp_history)
    cm = save_confusion_matrix(y_test, y_pred_cnn)
    save_per_class_f1(f1_cnn, f1_mlp)
    save_sample_predictions(X_test, y_test, y_pred_cnn)
    save_filter_visualization(cnn)
    print("  Saved standard figures.")

    print("  Running Grad-CAM...")
    save_gradcam(cnn, X_test, y_test, y_pred_cnn)

    print("  Running t-SNE...")
    save_tsne(cnn, X_test, y_test)

    print("  Computing calibration...")
    save_calibration(cnn, mlp, X_test, y_test)

    print("  All figures saved.")

    # ── Metrics JSON ───────────────────────────────────────────────────────────
    cnn_best = best_epoch(cnn_history)
    mlp_best = best_epoch(mlp_history)

    metrics: dict = {
        "_meta": {
            "run_timestamp": __import__("datetime").datetime.now().isoformat(),
            "python_version": sys.version,
            "tensorflow_version": tf.__version__,
            "platform": platform.platform(),
        },
        "dataset": {
            "name": "Harder Synthetic Geometric Pattern Dataset",
            "classes": CLASS_NAMES,
            "num_classes": NUM_CLASSES,
            "image_shape": [28, 28, 1],
            "noise_std": NOISE_STD,
            "train_per_class": TRAIN_PER_CLASS,
            "val_per_class": VAL_PER_CLASS,
            "test_per_class": TEST_PER_CLASS,
            "total_train": int(len(y_train)),
            "total_val":   int(len(y_val)),
            "total_test":  int(len(y_test)),
            "confusable_pairs": [
                ["Diagonal 35deg", "Diagonal 50deg"],
                ["Circle", "Ellipse"],
                ["Rectangle", "Tilted Rectangle"],
                ["Ellipse", "Rotated Ellipse 45"],
            ],
            "model_files": {
                "cnn": "cnn_project3.keras",   # relative paths
                "mlp": "mlp_project3.keras",
            },
        },
        "cnn": {
            "test_accuracy":     round(float(cnn_acc), 4),
            "test_precision":    round(float(cnn_prec), 4),
            "test_recall":       round(float(cnn_rec), 4),
            "test_f1":           round(float(cnn_f1), 4),
            "epochs_trained":    len(cnn_history.history["accuracy"]),
            "best_epoch":        cnn_best,
            "best_val_accuracy": round(float(max(cnn_history.history["val_accuracy"])), 4),
            "best_val_loss":     round(float(min(cnn_history.history["val_loss"])), 6),
            "parameters":        int(cnn.count_params()),
            "per_class_f1":      {CLASS_NAMES[i]: round(float(f1_cnn[i]), 4)
                                  for i in range(NUM_CLASSES)},
            "classification_report": classification_report(
                y_test, y_pred_cnn, target_names=CLASS_NAMES, output_dict=True),
            "confusion_matrix": cm.tolist(),
            "history": rounded_history(cnn_history),
        },
        "mlp": {
            "test_accuracy":     round(float(mlp_acc), 4),
            "test_precision":    round(float(mlp_prec), 4),
            "test_recall":       round(float(mlp_rec), 4),
            "test_f1":           round(float(mlp_f1), 4),
            "epochs_trained":    len(mlp_history.history["accuracy"]),
            "best_epoch":        mlp_best,
            "best_val_accuracy": round(float(max(mlp_history.history["val_accuracy"])), 4),
            "best_val_loss":     round(float(min(mlp_history.history["val_loss"])), 6),
            "parameters":        int(mlp.count_params()),
            "per_class_f1":      {CLASS_NAMES[i]: round(float(f1_mlp[i]), 4)
                                  for i in range(NUM_CLASSES)},
            "classification_report": classification_report(
                y_test, y_pred_mlp, target_names=CLASS_NAMES, output_dict=True),
            "history": rounded_history(mlp_history),
        },
    }

    with METRICS_PATH.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    # ── Summary ────────────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("FINAL RESULTS")
    print("=" * 60)
    print(f"  CNN Test Accuracy  : {cnn_acc * 100:.2f}%"
          f"  (best epoch {cnn_best}/{len(cnn_history.history['accuracy'])},"
          f" {cnn.count_params():,} params)")
    print(f"  MLP Test Accuracy  : {mlp_acc * 100:.2f}%"
          f"  (best epoch {mlp_best}/{len(mlp_history.history['accuracy'])},"
          f" {mlp.count_params():,} params)")
    print(f"  Accuracy gap       : {(cnn_acc - mlp_acc) * 100:.2f} pp")
    print(f"  Metrics → {METRICS_PATH.name}")
    print(f"  Figures → {FIGURES_DIR.name}/")
    print("=" * 60)


if __name__ == "__main__":
    main()
