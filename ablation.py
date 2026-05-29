"""
Noise Ablation Study
====================
Trains CNN and MLP at five noise levels and plots the accuracy gap curve.

Usage
-----
    python ablation.py

Outputs
-------
  figures/ablation_accuracy_gap.png
  ablation_results.json

Note: This script trains 10 models (2 architectures × 5 noise levels).
Expect ~15–45 minutes on CPU. Results are cached in ablation_results.json,
so re-running skips already-completed configurations.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import accuracy_score
from tensorflow import keras
from tensorflow.keras import layers, regularizers

from dataset_generator import NUM_CLASSES, generate_dataset
from main_train import (
    BATCH, EPOCHS, SEED,
    build_cnn, build_mlp, make_augmented_ds,
    make_callbacks, make_lr_schedule,
)

PROJECT_DIR   = Path(__file__).resolve().parent
FIGURES_DIR   = PROJECT_DIR / "figures"
RESULTS_PATH  = PROJECT_DIR / "ablation_results.json"
FIGURES_DIR.mkdir(exist_ok=True)

# Noise levels to sweep
NOISE_LEVELS: list[float] = [0.00, 0.08, 0.16, 0.24, 0.32]


def train_and_eval(noise_std: float, seed: int = SEED) -> dict[str, float]:
    """Train CNN and MLP at a given noise level; return test accuracies."""
    np.random.seed(seed)
    tf.random.set_seed(seed)

    print(f"\n  noise_std={noise_std:.2f} — generating data...")
    (X_tr, y_tr), (X_val, y_val), (X_te, y_te) = generate_dataset(
        n_per_class_train=500,   # smaller for speed
        n_per_class_val=100,
        n_per_class_test=200,
        seed=seed,
        noise_std=noise_std,
    )

    # ── CNN ──────────────────────────────────────────────────────────────────
    print(f"  Training CNN...")
    cnn = build_cnn()
    lr  = make_lr_schedule(len(y_tr))
    cnn.compile(optimizer=keras.optimizers.Adam(lr),
                loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    train_ds = make_augmented_ds(X_tr, y_tr)
    cnn.fit(train_ds, epochs=EPOCHS,
            validation_data=(X_val, y_val),
            callbacks=make_callbacks(), verbose=0)
    cnn_acc = float(accuracy_score(y_te, np.argmax(cnn.predict(X_te, verbose=0), 1)))

    # ── MLP ──────────────────────────────────────────────────────────────────
    print(f"  Training MLP...")
    mlp = build_mlp()
    lr  = make_lr_schedule(len(y_tr))
    mlp.compile(optimizer=keras.optimizers.Adam(lr),
                loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    mlp.fit(X_tr, y_tr, epochs=EPOCHS, batch_size=BATCH,
            validation_data=(X_val, y_val),
            callbacks=make_callbacks(), verbose=0)
    mlp_acc = float(accuracy_score(y_te, np.argmax(mlp.predict(X_te, verbose=0), 1)))

    tf.keras.backend.clear_session()

    return {"cnn_acc": round(cnn_acc, 4), "mlp_acc": round(mlp_acc, 4),
            "gap": round(cnn_acc - mlp_acc, 4)}


def save_ablation_figure(results: list[dict]) -> None:
    noise  = [r["noise_std"]  for r in results]
    cnn_a  = [r["cnn_acc"]    for r in results]
    mlp_a  = [r["mlp_acc"]    for r in results]
    gap    = [r["gap"]         for r in results]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Panel 1: accuracy lines
    axes[0].plot(noise, cnn_a, "o-", color="#2196F3", lw=2, label="CNN")
    axes[0].plot(noise, mlp_a, "s-", color="#FF5722", lw=2, label="MLP")
    axes[0].set_xlabel("Gaussian Noise σ")
    axes[0].set_ylabel("Test Accuracy")
    axes[0].set_title("Accuracy vs Noise Level", fontweight="bold")
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    axes[0].set_ylim(0, 1.05)

    # Panel 2: gap
    axes[1].bar(noise, gap, width=0.06, color="#4CAF50", alpha=0.8)
    axes[1].set_xlabel("Gaussian Noise σ")
    axes[1].set_ylabel("CNN − MLP Accuracy (pp)")
    axes[1].set_title("CNN Advantage vs Noise Level", fontweight="bold")
    axes[1].grid(axis="y", alpha=0.3)
    for x, g in zip(noise, gap):
        axes[1].text(x, g + 0.003, f"{g * 100:.1f}",
                     ha="center", va="bottom", fontsize=9, fontweight="bold")

    plt.suptitle("Noise Ablation Study: CNN vs MLP", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "ablation_accuracy_gap.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved figures/ablation_accuracy_gap.png")


def main() -> None:
    # Load cached results if available
    if RESULTS_PATH.exists():
        with RESULTS_PATH.open() as f:
            all_results: list[dict] = json.load(f)
        done_noise = {r["noise_std"] for r in all_results}
        print(f"Loaded {len(all_results)} cached results from {RESULTS_PATH.name}")
    else:
        all_results = []
        done_noise: set[float] = set()

    for noise in NOISE_LEVELS:
        if noise in done_noise:
            print(f"  Skipping noise_std={noise:.2f} (cached)")
            continue
        print(f"\n[{NOISE_LEVELS.index(noise)+1}/{len(NOISE_LEVELS)}] "
              f"noise_std={noise:.2f}")
        result = train_and_eval(noise_std=noise)
        result["noise_std"] = noise
        all_results.append(result)
        all_results.sort(key=lambda r: r["noise_std"])
        with RESULTS_PATH.open("w") as f:
            json.dump(all_results, f, indent=2)
        print(f"  CNN={result['cnn_acc']:.4f}  "
              f"MLP={result['mlp_acc']:.4f}  "
              f"Gap={result['gap']*100:.2f} pp")

    print("\n=== Ablation complete ===")
    for r in all_results:
        print(f"  σ={r['noise_std']:.2f}  "
              f"CNN={r['cnn_acc']:.4f}  "
              f"MLP={r['mlp_acc']:.4f}  "
              f"Gap={r['gap']*100:.2f} pp")

    save_ablation_figure(all_results)


if __name__ == "__main__":
    main()
