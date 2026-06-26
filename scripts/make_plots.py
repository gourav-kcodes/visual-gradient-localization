"""Generates training-curve and confusion-matrix plots from saved results."""
import os
import sys
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from numpy_cnn.data import CLASS_NAMES

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")


def plot_training_curves():
    with open(os.path.join(RESULTS_DIR, "history.json")) as f:
        data = json.load(f)
    h = data["history"]
    epochs = range(1, len(h["train_loss"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

    axes[0].plot(epochs, h["train_loss"], marker="o", label="train loss", color="#2563eb")
    axes[0].plot(epochs, h["val_loss"], marker="o", label="val loss", color="#dc2626")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-entropy loss")
    axes[0].set_title("Loss curves (numpy CNN, Fashion-MNIST)")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, [a * 100 for a in h["val_acc"]], marker="o", color="#16a34a")
    axes[1].axhline(data["test_acc"] * 100, color="#6b7280", linestyle="--",
                     label=f"final test acc = {data['test_acc']*100:.2f}%")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Validation accuracy (%)")
    axes[1].set_title("Validation accuracy per epoch")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    out_path = os.path.join(RESULTS_DIR, "training_curves.png")
    plt.savefig(out_path, dpi=140)
    plt.close()
    print(f"Saved {out_path}")


def plot_confusion_matrix():
    d = np.load(os.path.join(RESULTS_DIR, "test_predictions.npz"))
    y_true, y_pred = d["y_true"], d["y_pred"]
    n_classes = len(CLASS_NAMES)

    cm = np.zeros((n_classes, n_classes), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    cm_norm = cm / cm.sum(axis=1, keepdims=True)

    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(n_classes))
    ax.set_yticks(range(n_classes))
    ax.set_xticklabels(CLASS_NAMES, rotation=45, ha="right")
    ax.set_yticklabels(CLASS_NAMES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion matrix (test set, row-normalized)")

    for i in range(n_classes):
        for j in range(n_classes):
            val = cm[i, j]
            color = "white" if cm_norm[i, j] > 0.5 else "black"
            ax.text(j, i, str(val), ha="center", va="center", color=color, fontsize=8)

    fig.colorbar(im, ax=ax, label="fraction of true class")
    plt.tight_layout()
    out_path = os.path.join(RESULTS_DIR, "confusion_matrix.png")
    plt.savefig(out_path, dpi=140)
    plt.close()
    print(f"Saved {out_path}")

    # Also print a quick per-class accuracy summary to stdout for the README.
    print("\nPer-class accuracy:")
    for i, name in enumerate(CLASS_NAMES):
        acc = cm_norm[i, i]
        print(f"  {name:15s}: {acc*100:5.1f}%")


if __name__ == "__main__":
    plot_training_curves()
    plot_confusion_matrix()
