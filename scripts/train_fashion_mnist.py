"""
Trains the from-scratch numpy CNN on Fashion-MNIST end to end.

Supports checkpoint/resume: if a checkpoint exists, training continues
from the last completed epoch. This makes it easy to run in short bursts
(e.g. on a free Colab/Kaggle session, or anywhere with a wall-clock limit)
without losing progress -- the same pattern you'd use for any long job on
a constrained compute budget.

Usage:
    python scripts/train_fashion_mnist.py --epochs 10
    python scripts/train_fashion_mnist.py --epochs 10   # run again, resumes automatically
"""
import os
import sys
import time
import json
import pickle
import argparse
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from numpy_cnn import Conv2D, MaxPool2D, Flatten, Dense, ReLU, Dropout, Sequential
from numpy_cnn.optimizers import Adam
from numpy_cnn.utils import iterate_minibatches
from numpy_cnn.data import load_fashion_mnist, CLASS_NAMES

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
CHECKPOINT_PATH = os.path.join(RESULTS_DIR, "checkpoint.pkl")
SEED = 42


def build_model():
    return Sequential([
        Conv2D(1, 8, kernel_size=3, stride=1, padding=1),   # 28x28 -> 28x28
        ReLU(),
        MaxPool2D(2, 2),                                     # -> 14x14
        Conv2D(8, 16, kernel_size=3, stride=1, padding=1),    # -> 14x14
        ReLU(),
        MaxPool2D(2, 2),                                     # -> 7x7
        Flatten(),
        Dense(16 * 7 * 7, 128),
        ReLU(),
        Dropout(0.3),
        Dense(128, 10),
    ])


def accuracy(logits, y):
    return np.mean(np.argmax(logits, axis=1) == y)


def evaluate(model, X, y, batch_size=256):
    logits = model.predict(X, batch_size=batch_size)
    from numpy_cnn.losses import softmax_cross_entropy
    loss, _ = softmax_cross_entropy(logits, y)
    return loss, accuracy(logits, y)


def load_cached_data():
    """Loads Fashion-MNIST once, caching as .npz so repeated runs skip gzip parsing."""
    cache_path = os.path.join(DATA_DIR, "fashion_mnist_cache.npz")
    if os.path.exists(cache_path):
        d = np.load(cache_path)
        return d["X_train"], d["y_train"], d["X_test"], d["y_test"]
    X_train, y_train, X_test, y_test = load_fashion_mnist(DATA_DIR)
    np.savez_compressed(cache_path, X_train=X_train, y_train=y_train, X_test=X_test, y_test=y_test)
    return X_train, y_train, X_test, y_test


def main(epochs=10, batch_size=128, lr=1e-3, val_size=5000, max_seconds=None):
    np.random.seed(SEED)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    print("Loading Fashion-MNIST...", flush=True)
    X_train_full, y_train_full, X_test, y_test = load_cached_data()

    rng = np.random.default_rng(SEED)
    idx = rng.permutation(len(X_train_full))
    val_idx, train_idx = idx[:val_size], idx[val_size:]
    X_train, y_train = X_train_full[train_idx], y_train_full[train_idx]
    X_val, y_val = X_train_full[val_idx], y_train_full[val_idx]

    print(f"Train: {X_train.shape[0]}, Val: {X_val.shape[0]}, Test: {X_test.shape[0]}", flush=True)

    if os.path.exists(CHECKPOINT_PATH):
        print(f"Resuming from checkpoint: {CHECKPOINT_PATH}", flush=True)
        with open(CHECKPOINT_PATH, "rb") as f:
            ckpt = pickle.load(f)
        model, opt, history = ckpt["model"], ckpt["opt"], ckpt["history"]
        start_epoch = ckpt["epoch"]
        best_val_acc = ckpt["best_val_acc"]
        best_params = ckpt["best_params"]
    else:
        model = build_model()
        opt = Adam(model.params_and_grads(), lr=lr)
        history = {"train_loss": [], "val_loss": [], "val_acc": []}
        start_epoch = 0
        best_val_acc = 0.0
        best_params = None

    t_start = time.time()
    epoch = start_epoch
    for epoch in range(start_epoch + 1, epochs + 1):
        t0 = time.time()
        epoch_losses = []
        for xb, yb in iterate_minibatches(X_train, y_train, batch_size, shuffle=True, seed=SEED + epoch):
            loss, _ = model.loss_and_backward(xb, yb)
            opt.step()
            epoch_losses.append(loss)

        train_loss = float(np.mean(epoch_losses))
        val_loss, val_acc = evaluate(model, X_val, y_val)
        elapsed = time.time() - t0

        history["train_loss"].append(train_loss)
        history["val_loss"].append(float(val_loss))
        history["val_acc"].append(float(val_acc))

        print(f"Epoch {epoch:2d}/{epochs} | train_loss={train_loss:.4f} | "
              f"val_loss={val_loss:.4f} | val_acc={val_acc:.4f} | {elapsed:.1f}s", flush=True)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_params = {
                f"layer{i}_{k}": v.copy()
                for i, layer in enumerate(model.layers)
                for k, v in getattr(layer, "params", {}).items()
            }

        # Always checkpoint after each epoch so we never lose more than one epoch of work.
        with open(CHECKPOINT_PATH, "wb") as f:
            pickle.dump({
                "model": model, "opt": opt, "history": history, "epoch": epoch,
                "best_val_acc": best_val_acc, "best_params": best_params,
            }, f)

        if max_seconds is not None and (time.time() - t_start) > max_seconds:
            print(f"Stopping early: hit max_seconds={max_seconds} budget. "
                  f"Re-run this script to resume from epoch {epoch}.", flush=True)
            return None, history, None

    # Restore best checkpoint (by validation accuracy) before final test evaluation.
    if best_params is not None:
        for i, layer in enumerate(model.layers):
            for k in getattr(layer, "params", {}):
                layer.params[k] = best_params[f"layer{i}_{k}"]

    test_loss, test_acc = evaluate(model, X_test, y_test)
    print(f"\nFinal test set: loss={test_loss:.4f}, accuracy={test_acc:.4f}", flush=True)

    test_logits = model.predict(X_test)
    test_preds = np.argmax(test_logits, axis=1)

    np.savez(os.path.join(RESULTS_DIR, "trained_params.npz"), **best_params)
    with open(os.path.join(RESULTS_DIR, "history.json"), "w") as f:
        json.dump({"history": history, "test_loss": float(test_loss), "test_acc": float(test_acc)}, f, indent=2)
    np.savez(
        os.path.join(RESULTS_DIR, "test_predictions.npz"),
        y_true=y_test, y_pred=test_preds, logits=test_logits,
    )

    print(f"Saved trained params, history, and test predictions to {RESULTS_DIR}/", flush=True)
    return model, history, test_acc


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--max_seconds", type=float, default=None,
                         help="Stop and checkpoint after this many seconds (for resumable runs on time-limited compute).")
    args = parser.parse_args()
    main(epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, max_seconds=args.max_seconds)

