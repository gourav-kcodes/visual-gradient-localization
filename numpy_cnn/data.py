"""Loads the Fashion-MNIST IDX files into numpy arrays."""
import gzip
import os
import numpy as np

CLASS_NAMES = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
]


def _load_images(path):
    with gzip.open(path, "rb") as f:
        data = f.read()
    # IDX file format: 16-byte header (magic, count, rows, cols), then raw pixels.
    n_images = int.from_bytes(data[4:8], "big")
    n_rows = int.from_bytes(data[8:12], "big")
    n_cols = int.from_bytes(data[12:16], "big")
    images = np.frombuffer(data, dtype=np.uint8, offset=16)
    images = images.reshape(n_images, n_rows, n_cols)
    return images


def _load_labels(path):
    with gzip.open(path, "rb") as f:
        data = f.read()
    return np.frombuffer(data, dtype=np.uint8, offset=8)


def load_fashion_mnist(data_dir, normalize=True):
    """
    Returns (X_train, y_train, X_test, y_test).
    X arrays have shape (N, 1, 28, 28), dtype float64, scaled to [0, 1] if normalize=True.
    """
    X_train = _load_images(os.path.join(data_dir, "train-images-idx3-ubyte.gz"))
    y_train = _load_labels(os.path.join(data_dir, "train-labels-idx1-ubyte.gz"))
    X_test = _load_images(os.path.join(data_dir, "t10k-images-idx3-ubyte.gz"))
    y_test = _load_labels(os.path.join(data_dir, "t10k-labels-idx1-ubyte.gz"))

    X_train = X_train[:, np.newaxis, :, :].astype(np.float64)
    X_test = X_test[:, np.newaxis, :, :].astype(np.float64)

    if normalize:
        X_train /= 255.0
        X_test /= 255.0

    return X_train, y_train.astype(np.int64), X_test, y_test.astype(np.int64)
