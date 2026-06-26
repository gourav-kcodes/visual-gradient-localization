"""
Downloads the Fashion-MNIST dataset (IDX format) from the official
zalandoresearch/fashion-mnist GitHub repo into data/.

Usage:
    python scripts/download_data.py
"""
import os
import urllib.request

BASE_URL = "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/"
FILES = [
    "train-images-idx3-ubyte.gz",
    "train-labels-idx1-ubyte.gz",
    "t10k-images-idx3-ubyte.gz",
    "t10k-labels-idx1-ubyte.gz",
]
DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")


def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    for fname in FILES:
        dest = os.path.join(DATA_DIR, fname)
        if os.path.exists(dest):
            print(f"Already have {fname}, skipping.")
            continue
        print(f"Downloading {fname}...")
        urllib.request.urlretrieve(BASE_URL + fname, dest)
    print("Done. Run scripts/train_fashion_mnist.py next.")


if __name__ == "__main__":
    main()
