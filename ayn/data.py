"""Fashion-MNIST loading via OpenML (downloaded at runtime, cached in data/)."""
from pathlib import Path

import numpy as np

LABELS = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
]
ROOT = Path(__file__).resolve().parent.parent


def load_fashion_mnist():
    """Return (X_train, y_train, X_test, y_test) with pixels scaled to [0, 1].

    OpenML's Fashion-MNIST (id 40996) preserves the original ordering:
    the first 60,000 rows are the training set, the last 10,000 the test set.
    """
    from sklearn.datasets import fetch_openml

    bunch = fetch_openml(
        "Fashion-MNIST", version=1, as_frame=False,
        data_home=str(ROOT / "data" / "openml"))
    X = np.asarray(bunch.data, dtype=np.float32) / 255.0
    y = np.asarray(bunch.target).astype(int)
    return X[:60000], y[:60000], X[60000:], y[60000:]


def stratified_subset(X, y, n, seed=42):
    """Take a class-balanced random subset of n rows."""
    rng = np.random.default_rng(seed)
    per_class = n // len(LABELS)
    chosen = []
    for label in range(len(LABELS)):
        idx = np.flatnonzero(y == label)
        chosen.append(rng.choice(idx, size=per_class, replace=False))
    chosen = np.concatenate(chosen)
    rng.shuffle(chosen)
    return X[chosen], y[chosen]
