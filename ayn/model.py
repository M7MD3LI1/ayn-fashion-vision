"""Training: MLP with and without augmentation, then final test evaluation."""
import json
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
)
from sklearn.neural_network import MLPClassifier

from .augment import augment_batch
from .data import LABELS, ROOT, load_fashion_mnist, stratified_subset

TRAIN_SIZE = 25000
VAL_SIZE = 5000
RANDOM_STATE = 42


def build_model() -> MLPClassifier:
    return MLPClassifier(
        hidden_layer_sizes=(256,), activation="relu", solver="adam",
        alpha=0.0001, batch_size=256, learning_rate_init=0.001,
        max_iter=30, random_state=RANDOM_STATE)


def _fit(X, y):
    started = time.time()
    model = build_model().fit(X, y)
    return model, round(time.time() - started, 2)


def train(output_dir: Path | None = None) -> dict:
    root = output_dir or ROOT
    overall_start = time.time()
    X_pool, y_pool, X_test, y_test = load_fashion_mnist()

    # Disjoint slices of the 60k training pool: a random 5k validation set,
    # then a class-balanced 25k training subset from what remains.
    rng = np.random.default_rng(7)
    val_idx = rng.permutation(len(y_pool))[:VAL_SIZE]
    X_val, y_val = X_pool[val_idx], y_pool[val_idx]
    train_pool_idx = np.setdiff1d(np.arange(len(y_pool)), val_idx)
    X_train, y_train = stratified_subset(
        X_pool[train_pool_idx], y_pool[train_pool_idx], TRAIN_SIZE, seed=42)

    # Baseline: no augmentation.
    baseline, baseline_seconds = _fit(X_train, y_train)
    baseline_val = float(accuracy_score(y_val, baseline.predict(X_val)))

    # Augmented: originals plus one shifted/noised copy of each image.
    X_aug = np.vstack([X_train, augment_batch(X_train, seed=123)])
    y_aug = np.concatenate([y_train, y_train])
    model, augmented_seconds = _fit(X_aug, y_aug)
    augmented_val = float(accuracy_score(y_val, model.predict(X_val)))

    # Final evaluation of the augmented model on the full 10k test set.
    y_pred = model.predict(X_test)
    report = classification_report(
        y_test, y_pred, target_names=LABELS, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_test, y_pred)

    per_class = {
        label: {
            "precision": round(report[label]["precision"], 4),
            "recall": round(report[label]["recall"], 4),
            "f1": round(report[label]["f1-score"], 4),
            "support": int(report[label]["support"]),
        } for label in LABELS
    }
    # Most-confused off-diagonal pairs, straight from the matrix.
    pairs = []
    for i in range(len(LABELS)):
        for j in range(len(LABELS)):
            if i != j and cm[i, j] > 0:
                pairs.append((int(cm[i, j]), LABELS[i], LABELS[j]))
    pairs.sort(reverse=True)

    metrics = {
        "dataset": "Fashion-MNIST via OpenML (Fashion-MNIST, version 1)",
        "train_subset_size": TRAIN_SIZE,
        "augmented_train_size": int(len(y_aug)),
        "validation_size": VAL_SIZE,
        "test_size": int(len(y_test)),
        "model": "MLPClassifier hidden_layer_sizes=(256,), adam, max_iter=30",
        "augmentation": "random shift +/-2px + Gaussian noise sigma=0.05, one copy per image",
        "validation_accuracy_without_augmentation": round(baseline_val, 4),
        "validation_accuracy_with_augmentation": round(augmented_val, 4),
        "test_accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "per_class": per_class,
        "most_confused_pairs": [
            {"actual": a, "predicted": p, "count": c} for c, a, p in pairs[:5]
        ],
        "training_seconds_baseline": baseline_seconds,
        "training_seconds_augmented": augmented_seconds,
        "total_seconds": round(time.time() - overall_start, 2),
        "epochs_run_augmented": int(model.n_iter_),
    }

    root.mkdir(parents=True, exist_ok=True)
    (root / "metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    pd.DataFrame(cm, index=LABELS, columns=LABELS).to_csv(
        root / "confusion_matrix.csv")
    artifacts = root / "artifacts"
    artifacts.mkdir(exist_ok=True)
    with open(artifacts / "model.pkl", "wb") as fh:
        pickle.dump(model, fh)
    return metrics
