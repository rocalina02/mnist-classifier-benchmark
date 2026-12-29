"""MNIST experiments: custom AdaBoost, scikit-learn baselines, MLP and CNN.

Portfolio edition of Carolina Fernández's 2023 Intelligent Systems project.
See docs/report.md for the original experiments and publication fixes.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time

import numpy as np


class DecisionStump:
    """Single-pixel threshold classifier with a selectable polarity."""

    def __init__(self, feature, threshold, polarity=1):
        self.feature = feature
        self.threshold = threshold
        self.polarity = polarity

    def predict(self, X):
        values = X[:, self.feature]
        negative = values < self.threshold if self.polarity == 1 else values > self.threshold
        return np.where(negative, -1, 1)


class AdaBoost:
    """Binary boosting with random or sampled-threshold decision stumps.

    Inputs must be normalized to [0, 1]; labels must be -1 or +1.
    ``candidates`` is the number of random stumps (or sampled features in
    threshold-search mode) considered at each boosting round.
    """

    def __init__(self, n_estimators=90, candidates=10, seed=42, search=False):
        if n_estimators < 1 or candidates < 1:
            raise ValueError("n_estimators and candidates must be positive.")
        self.n_estimators = n_estimators
        self.candidates = candidates
        self.seed = seed
        self.search = search
        self.stumps = []
        self.alphas = []

    def _candidates(self, X, rng):
        if not self.search:
            for _ in range(self.candidates):
                yield DecisionStump(rng.integers(X.shape[1]), rng.random(), rng.choice([-1, 1]))
        else:
            features = rng.choice(X.shape[1], min(self.candidates, X.shape[1]), replace=False)
            for feature in features:
                rows = rng.choice(len(X), min(100, len(X)), replace=False)
                for threshold in np.unique(X[rows, feature]):
                    for polarity in [-1, 1]:
                        yield DecisionStump(feature, threshold, polarity)

    def fit(self, X, y):
        X, y = np.asarray(X), np.asarray(y)
        if X.ndim != 2 or not X.shape[0] or not X.shape[1] or y.shape != (len(X),):
            raise ValueError("Expected a non-empty feature matrix and one label per row.")
        if not np.all(np.isfinite(X)) or np.any((X < 0) | (X > 1)):
            raise ValueError("Features must be finite and normalized to [0, 1].")
        if not np.all(np.isin(y, [-1, 1])):
            raise ValueError("Binary labels must be -1 or +1.")
        self.stumps, self.alphas = [], []
        self.n_features_in_ = X.shape[1]
        self.fallback_ = 1 if np.sum(y == 1) >= np.sum(y == -1) else -1
        rng = np.random.default_rng(self.seed)
        weights = np.full(len(X), 1.0 / len(X))
        for _ in range(self.n_estimators):
            best, best_error = None, float("inf")
            for stump in self._candidates(X, rng):
                error = np.sum(weights[stump.predict(X) != y])
                if error < best_error:
                    best, best_error = stump, error
            if best_error >= 0.5:
                # Another random batch can still find a useful weak learner.
                continue
            error = np.clip(best_error, 1e-12, 1 - 1e-12)
            alpha = 0.5 * np.log((1 - error) / error)
            self.stumps.append(best)
            self.alphas.append(float(alpha))
            if best_error <= 1e-12:
                break
            weights *= np.exp(-alpha * y * best.predict(X))
            weights /= weights.sum()
        return self

    def decision_function(self, X):
        if not hasattr(self, "n_features_in_"):
            raise ValueError("Fit the classifier before predicting.")
        X = np.asarray(X)
        if X.ndim != 2 or X.shape[1] != self.n_features_in_:
            raise ValueError("Prediction features must match the training matrix.")
        scores = np.zeros(len(X))
        for alpha, stump in zip(self.alphas, self.stumps):
            scores += alpha * stump.predict(X)
        if not self.stumps:
            scores.fill(self.fallback_)
        return scores

    def predict(self, X):
        # Ties belong to +1, so a binary prediction can never be zero.
        return np.where(self.decision_function(X) >= 0, 1, -1)


class MulticlassAdaBoost:
    """One-vs-rest AdaBoost; choose the class with the largest signed margin."""

    def __init__(self, n_estimators=10, candidates=350, seed=42):
        self.n_estimators = n_estimators
        self.candidates = candidates
        self.seed = seed

    def fit(self, X, y):
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        self.classifiers_ = [
            AdaBoost(self.n_estimators, self.candidates, self.seed + i).fit(
                X, np.where(y == label, 1, -1)
            )
            for i, label in enumerate(self.classes_)
        ]
        return self

    def predict(self, X):
        if not hasattr(self, "classifiers_"):
            raise ValueError("Fit the classifier before predicting.")
        margins = np.array([model.decision_function(X) for model in self.classifiers_])
        return self.classes_[np.argmax(margins, axis=0)]


def get_keras():
    """Import TensorFlow only for dataset loading and neural-network training."""
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    os.environ.setdefault("KERAS_HOME", str(Path(".cache/keras").resolve()))
    os.environ.setdefault("MPLCONFIGDIR", str(Path(".cache/matplotlib").resolve()))
    from tensorflow import keras
    return keras


def load_mnist(quick=False, seed=42):
    """Normalize MNIST and optionally select a small stratified smoke-test split."""
    (X_train, y_train), (X_test, y_test) = get_keras().datasets.mnist.load_data()
    if quick:
        from sklearn.model_selection import train_test_split
        X_train, _, y_train, _ = train_test_split(
            X_train, y_train, train_size=2000, stratify=y_train, random_state=seed
        )
        X_test, _, y_test, _ = train_test_split(
            X_test, y_test, train_size=500, stratify=y_test, random_state=seed
        )
    return X_train.astype("float32") / 255, y_train, X_test.astype("float32") / 255, y_test


def build_network(kind, hidden_layers=1, units=512):
    """Build the MLP or two-convolution CNN used in the original experiments."""
    keras = get_keras()
    if kind == "mlp":
        model = keras.Sequential([
            keras.Input(shape=(784,)),
            *[keras.layers.Dense(units, activation="sigmoid") for _ in range(hidden_layers)],
            keras.layers.Dense(10, activation="softmax"),
        ])
    elif kind == "cnn":
        model = keras.Sequential([
            keras.Input(shape=(28, 28, 1)),
            keras.layers.Conv2D(32, (3, 3), activation="relu"),
            keras.layers.MaxPooling2D((2, 2)),
            keras.layers.Conv2D(64, (3, 3), activation="relu"),
            keras.layers.MaxPooling2D((2, 2)),
            keras.layers.Flatten(),
            keras.layers.Dropout(0.5),
            keras.layers.Dense(10, activation="softmax"),
        ])
    else:
        raise ValueError("Network must be mlp or cnn.")
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=0.001),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


MODELS = ("binary", "binary-search", "multiclass", "sklearn", "trees", "mlp", "cnn")


def run_experiment(kind, dataset, args):
    """Train one model and return task-aware metrics and effective parameters."""
    X_train, y_train, X_test, y_test = dataset
    X_train = X_train.reshape(len(X_train), -1)
    X_test = X_test.reshape(len(X_test), -1)
    binary = kind in ("binary", "binary-search")
    if binary:
        y_train, y_test = np.where(y_train == args.digit, 1, -1), np.where(y_test == args.digit, 1, -1)
    defaults = {"binary": 90, "binary-search": 90, "multiclass": 10, "sklearn": 130, "trees": 10}
    rounds = args.estimators or (3 if args.quick else defaults.get(kind, 10))
    candidates = args.candidates or (10 if args.quick or kind == "binary" else 100 if kind == "binary-search" else 350)
    params = {"seed": args.seed}
    if kind in ("mlp", "cnn"):
        keras = get_keras()
        keras.backend.clear_session()
        keras.utils.set_random_seed(args.seed)
        model = build_network(kind, args.hidden_layers, args.units)
        if kind == "cnn":
            X_train, X_test = X_train.reshape(-1, 28, 28, 1), X_test.reshape(-1, 28, 28, 1)
        params.update(epochs=args.epochs or (1 if args.quick else 10),
                      batch_size=args.batch_size or (16 if kind == "mlp" else 32),
                      validation_split=0.01)
        if kind == "mlp":
            params.update(hidden_layers=args.hidden_layers, units=args.units)
        start = time.perf_counter()
        model.fit(X_train, y_train, epochs=params["epochs"], batch_size=params["batch_size"],
                  validation_split=params["validation_split"], verbose=2)
        duration = time.perf_counter() - start
        loss, accuracy = model.evaluate(X_test, y_test, verbose=0)
    else:
        params.update(n_estimators=rounds)
        if binary:
            if kind == "binary-search":
                X_train, X_test = (X_train > 0.5).astype("float32"), (X_test > 0.5).astype("float32")
            model = AdaBoost(rounds, candidates, args.seed, search=kind == "binary-search")
            params.update(candidates=candidates, digit=args.digit)
        elif kind == "multiclass":
            model = MulticlassAdaBoost(n_estimators=rounds, candidates=candidates, seed=args.seed)
            params.update(candidates=candidates)
        else:
            from sklearn.ensemble import AdaBoostClassifier
            from sklearn.tree import DecisionTreeClassifier
            estimator = None if kind == "sklearn" else DecisionTreeClassifier(
                max_leaf_nodes=8, min_samples_leaf=5, criterion="entropy", random_state=args.seed
            )
            model = AdaBoostClassifier(estimator=estimator, n_estimators=rounds,
                                       learning_rate=0.42, random_state=args.seed)
            params.update(learning_rate=0.42, algorithm="SAMME")
            if kind == "trees":
                params.update(max_leaf_nodes=8, min_samples_leaf=5, criterion="entropy")
        start = time.perf_counter()
        model.fit(X_train, y_train)
        duration = time.perf_counter() - start
        accuracy = float(np.mean(model.predict(X_test) == y_test))
        loss = None
    result = dict(model=kind, task=f"digit-{args.digit}-vs-rest" if binary else "10-class",
                  accuracy=float(accuracy), training_seconds=duration, loss=loss,
                  train_samples=len(X_train), test_samples=len(X_test), parameters=params)
    if binary:
        from sklearn.metrics import balanced_accuracy_score
        result["balanced_accuracy"] = float(balanced_accuracy_score(y_test, model.predict(X_test)))
        result["majority_baseline_accuracy"] = float(max(np.mean(y_test == 1), np.mean(y_test == -1)))
    print(f"{kind}: test accuracy {accuracy:.2%}; training {duration:.3f} s")
    if loss is not None:
        print(f"Cross-entropy loss: {loss:.4f}")
    return result


def save_results(results, output, quick):
    """Write JSON and a chart that separates binary and multiclass tasks."""
    import importlib.metadata
    import platform
    output.mkdir(parents=True, exist_ok=True)
    payload = dict(mode="smoke-test" if quick else "full", python=platform.python_version(),
                   platform=platform.platform(),
                   versions={name: importlib.metadata.version(name) for name in
                             ["numpy", "scikit-learn", "tensorflow", "matplotlib"]}, results=results)
    (output / "metrics.json").write_text(json.dumps(payload, indent=2) + "\n")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
    for ax, binary in zip(axes, [False, True]):
        group = [r for r in results if (r["task"] != "10-class") == binary]
        ax.bar([r["model"] for r in group], [100 * r["accuracy"] for r in group], color="#7851a9")
        ax.set(title="Binary: digit vs rest" if binary else "Multiclass: digits 0–9",
               ylabel="Test accuracy (%)", ylim=(0, 100))
        ax.tick_params(axis="x", labelrotation=25)
    fig.suptitle("MNIST smoke test — reduced data" if quick else "MNIST classifier benchmark")
    fig.savefig(output / "accuracy.png", dpi=160)
    plt.close(fig)
    print(f"Saved metrics and chart to {output}")


def positive_int(value):
    result = int(value)
    if result < 1:
        raise argparse.ArgumentTypeError("Value must be positive.")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=(*MODELS, "all"), default="cnn")
    parser.add_argument("--quick", action="store_true", help="Use 2,000 training / 500 test samples and short training.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--digit", type=int, choices=range(10), default=9)
    parser.add_argument("--estimators", type=positive_int)
    parser.add_argument("--candidates", type=positive_int)
    parser.add_argument("--epochs", type=positive_int)
    parser.add_argument("--batch-size", type=positive_int)
    parser.add_argument("--hidden-layers", type=positive_int, default=1)
    parser.add_argument("--units", type=positive_int, default=512)
    parser.add_argument("--output", type=Path, default=Path("results/latest"))
    args = parser.parse_args(argv)
    if args.seed < 0 or args.seed > 2**32 - 11:
        parser.error("Seed must be between 0 and 4294967285.")
    dataset = load_mnist(args.quick, args.seed)
    selected = MODELS if args.model == "all" else (args.model,)
    results = [run_experiment(kind, dataset, args) for kind in selected]
    save_results(results, args.output, args.quick)


if __name__ == "__main__":
    main()
