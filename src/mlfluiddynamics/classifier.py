"""Neural-network pre-selection of candidate flow profiles.

A small multilayer perceptron is trained on synthetic profiles generated
from the analytical cases (random parameters, random point positions, random
noise). At prediction time it proposes a short list of candidate cases which
can then be refined with the physical fit from :mod:`mlfluiddynamics.fitting`::

    clf = ProfileClassifier().fit()
    candidates = clf.shortlist(x, u, k=3)
    ranking = rank_cases(x, u, cases=candidates)

Requires scikit-learn (``pip install mlfluiddynamics[ml]``).
"""

from __future__ import annotations

import numpy as np

from .cases import FlowCase, list_cases
from .fitting import prepare
from .synthetic import simulate

__all__ = ["ProfileClassifier", "GRID_SIZE"]

GRID_SIZE = 32  # profiles are resampled to this many points before classification


def _features(x, u) -> np.ndarray:
    xi, uhat, _ = prepare(x, u)
    return np.interp(np.linspace(0.0, 1.0, GRID_SIZE), xi, uhat)


class ProfileClassifier:
    """MLP classifier mapping a measured profile to a flow case."""

    def __init__(self, cases=None, hidden=(64, 32), seed: int = 0):
        self.cases: list[FlowCase] = list(cases) if cases is not None else list_cases()
        self.hidden = tuple(hidden)
        self.seed = seed
        self.model = None
        self.holdout_accuracy_: float | None = None

    def _training_set(self, n_per_case: int, rng: np.random.Generator):
        feats, labels = [], []
        for idx, case in enumerate(self.cases):
            for _ in range(n_per_case):
                n = int(rng.integers(12, 80))
                noise = float(rng.uniform(0.0, 0.03))
                x, u, _ = simulate(case, n=n, noise=noise, rng=rng, random_x=True)
                feats.append(_features(x, u))
                labels.append(idx)
        return np.array(feats), np.array(labels)

    def fit(self, n_per_case: int = 500) -> "ProfileClassifier":
        """Train on synthetic data; stores accuracy on a 20 % hold-out set."""
        try:
            from sklearn.model_selection import train_test_split
            from sklearn.neural_network import MLPClassifier
            from sklearn.pipeline import make_pipeline
            from sklearn.preprocessing import StandardScaler
        except ImportError as exc:
            raise ImportError("ProfileClassifier needs scikit-learn: pip install scikit-learn") from exc

        rng = np.random.default_rng(self.seed)
        X, y = self._training_set(n_per_case, rng)
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=0.2, random_state=self.seed, stratify=y
        )
        model = make_pipeline(
            StandardScaler(),
            MLPClassifier(
                hidden_layer_sizes=self.hidden,
                max_iter=400,
                early_stopping=True,
                random_state=self.seed,
            ),
        )
        model.fit(X_tr, y_tr)
        self.holdout_accuracy_ = float(model.score(X_te, y_te))
        self.model = model
        return self

    def predict_proba(self, x, u) -> dict[str, float]:
        """Class probabilities per case name."""
        if self.model is None:
            raise RuntimeError("call fit() before predicting")
        proba = self.model.predict_proba(_features(x, u)[None, :])[0]
        return {self.cases[int(c)].name: float(p) for c, p in zip(self.model.classes_, proba)}

    def predict(self, x, u) -> str:
        """Name of the most probable case."""
        proba = self.predict_proba(x, u)
        return max(proba, key=proba.get)

    def shortlist(self, x, u, k: int = 3) -> list[FlowCase]:
        """The ``k`` most probable cases, most probable first."""
        proba = self.predict_proba(x, u)
        by_name = {c.name: c for c in self.cases}
        names = sorted(proba, key=proba.get, reverse=True)[:k]
        return [by_name[n] for n in names]
