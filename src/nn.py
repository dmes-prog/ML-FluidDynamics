"""FlowNet: a small neural network (pure NumPy) that recognises the flow case.

The network is a multilayer perceptron (ReLU) that takes a measured profile -
resampled to a fixed grid on the normalised coordinate and scaled to unit peak -
and has two output heads:

* a **classification head** (softmax): one probability per flow case,
* a **parameter head**: for every case a guess of its profile parameters in the
  normalised fit space of :mod:`mlfluiddynamics.fitting`. The guess of the recognised
  case serves as starting value for the least-squares fit.

It is trained on synthetic profiles from the analytical case library (random
parameters, random probe positions and number of points, random noise). Only
NumPy is needed, for training and for inference. A trained model ships with
the package::

    net = FlowNet.pretrained()
    net.predict_proba(x, u)            # {'hagen_poiseuille': 0.97, ...}
    net.shortlist(x, u, k=3)           # most probable cases, best first
    net.predict_start(x, u, "power_law")   # start values for the fit
    net.rank(x, u)                     # shortlist + guessed starts + physical fit

A network recognises the *shape* of a profile; the physical parameters and the
final decision still come from the least-squares fit in
:mod:`mlfluiddynamics.fitting`.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np

from .cases import FlowCase, get_case, list_cases
from .decision import decide
from .fitting import FitResult, prepare, rank_cases
from .synthetic import simulate

__all__ = ["FlowNet", "PRETRAINED_PATH"]

PRETRAINED_PATH = Path(__file__).with_name("data") / "flownet.npz"

# Training ranges are much wider than ``FlowCase.sample_ranges``: a network trained on narrow
# ranges recognises only the shapes it has seen (e.g. no sign changes of the pressure gradient
# relative to the moving wall, no strong exponents). Amplitudes are irrelevant after peak
# normalisation except for the ratio of the two amplitudes of Couette-Poiseuille flow.
_WIDE_RANGES = {
    "couette_poiseuille": ((0.3, 4.0), (0.3, 4.0)),
    "stokes_first": ((0.5, 3.0), (0.04, 1.2)),
    "stokes_second": ((0.5, 3.0), (0.05, 1.0), (-np.pi, np.pi)),
    "power_law": ((0.5, 3.0), (0.05, 0.9)),
    "blasius": ((0.5, 3.0), (0.2, 1.5)),
    "womersley": ((0.5, 3.0), (2.5, 9.5), (-1.6, 1.6)),
}
_RANDOM_SIGN = {"couette_poiseuille"}


def _sample_params(case: FlowCase, rng: np.random.Generator) -> tuple[float, ...]:
    ranges = _WIDE_RANGES.get(case.name, case.sample_ranges)
    params = [float(rng.uniform(lo, hi)) for lo, hi in ranges]
    if case.name in _RANDOM_SIGN:
        params = [p * float(rng.choice((-1.0, 1.0))) for p in params]
    return tuple(params)


def _features(x, u, grid: int) -> np.ndarray:
    """Profile resampled to ``grid`` points on the normalised coordinate, scaled to unit peak."""
    xi, uhat, _ = prepare(x, u)
    return np.interp(np.linspace(0.0, 1.0, grid), xi, uhat)


def _fit_space(case: FlowCase, params, scale: float) -> list[float]:
    """Parameters in the normalised fit space (amplitudes divided by the peak velocity)."""
    return [p / scale if name in case.amplitude_params else p for name, p in zip(case.param_names, params)]


# --- the network itself (parameters are a flat list [W0, b0, W1, b1, ...]) ---------------------

def _init(sizes, rng):
    params = []
    for fan_in, fan_out in zip(sizes[:-1], sizes[1:]):
        params.append(rng.standard_normal((fan_in, fan_out)) * np.sqrt(2.0 / fan_in))  # He init
        params.append(np.zeros(fan_out))
    return params


def _forward(params, X):
    """Layer activations; the last entry holds the raw outputs."""
    acts = [X]
    a = X
    n_layers = len(params) // 2
    for i in range(n_layers):
        z = a @ params[2 * i] + params[2 * i + 1]
        a = z if i == n_layers - 1 else np.maximum(z, 0.0)
        acts.append(a)
    return acts


def _softmax(z):
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def _loss_and_grads(params, X, y, l2, T=None, M=None, n_cls=None, reg_weight=1.0):
    """Loss and its gradient by backpropagation.

    Classification: mean cross-entropy on the first ``n_cls`` outputs (all outputs if ``T`` is
    ``None``). Regression (optional): masked mean squared error of the remaining outputs against the
    targets ``T``, where ``M`` marks the entries that belong to the true case of each sample.
    """
    acts = _forward(params, X)
    out = acts[-1]
    n = X.shape[0]
    nc = out.shape[1] if T is None else n_cls
    p = _softmax(out[:, :nc])
    loss = -np.mean(np.log(p[np.arange(n), y] + 1e-12))

    delta = np.zeros_like(out)
    delta[:, :nc] = p
    delta[np.arange(n), y] -= 1.0
    delta[:, :nc] /= n
    if T is not None:
        diff = (out[:, nc:] - T) * M
        count = max(float(M.sum()), 1.0)
        loss += reg_weight * 0.5 * float(np.sum(diff**2)) / count
        delta[:, nc:] = reg_weight * diff / count
    loss += 0.5 * l2 * sum(float(np.sum(W**2)) for W in params[0::2])

    grads = [None] * len(params)
    for i in reversed(range(len(params) // 2)):
        grads[2 * i] = acts[i].T @ delta + l2 * params[2 * i]
        grads[2 * i + 1] = delta.sum(axis=0)
        if i > 0:
            delta = (delta @ params[2 * i].T) * (acts[i] > 0.0)
    return loss, grads


class FlowNet:
    """MLP that recognises the flow case of a measured profile and guesses its parameters."""

    def __init__(self, case_names=None, hidden=(64, 32), seed: int = 0, grid_size: int = 32):
        self.case_names: list[str] = list(case_names) if case_names else [c.name for c in list_cases()]
        self.hidden = tuple(int(h) for h in hidden)
        self.seed = seed
        self.grid_size = int(grid_size)
        self.params: list[np.ndarray] | None = None
        self.mean: np.ndarray | None = None  # input standardisation
        self.std: np.ndarray | None = None
        self.target_mean: np.ndarray | None = None  # parameter-head standardisation
        self.target_std: np.ndarray | None = None
        self.metrics_: dict = {}
        # slot of every case in the parameter head: name -> (start, stop)
        self.slots: dict[str, tuple[int, int]] = {}
        n = 0
        for name in self.case_names:
            k = get_case(name).n_params
            self.slots[name] = (n, n + k)
            n += k
        self.n_slots = n

    @property
    def n_cls(self) -> int:
        return len(self.case_names)

    @property
    def n_parameters(self) -> int:
        return 0 if self.params is None else int(sum(p.size for p in self.params))

    # -- data and training ---------------------------------------------------------------------

    def _dataset(self, n_per_case: int, rng: np.random.Generator, max_noise: float = 0.03):
        total = self.n_cls * n_per_case
        X = np.empty((total, self.grid_size))
        y = np.empty(total, dtype=int)
        T = np.zeros((total, self.n_slots))
        M = np.zeros((total, self.n_slots))
        row = 0
        for idx, name in enumerate(self.case_names):
            case = get_case(name)
            lo, hi = self.slots[name]
            for _ in range(n_per_case):
                params = _sample_params(case, rng)
                x, u, _ = simulate(
                    case,
                    params,
                    n=int(rng.integers(12, 80)),
                    noise=float(rng.uniform(0.0, max_noise)),
                    rng=rng,
                    random_x=True,
                )
                X[row] = _features(x, u, self.grid_size)
                y[row] = idx
                T[row, lo:hi] = _fit_space(case, params, prepare(x, u)[2].scale)
                M[row, lo:hi] = 1.0
                row += 1
        return X, y, T, M

    def fit(
        self,
        n_per_case: int = 3000,
        epochs: int = 80,
        batch_size: int = 128,
        lr: float = 2e-3,
        l2: float = 1e-5,
        reg_weight: float = 1.0,
        max_noise: float = 0.03,
        cosine: bool = False,
        val_fraction: float = 0.15,
        patience: int = 10,
        verbose: bool = False,
    ) -> "FlowNet":
        """Train on synthetic data (Adam, early stopping on a validation split)."""
        rng = np.random.default_rng(self.seed)
        X, y, T, M = self._dataset(n_per_case, rng, max_noise)
        order = rng.permutation(len(y))
        n_val = int(val_fraction * len(y))
        val, train = order[:n_val], order[n_val:]
        self.mean = X[train].mean(axis=0)
        self.std = X[train].std(axis=0) + 1e-8
        Xn = (X - self.mean) / self.std

        count = np.maximum(M[train].sum(axis=0), 1.0)
        self.target_mean = (T[train] * M[train]).sum(axis=0) / count
        self.target_std = np.sqrt((((T[train] - self.target_mean) ** 2) * M[train]).sum(axis=0) / count) + 1e-8
        Tn = (T - self.target_mean) / self.target_std * M

        nc = self.n_cls
        params = _init([self.grid_size, *self.hidden, nc + self.n_slots], rng)
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        step, best_loss, best_params, wait = 0, np.inf, [p.copy() for p in params], 0

        for epoch in range(1, epochs + 1):
            lr_now = lr * 0.5 * (1.0 + np.cos(np.pi * (epoch - 1) / epochs)) if cosine else lr
            shuffled = rng.permutation(train)
            for s in range(0, len(shuffled), batch_size):
                idx = shuffled[s : s + batch_size]
                _, grads = _loss_and_grads(params, Xn[idx], y[idx], l2, Tn[idx], M[idx], nc, reg_weight)
                step += 1
                for j, g in enumerate(grads):
                    m[j] = 0.9 * m[j] + 0.1 * g
                    v[j] = 0.999 * v[j] + 0.001 * g * g
                    params[j] -= lr_now * (m[j] / (1 - 0.9**step)) / (np.sqrt(v[j] / (1 - 0.999**step)) + 1e-8)

            val_loss, _ = _loss_and_grads(params, Xn[val], y[val], 0.0, Tn[val], M[val], nc, reg_weight)
            if verbose:
                acc = np.mean(_forward(params, Xn[val])[-1][:, :nc].argmax(1) == y[val])
                print(f"epoch {epoch:3d}  val loss {val_loss:.4f}  val acc {acc:.3f}")
            if val_loss < best_loss - 1e-4:
                best_loss, best_params, wait = float(val_loss), [p.copy() for p in params], 0
            else:
                wait += 1
                if wait >= patience:
                    break

        self.params = best_params
        out = _forward(self.params, Xn[val])[-1]
        pred = out[:, :nc].argmax(axis=1)
        confusion = np.zeros((nc, nc), dtype=int)
        np.add.at(confusion, (y[val], pred), 1)
        # mean absolute error of the parameter head per case, in units of the parameter's std
        param_error = {}
        for idx, name in enumerate(self.case_names):
            lo, hi = self.slots[name]
            rows = y[val] == idx
            param_error[name] = np.abs(out[rows, nc + lo : nc + hi] - Tn[val][rows, lo:hi]).mean(axis=0).tolist()
        self.metrics_ = {
            "val_accuracy": float(np.mean(pred == y[val])),
            "val_loss": float(best_loss),
            "epochs": epoch,
            "confusion": confusion.tolist(),  # rows: true case, columns: predicted case
            "param_error_std_units": param_error,
        }
        return self

    # -- inference -----------------------------------------------------------------------------

    def _check_fitted(self):
        if self.params is None:
            raise RuntimeError("the network is not trained; call fit() or FlowNet.pretrained()")

    def _outputs(self, x, u) -> np.ndarray:
        self._check_fitted()
        f = (_features(x, u, self.grid_size)[None, :] - self.mean) / self.std
        return _forward(self.params, f)[-1][0]

    def predict_proba(self, x, u, cases=None) -> dict[str, float]:
        """Softmax output for each case name (not a calibrated probability).

        With noisy data the values tend to be higher than the actual hit rate.

        ``cases`` (names) restricts the candidates: the probabilities of the allowed cases are renormalised
        to sum to one (uniform if the network gives them practically no mass; the fit then decides).
        """
        p = _softmax(self._outputs(x, u)[None, : self.n_cls])[0]
        proba = {name: float(pi) for name, pi in zip(self.case_names, p)}
        if cases is None:
            return proba
        allowed = {get_case(c).name: proba[get_case(c).name] for c in cases}
        total = sum(allowed.values())
        if total < 1e-6:
            return {n: 1.0 / len(allowed) for n in allowed}
        return {n: v / total for n, v in allowed.items()}

    def predict(self, x, u) -> str:
        proba = self.predict_proba(x, u)
        return max(proba, key=proba.get)

    def shortlist(self, x, u, k: int = 3, cases=None) -> list[FlowCase]:
        """The ``k`` most probable cases (among ``cases`` if given), most probable first."""
        proba = self.predict_proba(x, u, cases)
        return [get_case(n) for n in sorted(proba, key=proba.get, reverse=True)[:k]]

    def predict_start(self, x, u, case_name: str) -> tuple[float, ...]:
        """Guess of the parameters of ``case_name`` in the normalised fit space.

        The result is clipped into the fit bounds and can be passed to
        :func:`mlfluiddynamics.fitting.rank_cases` via ``initial``.
        """
        if self.target_mean is None:
            raise RuntimeError("this model has no parameter head; retrain it with fit()")
        case = get_case(case_name)
        lo, hi = self.slots[case_name]
        z = self._outputs(x, u)[self.n_cls + lo : self.n_cls + hi]
        guess = z * self.target_std[lo:hi] + self.target_mean[lo:hi]
        lower, upper = np.asarray(case.lower), np.asarray(case.upper)
        margin = 1e-6 * (upper - lower)
        return tuple(float(v) for v in np.clip(guess, lower + margin, upper - margin))

    def rank(self, x, u, k: int = 3, multistart: bool = True, cases=None) -> list[FitResult]:
        """Recognise, guess start values for the ``k`` best cases and run the physical fit.

        With ``multistart=False`` every shortlisted case is fitted from the guessed start only.
        """
        shortlist = self.shortlist(x, u, k, cases)
        initial = {c.name: self.predict_start(x, u, c.name) for c in shortlist}
        return rank_cases(x, u, cases=shortlist, initial=initial, multistart=multistart)

    def identify(self, x, u, k: int = 3, multistart: bool = False, cases=None) -> list[FitResult]:
        """Most plausible case, deciding with the network *and* the physical fit.

        The ``k`` most probable cases are fitted (from the network's guessed start values) and ranked by
        ``score = network probability x BIC weight``, normalised over the candidates. The network knows
        which parameter ranges are plausible (so it does not prefer a simpler nested case for a profile
        that merely looks like it); the BIC weight knows how well the fitted curve matches the data.
        Either alone is less accurate than the product. The score is a ranking criterion, not a calibrated
        probability. Returns the fits sorted by score; ``result.score`` holds the score. ``cases`` restricts
        the candidates to the given case names (e.g. only pipe flows).
        """
        proba = self.predict_proba(x, u, cases)
        fits = self.rank(x, u, k=k, multistart=multistart, cases=cases)
        raw = np.array([proba[f.case.name] * f.weight for f in fits])
        total = raw.sum()
        scores = raw / total if total > 0 else np.full(len(fits), 1.0 / len(fits))
        ranked = [replace(f, score=float(sc)) for f, sc in zip(fits, scores)]
        ranked.sort(key=lambda f: (-f.score, f.bic))
        return ranked

    def decide(self, x, u, k: int = 3, threshold: float = 0.9, cases=None, multistart: bool = False):
        """:meth:`identify` plus a verdict whether the result is unambiguous (see :func:`mlfluiddynamics.decision.decide`)."""
        return decide(self.identify(x, u, k=k, multistart=multistart, cases=cases), threshold)

    def accuracy_vs_noise(self, noises=(0.0, 0.01, 0.03, 0.05), n_per_case: int = 100, seed: int = 12345):
        """Top-1 / top-3 accuracy on fresh synthetic data for each noise level.

        Noise is relative to the peak velocity; parameters are drawn from the wide training
        ranges, so the result is an in-distribution estimate.
        """
        self._check_fitted()
        out = {}
        for noise in noises:
            rng = np.random.default_rng(seed)
            top1 = top3 = total = 0
            for name in self.case_names:
                case = get_case(name)
                for _ in range(n_per_case):
                    x, u, _ = simulate(
                        case, _sample_params(case, rng), n=int(rng.integers(12, 80)),
                        noise=noise, rng=rng, random_x=True,
                    )
                    proba = self.predict_proba(x, u)
                    ranked = sorted(proba, key=proba.get, reverse=True)
                    top1 += ranked[0] == name
                    top3 += name in ranked[:3]
                    total += 1
            out[float(noise)] = {"top1": top1 / total, "top3": top3 / total}
        return out

    # -- persistence ---------------------------------------------------------------------------

    def save(self, path=PRETRAINED_PATH) -> None:
        self._check_fitted()
        arrays = {f"p{i}": p for i, p in enumerate(self.params)}
        if self.target_mean is not None:
            arrays.update(target_mean=self.target_mean, target_std=self.target_std)
        np.savez(
            path,
            mean=self.mean,
            std=self.std,
            case_names=np.array(self.case_names),
            hidden=np.array(self.hidden),
            grid_size=np.array(self.grid_size),
            **arrays,
        )

    @classmethod
    def load(cls, path=PRETRAINED_PATH) -> "FlowNet":
        with np.load(path, allow_pickle=False) as data:
            grid = int(data["grid_size"]) if "grid_size" in data.files else 32
            net = cls(case_names=[str(n) for n in data["case_names"]], hidden=tuple(data["hidden"]), grid_size=grid)
            net.mean, net.std = data["mean"], data["std"]
            net.params = [data[f"p{i}"] for i in range(2 * (len(net.hidden) + 1))]
            if "target_mean" in data.files:
                net.target_mean, net.target_std = data["target_mean"], data["target_std"]
        return net

    @classmethod
    def pretrained(cls) -> "FlowNet":
        """The model shipped with the package (see ``examples/train_flownet.py``)."""
        if not PRETRAINED_PATH.exists():
            raise FileNotFoundError(
                f"{PRETRAINED_PATH} not found; train a model with examples/train_flownet.py"
            )
        return cls.load(PRETRAINED_PATH)
