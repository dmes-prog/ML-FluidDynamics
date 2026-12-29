"""Synthetic measurement data generated from the analytical cases."""

from __future__ import annotations

import numpy as np

from .cases import FlowCase

__all__ = ["simulate"]


def simulate(
    case: FlowCase,
    params=None,
    n: int = 40,
    noise: float = 0.0,
    rng=None,
    random_x: bool = False,
    length: float = 1.0,
):
    """Generate noisy "measurements" of ``case``.

    Parameters
    ----------
    params : parameter tuple; drawn at random from the case's ranges if ``None``.
    n : number of measurement points (including both ends of the domain).
    noise : standard deviation of Gaussian noise relative to the peak velocity.
    random_x : scatter the measurement positions instead of using a uniform grid.
    length : physical length of the domain; positions are returned as ``xi * length``.

    Returns
    -------
    x, u, params
    """
    rng = np.random.default_rng(rng)
    if params is None:
        params = case.sample_params(rng)
    if random_x:
        inner = rng.uniform(0.0, 1.0, max(n - 2, 0))
        xi = np.sort(np.concatenate(([0.0], inner, [1.0])))
    else:
        xi = np.linspace(0.0, 1.0, n)
    u = case.evaluate(xi, params)
    peak = float(np.max(np.abs(u)))
    if noise > 0.0:
        u = u + rng.normal(0.0, noise * peak, size=u.shape)
    return xi * length, u, tuple(params)
