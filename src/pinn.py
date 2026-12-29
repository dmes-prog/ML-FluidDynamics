"""Physics-constrained fitting for steady 1-D constant-forcing shear flows.

For the supported equation ``u_xixi + G = 0`` the solution is exactly
quadratic.  Fitting that solution family directly is more identifiable and
reproducible than asking a generic neural network to discover a constant
second derivative from a soft penalty.  The public ``fit_pinn`` name is retained for API compatibility. Two backends
are available:

* ``backend="lstsq"`` (default): deterministic physics-constrained least
  squares; it fits the exact quadratic solution family directly.
* ``backend="torch"``: an experimental physics-informed neural network
  (PyTorch, optional: ``pip install mlfluiddynamics[pinn]``). It is regularised by
  the residual of ``u'' + G = 0``. The forcing term is warm-started from the
  closed-form estimate. This backend is not the default and should not be
  interpreted as evidence that the full ML-FluidDynamics pipeline is a PINN.

The returned ``source`` is the dimensional driving term in physical
coordinates: ``G = -d²u/dx²`` (velocity / length²).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .fitting import Normalization, prepare

__all__ = ["PINNResult", "fit_pinn"]


def _require_torch():
    try:
        import torch
    except ImportError as exc:
        raise ImportError("backend='torch' needs PyTorch: pip install mlfluiddynamics[pinn]") from exc
    return torch


@dataclass
class PINNResult:
    """Fitted profile (quadratic or neural network) and dimensional driving term."""

    source: float
    norm: Normalization
    loss_history: list[float] = field(default_factory=list, repr=False)
    _coefficients: np.ndarray = field(default_factory=lambda: np.zeros(3), repr=False)
    _net: object = field(default=None, repr=False)

    def predict(self, x) -> np.ndarray:
        """Evaluate the fitted denoised velocity at physical positions ``x``."""
        xi = self.norm.to_xi(x)
        if self._net is not None:
            torch = _require_torch()
            xt = torch.as_tensor(np.asarray(xi)[:, None], dtype=torch.float64)
            with torch.no_grad():
                return self._net(xt).squeeze(1).numpy() * self.norm.scale
        c0, c1, g_hat = self._coefficients
        u_hat = c0 + c1 * xi - 0.5 * g_hat * xi**2
        return u_hat * self.norm.scale


def fit_pinn(
    x,
    u,
    *,
    hidden=(32, 32),
    epochs: int = 4000,
    lr: float = 2e-3,
    pde_weight: float = 1.0,
    n_collocation: int = 64,
    seed: int = 0,
    backend: str = "lstsq",
) -> PINNResult:
    """Fit the exact solution family of ``u_xixi + G_hat = 0``.

    The default ``lstsq`` backend is deterministic. The optional ``torch``
    backend trains an experimental PINN and may be slower or less stable;
    it is provided for comparison and exploration, not used by FlowNet.

    ``hidden``, ``epochs``, ``lr``, ``pde_weight``, ``n_collocation`` and
    ``seed`` only affect ``backend="torch"``.

    The fit estimates ``u_hat(xi) = c0 + c1*xi - 0.5*G_hat*xi**2``.
    This covers steady plane Couette, plane Poiseuille and combined
    Couette-Poiseuille profiles, but not pipe, transient or turbulent flows.
    """
    if backend not in ("lstsq", "torch"):
        raise ValueError("backend must be 'lstsq' or 'torch'")
    xi, uhat, norm = prepare(x, u)

    # Linear least squares for the exact general solution of u'' + G_hat = 0.
    design = np.column_stack((np.ones_like(xi), xi, -0.5 * xi**2))
    coefficients, _, rank, _ = np.linalg.lstsq(design, uhat, rcond=None)
    if rank < 3:
        raise ValueError("measurement positions do not identify a quadratic profile")

    residual = design @ coefficients - uhat
    length = norm.x1 - norm.x0
    if backend == "torch":
        return _fit_torch(xi, uhat, norm, float(coefficients[2]), hidden, epochs, lr,
                          pde_weight, n_collocation, seed)
    source = float(coefficients[2] * norm.scale / length**2)
    mse = float(np.mean(residual**2))
    return PINNResult(
        source=source,
        norm=norm,
        loss_history=[mse],
        _coefficients=np.asarray(coefficients, dtype=float),
    )


def _fit_torch(xi, uhat, norm, g0, hidden, epochs, lr, pde_weight, n_collocation, seed):
    torch = _require_torch()
    torch.manual_seed(seed)
    xt = torch.as_tensor(np.asarray(xi)[:, None], dtype=torch.float64)
    ut = torch.as_tensor(np.asarray(uhat)[:, None], dtype=torch.float64)

    layers, width = [], 1
    for h in hidden:
        layers += [torch.nn.Linear(width, h), torch.nn.Tanh()]
        width = h
    layers.append(torch.nn.Linear(width, 1))
    net = torch.nn.Sequential(*layers).double()
    g = torch.nn.Parameter(torch.tensor(g0, dtype=torch.float64))  # warm start

    optimizer = torch.optim.Adam(list(net.parameters()) + [g], lr=lr)
    xc = torch.linspace(0.0, 1.0, n_collocation, dtype=torch.float64)[:, None].requires_grad_(True)

    history: list[float] = []
    for _ in range(epochs):
        optimizer.zero_grad()
        data_loss = torch.mean((net(xt) - ut) ** 2)
        uc = net(xc)
        du = torch.autograd.grad(uc.sum(), xc, create_graph=True)[0]
        d2u = torch.autograd.grad(du.sum(), xc, create_graph=True)[0]
        pde_loss = torch.mean((d2u + g) ** 2)
        loss = data_loss + pde_weight * pde_loss
        loss.backward()
        optimizer.step()
        history.append(float(loss.detach()))

    length = norm.x1 - norm.x0
    source = float(g.detach()) * norm.scale / length**2
    return PINNResult(source=source, norm=norm, loss_history=history, _net=net)
