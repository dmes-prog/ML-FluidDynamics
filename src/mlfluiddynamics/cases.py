"""Library of canonical flow profiles with analytical solutions.

Every case describes a one-dimensional profile ``u(xi)`` on the normalised
coordinate ``xi`` in ``[0, 1]`` (``xi = 0`` is the wall / reference side,
``xi = 1`` the opposite wall, the centreline or the free stream). The
profiles are exact solutions of simple PDEs / ODEs that appear again and
again in industrial fluid mechanics.

Amplitude parameters (``a``, ``b``) scale the velocity; the remaining
parameters shape the profile (penetration depth, exponent, phase, ...).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from functools import lru_cache

from scipy.integrate import solve_ivp
from scipy.special import erfc, jv

__all__ = ["FlowCase", "CASES", "get_case", "list_cases"]


@dataclass(frozen=True)
class FlowCase:
    """One analytical flow profile together with its metadata."""

    name: str
    title: str
    pde: str
    application: str
    param_names: tuple[str, ...]
    lower: tuple[float, ...]
    upper: tuple[float, ...]
    amplitude_params: tuple[str, ...]
    starts: tuple[tuple[float, ...], ...]
    sample_ranges: tuple[tuple[float, float], ...]
    func: Callable[..., np.ndarray]

    @property
    def n_params(self) -> int:
        return len(self.param_names)

    def evaluate(self, xi, params) -> np.ndarray:
        """Evaluate the profile on normalised coordinates ``xi``."""
        return self.func(np.asarray(xi, dtype=float), *params)

    def sample_params(self, rng: np.random.Generator) -> tuple[float, ...]:
        """Draw a random, physically sensible parameter set."""
        return tuple(float(rng.uniform(lo, hi)) for lo, hi in self.sample_ranges)


# --- profile functions ------------------------------------------------------

def _couette(xi, a):
    return a * xi


def _poiseuille_plane(xi, a):
    return a * xi * (1.0 - xi)


def _couette_poiseuille(xi, a, b):
    return a * xi + b * xi * (1.0 - xi)


def _hagen_poiseuille(xi, a):
    return a * (1.0 - xi**2)


def _stokes_first(xi, a, delta):
    return a * erfc(xi / delta)


def _stokes_second(xi, a, delta, phi):
    s = xi / delta
    return a * np.exp(-s) * np.cos(s - phi)


def _laplace_dirichlet(xi, a):
    return a * np.sinh(np.pi * xi) / np.sinh(np.pi)


def _power_law(xi, a, p):
    return a * np.power(np.clip(xi, 0.0, None), p)


_BLASIUS_FPP0 = 0.33205733621519630  # f''(0) for f''' + f f''/2 = 0, f(0) = f'(0) = 0, f'(inf) = 1
_BLASIUS_ETA_MAX = 14.0


@lru_cache(maxsize=1)
def _blasius_table():
    """Numerical Blasius solution f'(eta) on a fine grid, and the eta where f' = 0.99."""
    sol = solve_ivp(
        lambda _t, y: [y[1], y[2], -0.5 * y[0] * y[2]],
        (0.0, _BLASIUS_ETA_MAX),
        [0.0, 0.0, _BLASIUS_FPP0],
        method="DOP853",
        rtol=1e-11,
        atol=1e-13,
        dense_output=True,
    )
    eta = np.linspace(0.0, _BLASIUS_ETA_MAX, 14001)
    fp = sol.sol(eta)[1]
    eta99 = float(np.interp(0.99, fp, eta))
    return eta, fp, eta99


def _blasius(xi, a, delta):
    # delta = boundary-layer thickness (99 %) as a fraction of the domain
    eta, fp, eta99 = _blasius_table()
    return a * np.interp(eta99 * np.asarray(xi, dtype=float) / delta, eta, fp, right=1.0)


def _womersley(xi, a, alpha, phi):
    # Pulsatile pipe flow (xi = r/R) at phase phi; alpha = R sqrt(omega/nu) is the Womersley number.
    # Normalised so that alpha -> 0 gives the parabola a (1 - xi^2) at phi = 0.
    # Note: (a, phi) and (-a, phi + pi) give the same profile; a fit may return either.
    k = np.exp(0.75j * np.pi) * alpha
    xi = np.asarray(xi, dtype=float)
    h = (1.0 - jv(0, k * xi) / jv(0, k)) * (-4j / alpha**2)
    return a * np.real(np.exp(1j * phi) * h)


_AMP = 50.0  # bound for amplitude parameters on unit-normalised data

_ALL = (
    FlowCase(
        name="couette",
        title="Plane Couette flow",
        pde="u'' = 0,  u(0) = 0,  u(1) = U",
        application="Rotational viscometers, journal bearings, thin lubricant films",
        param_names=("a",),
        lower=(-_AMP,),
        upper=(_AMP,),
        amplitude_params=("a",),
        starts=((1.0,),),
        sample_ranges=((0.5, 3.0),),
        func=_couette,
    ),
    FlowCase(
        name="poiseuille_plane",
        title="Plane Poiseuille flow",
        pde="mu u'' = -G,  u(0) = u(1) = 0   (a = G h^2 / 2 mu)",
        application="Flat cooling channels, heat exchanger gaps, microfluidic slits",
        param_names=("a",),
        lower=(-_AMP,),
        upper=(_AMP,),
        amplitude_params=("a",),
        starts=((4.0,),),
        sample_ranges=((0.5, 3.0),),
        func=_poiseuille_plane,
    ),
    FlowCase(
        name="couette_poiseuille",
        title="Combined Couette-Poiseuille flow",
        pde="mu u'' = -G,  u(0) = 0,  u(1) = U",
        application="Extruders, lubrication with pressure gradient, coating dies",
        param_names=("a", "b"),
        lower=(-_AMP, -_AMP),
        upper=(_AMP, _AMP),
        amplitude_params=("a", "b"),
        starts=((1.0, 1.0), (1.0, -1.0), (0.1, 4.0)),
        sample_ranges=((0.5, 3.0), (0.5, 3.0)),
        func=_couette_poiseuille,
    ),
    FlowCase(
        name="hagen_poiseuille",
        title="Hagen-Poiseuille pipe flow",
        pde="mu (u'' + u'/r) = -G,  u'(0) = 0,  u(R) = 0   (xi = r/R)",
        application="Pipelines, hoses, blood vessels, capillary viscometers",
        param_names=("a",),
        lower=(-_AMP,),
        upper=(_AMP,),
        amplitude_params=("a",),
        starts=((1.0,),),
        sample_ranges=((0.5, 3.0),),
        func=_hagen_poiseuille,
    ),
    FlowCase(
        name="stokes_first",
        title="Stokes' first problem (Rayleigh)",
        pde="u_t = nu u_yy,  u(0,t) = U   ->  u = U erfc(y / (2 sqrt(nu t)))",
        application="Impulsively started plates, start-up transients, diffusion layers",
        param_names=("a", "delta"),
        lower=(-_AMP, 0.02),
        upper=(_AMP, 5.0),
        amplitude_params=("a",),
        starts=((1.0, 0.1), (1.0, 0.3), (1.0, 1.0)),
        sample_ranges=((0.5, 3.0), (0.08, 0.6)),
        func=_stokes_first,
    ),
    FlowCase(
        name="stokes_second",
        title="Stokes' second problem (oscillating wall)",
        pde="u_t = nu u_yy,  u(0,t) = U cos(w t)   ->  damped wave in y",
        application="Oscillating plates, acoustic boundary layers, pulsating flows",
        param_names=("a", "delta", "phi"),
        lower=(-_AMP, 0.02, -np.pi),
        upper=(_AMP, 3.0, np.pi),
        amplitude_params=("a",),
        starts=((1.0, 0.2, 0.0), (1.0, 0.5, 0.5), (1.0, 1.0, 0.0), (1.0, 0.3, -0.7)),
        sample_ranges=((0.5, 3.0), (0.1, 0.5), (-1.0, 1.0)),
        func=_stokes_second,
    ),
    FlowCase(
        name="blasius",
        title="Blasius boundary layer (flat plate)",
        pde="f''' + f f''/2 = 0,  f(0) = f'(0) = 0,  f'(inf) = 1   (u = U f'(eta), eta = y sqrt(U/(nu x)))",
        application="Flat-plate boundary layers, wind tunnels, aerodynamic surfaces at zero pressure gradient",
        param_names=("a", "delta"),
        lower=(-_AMP, 0.05),
        upper=(_AMP, 3.0),
        amplitude_params=("a",),
        starts=((1.0, 0.3), (1.0, 0.6), (1.0, 1.0), (1.0, 2.0)),
        sample_ranges=((0.5, 3.0), (0.25, 0.9)),
        func=_blasius,
    ),
    FlowCase(
        name="womersley",
        title="Womersley pulsatile pipe flow (snapshot)",
        pde="u_t = -p_x/rho + nu (u_rr + u_r/r),  p_x ~ cos(omega t)  ->  Bessel-function profile",
        application="Blood flow in arteries, reciprocating pumps, pulsating pipe flows (alpha < ~2: quasi-steady parabola)",
        param_names=("a", "alpha", "phi"),
        lower=(-300.0, 0.3, -np.pi),
        upper=(300.0, 10.0, np.pi),
        amplitude_params=("a",),
        starts=((1.0, 1.0, 0.0), (2.0, 3.0, 0.3), (6.0, 5.0, 0.0), (16.0, 8.0, -0.5), (4.0, 4.0, -0.7)),
        sample_ranges=((0.5, 3.0), (3.0, 9.0), (-1.4, 1.4)),
        func=_womersley,
    ),
    FlowCase(
        name="laplace_dirichlet",
        title="Laplace equation, Dirichlet data (square, centreline)",
        pde="u_xx + u_yy = 0,  u(x,1) = U sin(pi x), other sides 0  (slice x = 1/2)",
        application="Potential flow, steady heat conduction, electrostatics analogies",
        param_names=("a",),
        lower=(-_AMP,),
        upper=(_AMP,),
        amplitude_params=("a",),
        starts=((1.0,),),
        sample_ranges=((0.5, 3.0),),
        func=_laplace_dirichlet,
    ),
    FlowCase(
        name="power_law",
        title="Turbulent power-law profile",
        pde="empirical: u = U (y/R)^p   (p = 1/7 for Re ~ 1e5)",
        application="Turbulent pipe / channel flow, boundary layers, ventilation ducts",
        param_names=("a", "p"),
        lower=(-_AMP, 0.05),
        upper=(_AMP, 0.9),
        amplitude_params=("a",),
        starts=((1.0, 0.14), (1.0, 0.3), (1.0, 0.6)),
        sample_ranges=((0.5, 3.0), (0.08, 0.6)),
        func=_power_law,
    ),
)

CASES: dict[str, FlowCase] = {c.name: c for c in _ALL}


def get_case(name: str) -> FlowCase:
    """Return a case by name, with a helpful error for typos."""
    try:
        return CASES[name]
    except KeyError:
        raise KeyError(f"unknown flow case {name!r}; available: {sorted(CASES)}") from None


def list_cases() -> list[FlowCase]:
    """All registered cases in registration order."""
    return list(CASES.values())
