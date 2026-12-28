"""Command line interface: ``mlfluiddynamics measurements.csv``."""

from __future__ import annotations

import argparse
import sys

import numpy as np

from .cases import get_case, list_cases
from .decision import decide, suggest_positions
from .evaluation import GEOMETRIES, evaluate
from .fitting import format_ranking, prepare, rank_cases
from .io import load_csv
from .statistical_calibration import format_sensitivity, rho_sensitivity
from .diagnostics import diagnose
from .unknown import detect_unknown
from .validation import validate_measurements

__all__ = ["main"]


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="mlfluiddynamics",
        description="Match measured velocity points to an analytical flow profile.",
    )
    p.add_argument("csv", nargs="?", help="text file with a position and a velocity column")
    p.add_argument("--xcol", type=int, default=0, help="zero-based position column (default: 0)")
    p.add_argument("--ucol", type=int, default=1, help="zero-based velocity column (default: 1)")
    p.add_argument(
        "--domain",
        type=float,
        nargs=2,
        metavar=("X0", "X1"),
        help="positions of the two ends of the flow domain (e.g. the walls); "
        "default: first and last measurement position",
    )
    p.add_argument("--top", type=int, default=5, help="number of ranked cases to show (default: 5)")
    p.add_argument(
        "--nn",
        action="store_true",
        help="pre-select candidates with the pretrained neural network (FlowNet, NumPy only)",
    )
    p.add_argument("--shortlist", type=int, default=3, help="candidates kept by --nn (default: 3)")
    p.add_argument(
        "--single-start",
        action="store_true",
        help="with --nn: fit each candidate only from the network's parameter guess (about 6x faster)",
    )
    p.add_argument(
        "--cases",
        metavar="NAMES",
        help="restrict the candidates to these comma-separated cases, e.g. hagen_poiseuille,power_law "
        "(see --list-cases); removes confusions with cases that cannot apply",
    )
    p.add_argument(
        "--threshold",
        type=float,
        default=0.9,
        help="minimum score of the best case for a clear decision; below it the result is reported as "
        "not unambiguous together with a suggestion where to measure more (default: 0.9)",
    )
    p.add_argument(
        "--alpha",
        type=float,
        default=0.01,
        help="significance level of the unknown-flow detector (default: 0.01)",
    )
    p.add_argument(
        "--tolerance",
        type=float,
        default=0.02,
        help="systematic error (fraction of the peak velocity) below which a rejected model is only "
        "called APPROXIMATE instead of UNKNOWN (default: 0.02)",
    )
    p.add_argument(
        "--noise-std",
        type=float,
        help="independently known noise standard deviation in velocity units; enables a chi-square test",
    )
    p.add_argument(
        "--bootstrap",
        action="store_true",
        help="additionally calibrate the adequacy test by parametric bootstrap (much slower)",
    )
    p.add_argument(
        "--rho",
        type=float,
        nargs="+",
        help="with --bootstrap: assumed noise correlation(s) between neighbouring points "
        "(default: 0 0.3 0.6)",
    )
    p.add_argument("--n-boot", type=int, help="with --bootstrap: samples per candidate (default: 199)")
    p.add_argument("--plot", metavar="PNG", help="save a plot of the best fits (needs matplotlib)")
    p.add_argument("--list-cases", action="store_true", help="list the available flow cases and exit")

    g = p.add_argument_group("evaluation of the best case (SI units assumed)")
    g.add_argument("--evaluate", action="store_true", help="derive flow rate, wall shear, ... with uncertainty")
    g.add_argument("--geometry", choices=GEOMETRIES, help="override the default geometry of the best case")
    g.add_argument("--viscosity", type=float, help="dynamic viscosity [Pa s]")
    g.add_argument("--density", type=float, help="density [kg/m^3]")
    g.add_argument("--conduit-length", type=float, help="length for the pressure drop [m]")
    return p


def main(argv=None) -> int:
    args = _build_parser().parse_args(argv)

    if args.list_cases:
        for c in list_cases():
            print(f"{c.name:<20} {c.title}\n{'':<20} PDE: {c.pde}\n{'':<20} use: {c.application}\n")
        return 0
    if not args.csv:
        print("error: a data file is required (or use --list-cases)", file=sys.stderr)
        return 2

    if not args.bootstrap and (args.rho is not None or args.n_boot is not None):
        print("error: --rho and --n-boot require --bootstrap", file=sys.stderr)
        return 2
    if args.bootstrap and args.noise_std is not None:
        print("error: --bootstrap does not use --noise-std; give only one of them", file=sys.stderr)
        return 2
    rhos = args.rho if args.rho is not None else [0.0, 0.3, 0.6]
    n_boot = args.n_boot if args.n_boot is not None else 199
    if args.bootstrap:
        if not all(-1.0 < r < 1.0 for r in rhos):
            print("error: --rho values must be between -1 and 1", file=sys.stderr)
            return 2
        if n_boot < 1 or 1.0 / (n_boot + 1) > args.alpha:
            print("error: --n-boot is too small to reject at this --alpha", file=sys.stderr)
            return 2

    try:
        x, u = load_csv(args.csv, args.xcol, args.ucol)
        print(validate_measurements(x, u).summary() + "\n")
        names = [get_case(n.strip()).name for n in args.cases.split(",")] if args.cases else None
        domain = args.domain
        if domain is not None:
            prepare(x, u, domain)  # fail early on an invalid domain
        use_nn = args.nn
        if use_nn and domain is not None and not np.allclose(
            (x.min(), x.max()), domain, rtol=0.0, atol=1e-6 * (domain[1] - domain[0])
        ):
            print("note: FlowNet needs measurements at both domain ends; fitting all cases instead\n")
            use_nn = False
        if use_nn:
            from .nn import FlowNet

            net = FlowNet.pretrained()
            shortlist = net.shortlist(x, u, k=args.shortlist, cases=names)
            print("NN shortlist:", ", ".join(c.name for c in shortlist), "\n")
            results = net.identify(x, u, k=args.shortlist, multistart=not args.single_start, cases=names)
        else:
            results = rank_cases(x, u, [get_case(n) for n in names] if names else None, domain=domain)
        print(format_ranking(results, args.top))
        if use_nn:
            print("note: the score includes FlowNet outputs, which are not calibrated probabilities")
        if not args.evaluate:  # the evaluation table repeats these as notes
            for w in results[0].identifiability_warnings():
                print(f"  parameter warning: {w}")
        decision = decide(results, args.threshold)
        print("\n" + decision.message)
        if not decision.decided and len(decision.ranking) > 1:
            print(suggest_positions(decision.ranking[0], decision.ranking[1], x=x).describe())
        results = decision.ranking
        # the adequacy statement always covers all (allowed) cases, independent of the NN shortlist
        full = rank_cases(x, u, [get_case(n) for n in names] if names else None, domain=domain)
        report = detect_unknown(full, x, u, alpha=args.alpha, tolerance=args.tolerance, noise_std=args.noise_std)
        print("\n" + report.message)
        print("note: this test assumes independent noise; correlated errors can cause many false "
              "rejections (see VALIDATION.md)")
        if report.candidates and report.verdict.value != "KNOWN":
            print(report.table())
        if args.bootstrap:
            print(f"\nrunning the bootstrap ({len(full)} candidates, {len(rhos)} value(s) of rho) ...",
                  flush=True)
            reports = rho_sensitivity(full, x, u, rhos=rhos, n_boot=n_boot, alpha=args.alpha,
                                      tolerance=args.tolerance, domain=domain)
            print(format_sensitivity(reports))
            for r in reports:
                if r.candidates and r.verdict.value != "KNOWN":
                    print(f"\nrho = {r.rho:g}\n{r.table()}")
        for w in diagnose(full[0], x, u, noise_std=args.noise_std).warnings:
            print(f"  residual warning: {w}")
        if args.evaluate:
            ev = evaluate(
                results[0],
                geometry=args.geometry,
                viscosity=args.viscosity,
                density=args.density,
                conduit_length=args.conduit_length,
            )
            print("\n" + ev.table())
    except (OSError, ValueError, RuntimeError, ImportError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if args.plot:
        from .plotting import plot_ranking

        plot_ranking(x, u, results, args.plot)
        print(f"\nplot saved to {args.plot}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
