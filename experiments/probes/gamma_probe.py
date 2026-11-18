"""What metrics/gamma.py returns on fields of known gamma, and on the deposited maps.

    python experiments/probes/gamma_probe.py                       # synthetic fields only
    python experiments/probes/gamma_probe.py --maps data/external/lefebvre2024

Prints markdown; docs/studies/gamma_data_search.md records the output. The synthetic cases are the ones
tests/test_gamma.py asserts on (same generators, sizes and seeds), so every number in the
tables is behind a test and its tolerance; this script only makes the numbers visible. The
maps are whatever data/external/fetch.py unpacked.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from asterism.metrics.gamma import estimate_gamma, ladder_coverage          # noqa: E402
from asterism.units import Q_                                               # noqa: E402
from tests import test_gamma as T                                           # noqa: E402

UM = Q_(1.0, "um")
PX30 = Q_(30.0, "um")
HEAD = ("| field | gamma_rms expected | measured (95 % CI) | error | gamma_local expected | "
        "measured (95 % CI) | error | fitted wavelengths, um (bands) | co-dimension |\n"
        "|---|---|---|---|---|---|---|---|---|")


def _g(fit) -> str:
    if fit.gamma is None:
        return "refused"
    return f"{fit.gamma:.4f} ({fit.ci95[0]:.4f}-{fit.ci95[1]:.4f})"


def _error(fit, truth, tol) -> str:
    if fit.gamma is None:
        return "REFUSED"
    err = fit.gamma / truth - 1.0
    return f"{100 * err:+.2f} % (tol {100 * tol:.0f} %: {'ok' if abs(err) <= tol else 'FAIL'})"


def _row(name, truth_rms, truth_local, est, tol_local=T.TOL) -> str:
    rms, loc = est.fits["rms"], est.fits["local"]
    rng = est.fitted_range.magnitude
    codim = "-" if est.codimension is None else f"{est.codimension:.2f}"
    return (f"| {name} | {truth_rms:.4f} | {_g(rms)} | {_error(rms, truth_rms, T.TOL)} | "
            f"{truth_local:.4f} | {_g(loc)} | {_error(loc, truth_local, tol_local)} | "
            f"{rng[0]:g}-{rng[1]:g} ({int(est.fitted.sum())}) | {codim} |")


def synthetic() -> None:
    print("### Synthetic fields of known gamma\n")
    print(HEAD)
    for h in (0.5, 1.0, 1.5, 3.0):
        est = estimate_gamma(T.grf((65536,), h, np.random.default_rng(100)), UM)
        print(_row(f"1-D Gaussian field, H = {h}, 65536 px, periodic", 2.0**-h, 2.0**-h, est))
    for h in (0.5, 1.0, 1.5, 3.0):
        est = estimate_gamma(T.grf((1024, 1024), h, np.random.default_rng(200)), PX30)
        print(_row(f"2-D Gaussian field, H = {h}, 1024 x 1024 px of 30 um, periodic",
                   2.0**-h, 2.0**-h, est))
    for h in (1.0, 3.0):
        f = T.grf((262144,), h, np.random.default_rng(300))[100000:165536]
        print(_row(f"1-D Gaussian field, H = {h}, 65536-px crop of 262144", 2.0**-h, 2.0**-h,
                   estimate_gamma(f, UM)))
    for h in (1.0, 3.0):
        f = T.grf((2048, 2048), h, np.random.default_rng(400))[300:1324, 700:1724]
        print(_row(f"2-D Gaussian field, H = {h}, 1024 x 1024 crop of 2048 x 2048",
                   2.0**-h, 2.0**-h, estimate_gamma(f, UM)))
    est = estimate_gamma(T.grf((256, 32768), 1.0, np.random.default_rng(500))[0], UM,
                         fit_range=(Q_(4.0, "um"), Q_(256.0, "um")))
    print(_row("row of a 2-D Gaussian field, H = 1 (PSD k^-4 in 2-D)", 0.5, 0.5, est))
    est = estimate_gamma(T.telegraph(1 << 20, 16384, np.random.default_rng(600)), UM,
                         fit_range=(Q_(16.0, "um"), Q_(1024.0, "um")))
    print(_row("1-D piecewise constant (Poisson jumps, mean run 16384 px)", 2.0**-0.5, 1.0, est,
               tol_local=T.TOL_LOCAL_EDGES))
    est = estimate_gamma(T.cartoon(1024, 12, 150.0, 400.0, np.random.default_rng(700)), UM,
                         fit_range=(Q_(8.0, "um"), Q_(64.0, "um")))
    print(_row("2-D piecewise constant (12 discs, radius 150-400 px)", 2.0**-0.5, 1.0, est,
               tol_local=T.TOL_LOCAL_EDGES))
    for g in (0.35, 0.5, 0.7):
        print(_row(f"16 harness scenes, 8 levels, scene.gamma = {g}, level l drawn at w/2^l, "
                   "height = amplitude", g / np.sqrt(2.0), g, T._ladder_estimate(g)))
    print(_row("the same, scene.gamma = 0.35, integral = amplitude (what the operator sees)",
               0.35 * np.sqrt(2.0), 0.70, T._ladder_estimate(0.35, integrated=True)))

    print("\n### Interval coverage (Gaussian fields, H = 1, truth 0.5)\n")
    for label, shape, n, base in (("1-D, 65536 px", (65536,), 20, 1000),
                                  ("2-D, 512 x 512 px", (512, 512), 12, 2000)):
        ests = [estimate_gamma(T.grf(shape, 1.0, np.random.default_rng(base + s)), UM, seed=s)
                for s in range(n)]
        good = [e for e in ests if not e.refused]
        inside = sum(e.ci95[0] <= 0.5 <= e.ci95[1] for e in good)
        g = np.array([e.gamma for e in good])
        width = np.median([e.ci95[1] - e.ci95[0] for e in good])
        print(f"- {label}: truth inside the stated 95 % interval in {inside} of {n} seeds "
              f"({n - len(good)} refused); estimates {g.min():.4f}-{g.max():.4f}, sd "
              f"{g.std(ddof=1):.4f}; median interval width {width:.4f} (3.92 sd = "
              f"{3.92 * g.std(ddof=1):.4f})")

    print("\n### Fields that are not power laws, or too small to tell\n")
    rng = np.random.default_rng(901)
    red = T.grf((512, 512), 0.5, np.random.default_rng(902))
    white = np.random.default_rng(910).standard_normal((512, 512))
    ladder, _ = T.ladder_profile(0.5, 16, 1.5, seed=800)
    cases = [
        ("1-D Gaussian-correlated noise (correlation length 32 px)",
         T.correlated_noise(65536, 32.0, np.random.default_rng(900)), UM, None),
        ("1-D Gaussian field H = 1 plus white noise at 1 % of its rms",
         T.grf((65536,), 1.0, rng) + 1e-2 * rng.standard_normal(65536), UM, None),
        ("2-D Gaussian field H = 0.5 through a 0.5 mm sliding disc (16.7 px of 30 um)",
         T.disc_average(red, 8.33), PX30, None),
        ("the same, told that the map's resolution is 0.5 mm",
         T.disc_average(red, 8.33), PX30, Q_(500.0, "um")),
        ("2-D white noise through the same disc", T.disc_average(white, 8.33), PX30, None),
        ("16 harness scenes, scene.gamma = 0.5, every measurable band fitted",
         ladder, Q_(1.5, "um"), None),
        ("2-D Gaussian field H = 1, 91 x 91 px of 30 um",
         T.grf((91, 91), 1.0, np.random.default_rng(903)), PX30, None),
    ]
    for name, field, dx, res in cases:
        est = estimate_gamma(field, dx, resolution=res)
        lam = est.wavelengths.to("um").magnitude
        pairs = zip(est.contrast[:-1], est.contrast[1:])
        ratios = ", ".join(f"{a / b:.2f}" for a, b in pairs if b > 0)
        verdict = "REFUSED -- " + est.reason if est.refused else "gamma = " + _g(est.fit)
        print(f"- {name}: {verdict}. Band ratios finer/coarser from {lam[0]:g} um up: {ratios}")


def deposited(maps: Path) -> None:
    manifest = json.loads((maps / "maps.json").read_text(encoding="utf-8"))
    dx = Q_(float(manifest["pixel_um"]), "um")
    window = Q_(float(manifest["sliding_window_um"]), "um")
    print(f"\n### The deposited maps ({manifest['source_doi']}, {manifest['workbook']}, sha256 "
          f"{manifest['workbook_sha256'][:12]}...; pixel {manifest['pixel_um']:g} um, sliding "
          f"window {manifest['sliding_window_um']:g} um)\n")
    print("| map | shape | default settings | margin 0.5 (the most bands the map allows) | "
          "with the 0.5 mm window as resolution | contrast at 120 / 240 / 480 um | "
          "ratios finer/coarser |")
    print("|---|---|---|---|---|---|---|")

    def say(e) -> str:
        return "refused: " + e.reason.split(";")[0] if e.refused else f"gamma = {_g(e.fit)}"

    for m in manifest["maps"].values():
        if "response" in m["quantity"]:
            continue                                                  # magnitude images
        a = np.load(maps / m["file"], allow_pickle=False)
        note = ""
        for i, j in zip(*np.nonzero(~np.isfinite(a))):               # the text cell
            a[i, j] = np.nanmean(a[max(i - 1, 0):i + 2, max(j - 1, 0):j + 2])
            note = " (one text cell filled with the mean of its neighbours)"
        loose = estimate_gamma(a, dx, margin=0.5)
        told = estimate_gamma(a, dx, margin=0.5, resolution=window)
        c = loose.contrast
        print(f"| {m['condition']} [{m['unit']}]{note} | {a.shape[0]} x {a.shape[1]} | "
              f"{say(estimate_gamma(a, dx))} | {say(loose)} | {say(told)}; ladder reached: "
              f"{100 * ladder_coverage(told, Q_(1084.0, 'um'), 6)[2]:.0f} % | "
              f"{' / '.join(f'{v:.3g}' for v in c)} | "
              f"{' / '.join(f'{x / y:.2f}' for x, y in zip(c[:-1], c[1:]))} |")


def main(argv: list | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--maps", type=Path, help="directory written by data/external/fetch.py")
    p.add_argument("--maps-only", action="store_true")
    args = p.parse_args(argv)
    if not args.maps_only:
        synthetic()
    if args.maps:
        deposited(args.maps)
    return 0


if __name__ == "__main__":
    sys.exit(main())
