"""The wave solver's validation numbers, at the test sizes and at the operating point.
Prints markdown; docs/design/fullwave_design.md records the output and what it means.

    python experiments/probes/fullwave_checks.py            # everything (a few minutes, 2 GB)
    python experiments/probes/fullwave_checks.py --small    # the test-size checks only

The measuring functions are the ones tests/test_helmholtz.py asserts on, so a number printed
here is the number a test saw. The operating-point checks are too large for the test suite:
reciprocity and the Green's function on the 70 x 45 mm grid, and the flat-slab control of E13
against a ray estimate that owes nothing to the solver.
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import test_helmholtz as th                                             # noqa: E402
from asterism.fullwave import helmholtz as hz                           # noqa: E402
from asterism.units import Q_                                           # noqa: E402
from experiments import fullwave_seed as fs                             # noqa: E402
from experiments.registry import resolve_config                         # noqa: E402

CONFIG = ROOT / "configs" / "experiments" / "E13_fullwave_screen.yaml"


def row(*cells) -> None:
    print("| " + " | ".join(str(c) for c in cells) + " |")


def small() -> None:
    print("### Test-size checks (tests/test_helmholtz.py)\n")
    row("check", "measured", "tolerance", "verdict")
    row("---", "---", "---", "---")
    for label, kw in (("nine-point", {}), ("five-point", {"stencil": "five_point"}), ("periodic in x", {"periodic_x": True})):
        m = th.measure_reciprocity(**kw)
        worst = max(m.values())
        row(f"reciprocity, {label}: monopole / obliquity", f"{m['monopole']:.1e} / {m['obliquity']:.1e}",
            f"{th.RECIPROCITY_TOL:g}", "pass" if worst <= th.RECIPROCITY_TOL else "FAIL")
    for st in ("nine_point", "five_point"):
        worst = hz.phase_velocity_error(th.KH, st)
        bar = th.PHASE_VELOCITY_BAR if st == "nine_point" else float("nan")
        row(f"phase-velocity error, {st}, worst direction (dispersion relation)", f"{worst:.3e}",
            f"{bar:g}" if st == "nine_point" else "none (comparison)", "pass" if st != "nine_point" or worst < bar else "FAIL")
        for direction in ("axis", "diagonal"):
            measured, predicted = th.measure_phase_velocity(st, direction)
            row(f"phase-velocity error, {st}, {direction}: solver / dispersion relation", f"{measured:+.3e} / {predicted:+.3e}",
                f"agree to {th.WAVENUMBER_TOL:g}", "pass" if abs(measured - predicted) <= th.WAVENUMBER_TOL else "FAIL")
    g = th.measure_greens(th.homogeneous(300, 300), np.array([5000.0, 3000.0]), 300, 300)
    greens_rows(g)
    for name in th.SLABS:
        coarse, fine = th.slab_error(name, 1), th.slab_error(name, 2)
        row(f"slab transmission, {name}: 100 um / 50 um", f"{coarse:.4f} / {fine:.4f}", f"{th.SLAB_TOL:g}",
            ("pass" if coarse <= th.SLAB_TOL else "FAIL at 100 um") + (", pass at 50 um" if fine <= th.SLAB_TOL else ", FAIL at 50 um"))
    for obliquity in (False, True):
        e = th.measure_born(obliquity)
        row(f"explicit inclusion against the Born product ({'obliquity' if obliquity else 'monopole'} elements)", f"{e:.2e}",
            f"{th.BORN_TOL:g}", "pass" if e <= th.BORN_TOL else "FAIL")


def greens_rows(g: dict) -> None:
    row(f"Green's function against Hankel, plain: largest error (k r up to {g['kr_max']:.0f})", f"{g['plain_max']:.3f}",
        "9.5e-4 k r + 5e-3", "pass" if g["plain_excess_max"] <= th.AMPLITUDE_TOL else "FAIL")
    row("the same, excess over 9.5e-4 k r", f"{g['plain_excess_max']:.2e}", f"{th.AMPLITUDE_TOL:g}",
        "pass" if g["plain_excess_max"] <= th.AMPLITUDE_TOL else "FAIL")
    for key, label, tol in (("corrected_on_node", "stencil's wavenumber, points on nodes", th.AMPLITUDE_TOL),
                            ("corrected_off_node", "stencil's wavenumber, points off nodes", th.OFF_NODE_TOL),
                            ("corrected_source_off_node", "stencil's wavenumber, source off its node", th.OFF_NODE_TOL),
                            ("corrected_obliquity", "obliquity source against -(1/4) H1 cos(theta)", th.OBLIQUITY_TOL),
                            ("obliquity_over_monopole_cosine_far", "obliquity source over monopole * cos(theta), beyond 15 mm", th.OBLIQUITY_TOL)):
        row(f"Green's function, {label}", f"{g[key]:.2e}", f"{tol:g}", "pass" if g[key] <= tol else "FAIL")


def operating_point() -> None:
    cfg = resolve_config(CONFIG)
    cfg = {k: v for k, v in cfg.items() if k != "sweep"}
    geom = fs.geometry(cfg)
    print("\n### Operating-point checks (700 x 450 nodes at 100 um, 2 MHz)\n")
    row("check", "measured", "tolerance", "verdict")
    row("---", "---", "---", "---")

    # reciprocity through a layered skull: elements -> ROI points against ROI points -> elements (monopoles)
    med = fs.medium(cfg, geom, 1000)
    fact = hz.factorise(med.c, med.rho, med.alpha, Q_(geom.h_um, "um"), geom.frequency, pml_cells=20,
                        origin=Q_([geom.x_um[0], geom.z_um[0]], "um"))
    a, b = geom.elements[::16], geom.roi[::75]
    G_ab, G_ba = hz.greens(fact, a, b), hz.greens(fact, b, a)
    e = float(np.abs(G_ab - G_ba.T).max() / np.abs(G_ab).max())
    row("reciprocity through a 4 mm layered skull, 8 elements x 8 ROI points", f"{e:.1e}", f"{th.RECIPROCITY_TOL:g}",
        "pass" if e <= th.RECIPROCITY_TOL else "FAIL")
    row("unknowns, non-zeros of L + U", f"{fact.n_unknowns}, {(fact.lu.L.nnz + fact.lu.U.nnz) / 1e6:.0f} M", "-", "-")
    del fact

    # the homogeneous Green's function over the whole grid, source at the middle of the array row
    g = th.measure_greens(th.homogeneous(700, 450), np.array([35000.0, 2500.0]), 700, 450)
    greens_rows(g)

    # the flat-slab control against a ray estimate: a plate of index n = c_bone / c_fluid makes the source
    # look deeper, D_eff = D + t (n - 1) (paraxial), so moving the source by dx tilts the true wavefront by
    # k dx X / D_eff where the free-space model has k dx X / D; eps = sqrt(2) * rms phase error over elements
    print("\n### The flat-slab control against the ray estimate (centred patch, free-space reference)\n")
    row("slab", "eps_K at 1 mm, solver", "ray estimate", "ratio", "eps_K at 1 mm, position fitted")
    row("---", "---", "---", "---", "---")
    k = 2.0 * np.pi * float(geom.frequency.to("Hz").magnitude) / float(cfg["acoustics"]["sound_speed_m_s"]) * 1e-3    # rad per mm
    n = float(cfg["fullwave"]["skull"]["cortical"]["c_m_s"]) / float(cfg["acoustics"]["sound_speed_m_s"])
    depth = geom.depth_um / 1000.0
    x_rms = float(np.sqrt(np.mean((geom.element_x_um / 1000.0) ** 2)))
    for thickness in (2.5, 4.0, 6.5):
        cc = copy.deepcopy(cfg)
        cc["fullwave"]["skull"].update({"kind": "slab", "thickness_mm": thickness})
        rec, _ = fs.run_seed(cc, 0)
        i = rec["patch_mm"].index(1.0)
        estimate = np.sqrt(2.0) * k * x_rms * (1.0 / depth - 1.0 / (depth + thickness * (n - 1.0))) * 1.0 / 4.0
        row(f"{thickness:g} mm", f"{rec['eps_centred'][i]:.4f}", f"{estimate:.4f}", f"{rec['eps_centred'][i] / estimate:.2f}",
            f"{rec['eps_centred_registered'][i]:.2e}")


if __name__ == "__main__":
    small()
    if "--small" not in sys.argv:
        operating_point()
