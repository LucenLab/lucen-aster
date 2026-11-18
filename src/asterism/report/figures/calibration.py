"""Figures on calibration and the skull: the chain on one acquisition (E10), how far one
per-element screen holds through a wave-simulated skull (E13), and how many calibration
unknowns a skull needs (E22)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from . import style as s

RECIPES = (("none", "pilot alone", s.BLUE), ("leak2", "pilot + two leak-projection steps", s.ORANGE),
           ("selfcal", "pilot + self-calibration + one leak step", s.AQUA))
CONDITIONS = ((0, 1, "one screen,\none pilot"), (0, 5, "one screen,\nfive pilots"),
              (2, 1, "screen that varies,\none pilot"), (2, 5, "screen that varies,\nfive pilots"))
SKULLS = (("layered", "rough skull", s.BLUE), ("smooth", "smooth skull", s.ORANGE), ("slab", "flat slab", s.AQUA))
SPLINE_PATH = (("M1", "one\nscreen"), ("M3_10mm", "10 mm\nknots"), ("M3_5mm", "5 mm"), ("M3_2mm", "2 mm"),
               ("M3_1mm", "1 mm"), ("M3_0.5mm", "0.5 mm"), ("M5", "full\ntable"))


def fig_calibration_chain(results: Path, out: Path) -> Path:
    """E10: pilots, screen, null and peel on one acquisition, per recipe, against the true screen."""
    h, m = s.need(results, "E10_calibrated_ladder")
    T = 600

    def cell(arm, recipe, modes, pilots):
        return next(c for c in m["cells"] if c["axes"]["calibration.arm"] == arm and c["axes"]["calibration.recipe"] == recipe
                    and int(c["axes"]["skull.spatial_modes"]) == modes and int(c["axes"]["calibration.n_pilot_patches"]) == pilots
                    and int(c["axes"]["noise.integration_s"]) == T)

    fig, axes = s.figure(1, 2, 11.6, 4.9,
                         "Calibration recovers the ladder only while one gain per element describes the skull",
                         "One 600 s acquisition at 48.3 dB: the screen solved from pilot blocks, then the null and the peel, "
                         "per recipe. Rings: the true screen given to the estimator.",
                         s.source(("E10", h)) + "; 16 seeds per cell")
    xs = np.arange(len(CONDITIONS))
    for ax, k, ylabel, top in ((axes[0, 0], "ell_realised_mean", "mean depth reached (levels)", 6.4),
                               (axes[0, 1], "false_features_per_seed", "false features per seed", 13.0)):
        for (modes, pilots, _), x in zip(CONDITIONS, xs):
            ref = cell("oracle", "none", modes, pilots)[k]
            s.dots(ax, [x + 1.5 * 0.17], [ref], s.INK, hollow=True, size=8)
            for j, (recipe, _, colour) in enumerate(RECIPES):
                s.dots(ax, [x + (j - 1.5) * 0.17], [cell("pilot", recipe, modes, pilots)[k]], colour)
        ax.set_xticks(xs)
        ax.set_xticklabels([c[2] for c in CONDITIONS], fontsize=8.5)
        ax.set_xlim(-0.5, len(CONDITIONS) - 0.5)
        ax.set_ylim(-0.3, top)
        ax.set_ylabel(ylabel)
        ax.grid(axis="x", visible=False)
        ax.axvline(1.5, color=s.GRID, lw=0.9)
    axes[0, 0].set_title("Depth")
    axes[0, 1].set_title("False features per seed")
    s.legend(axes[0, 0], loc="center left", bbox_to_anchor=(0.0, 0.42),
             handles=[s.key(c, line=False) for _, _, c in RECIPES] + [s.key(s.SURFACE, line=False)],
             labels=[n for _, n, _ in RECIPES] + ["true screen"], title="recipe")
    leg = axes[0, 0].get_legend()
    leg.legend_handles[-1].set_markeredgecolor(s.INK)
    return s.save(fig, out, "calibration_chain")


def fig_skull_screen(results: Path, out: Path) -> Path:
    """E13: the error of one per-element screen fitted over a patch, against the patch size."""
    h, m = s.need(results, "E13_fullwave_screen")
    lo_bar, hi_bar = m.get("bars", [0.0019, 0.02])
    kinds = (("layered", "Rough skull"), ("smooth", "Smooth skull"), ("slab", "Flat slab"))
    fig, axes = s.figure(1, 3, 12.6, 4.8,
                         "One gain per element holds through a rough skull over a quarter of a millimetre",
                         "Error of one complex gain per element fitted over a patch of the field, from a 2-D wave "
                         "simulation through three skulls; the two-way width is 1.08 mm.",
                         s.source(("E13", h)) + "; 8 seeds per skull, 95 % intervals", sharey=True)
    for ax, (kind, title) in zip(axes[0], kinds):
        gs = sorted((g for g in m["groups"] if g["kind"] == kind), key=lambda g: g["thickness_mm"])
        colours = s.ordinal(len(gs))
        for colour, g in zip(colours, gs):
            p = np.asarray(g["patch_mm"], dtype=float)
            e = np.asarray(g["eps_centred"]["mean"], dtype=float)
            ci = np.asarray(g["eps_centred"]["ci95"], dtype=float)
            ax.fill_between(p, ci[:, 0], ci[:, 1], color=colour, alpha=0.12, lw=0)
            s.line(ax, p, e, colour, f"{g['thickness_mm']:g} mm", marker=None)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(0.18, 12)
        ax.set_ylim(1e-3, 2.0)
        s.ref_h(ax, hi_bar, f"{hi_bar:g}: what the pilot loop delivers", where="right")
        s.ref_h(ax, lo_bar, f"{lo_bar:g}: C.3.3's requirement", where="right")
        s.ref_v(ax, 1.08, "w = 1.08 mm", where="bottom")
        ax.set_title(title)
        ax.set_xlabel("patch size (mm, log scale)")
        s.plain_log_ticks(ax, "x", [0.2, 0.5, 1, 2, 5, 10])
        s.plain_log_ticks(ax, "y", [0.001, 0.01, 0.1, 1])
    axes[0, 0].set_ylabel("screen error (log scale)")
    s.legend(axes[0, 0], loc="upper left", title="skull thickness")
    return s.save(fig, out, "skull_screen")


def fig_skull_unknowns(results: Path, out: Path) -> Path:
    """E22: false features against the number of calibration unknowns the estimator is given."""
    h, m = s.need(results, "E22_fullwave_estimator")
    cells = [c for c in m["cells"] if c["null"] == "truth"]
    rhos = sorted({float(c["rho_agg_db"]) for c in cells})

    def get(kind, model, rho):
        return next((c for c in cells if c["kind"] == kind and c["model"] == model and abs(float(c["rho_agg_db"]) - rho) < 0.05),
                    None)

    unknowns = {mod: get("layered", mod, rhos[0])["n_model_unknowns"] for mod, _ in SPLINE_PATH}
    plate_n = get("layered", "M2", rhos[0])["n_model_unknowns"]
    fig, axes = s.figure(1, len(rhos), 13.4, 5.0,
                         "A rough skull needs thousands of calibration unknowns",
                         "False features per seed on a four-level ladder peeled from wave-simulated data through a 4 mm "
                         "skull, against the calibration model the estimator is given (data-given null).",
                         s.source(("E22", h)) + "; 16 seeds per cell. Models ordered by their number of unknowns; "
                         "the splines are one per element, knots every 10 to 0.5 mm", sharey=True)
    ticks = [f"screen on\nthe plate\n{plate_n:,}"] + [f"{lab}\n{unknowns[mod]:,}" for mod, lab in SPLINE_PATH]
    x = np.arange(1, len(SPLINE_PATH) + 1)
    for ax, rho in zip(axes[0], rhos):
        for kind, name, colour in SKULLS:
            y = [get(kind, mod, rho)["false_features_per_seed"] for mod, _ in SPLINE_PATH]
            s.line(ax, x, y, colour, name)
            s.dots(ax, [0], [get(kind, "M2", rho)["false_features_per_seed"]], colour, hollow=True, size=8)
        ax.axvline(0.5, color=s.GRID, lw=0.9)
        ax.set_xticks(np.arange(0, len(SPLINE_PATH) + 1))
        ax.set_xticklabels(ticks, fontsize=7.5)
        ax.set_xlim(-0.5, len(SPLINE_PATH) + 0.4)
        ax.set_ylim(-0.3, 8.6)
        ax.grid(axis="x", visible=False)
        ax.set_title(f"{rho:g} dB")
        ax.set_xlabel("calibration model and its unknowns")
    axes[0, 0].set_ylabel("false features per seed")
    s.legend(axes[0, -1], loc="upper right")
    return s.save(fig, out, "skull_unknowns")
