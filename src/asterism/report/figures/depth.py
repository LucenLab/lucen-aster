"""Figures on resolution and depth: the two-way width (E1), what a level costs under the
strength reading (E3, E4, E5), one peel stage by stage, and the ladder on tissue (E18)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ...constants import L_INDEP
from .. import claims
from ..tables import OPERATING_POINTS, _reference_group
from . import style as s

POINT_NAMES = {
    "patch_2mhz_na030": "Patch: 2 MHz, NA 0.30",
    "helmet_2mhz_na085": "Helmet: 2 MHz, NA 0.85",
    "helmet_3mhz_na085": "Helmet: 3 MHz, NA 0.85",
    "helmet_1mhz_na090_deep": "Helmet: 1 MHz, NA 0.90, deep",
}
VARIANTS = (("greedy", "greedy peel", "greedy", s.BLUE), ("refit", "joint refit", "refit", s.ORANGE),
            ("oracle_position", "refit started from the true positions", "refit from truth", s.AQUA))
MEDIA = {"diffuse": ("speckle", s.BLUE), "sheet": ("uniform sheet", s.ORANGE)}


def fig_psf_profiles(results: Path, out: Path) -> Path:
    """E1: the measured two-way width against the paraxial figure at the four operating points."""
    h, m = s.need(results, "E1_psf_metrology")
    fig, axes = s.figure(2, 2, 9.2, 6.4, "The two-way width is 1.7 to 1.9 times the paraxial formula",
                         "Normalised two-way response across the focal line. Shaded: the measured FWHM w. "
                         "Lines: the paraxial FWHM the appendix uses.",
                         s.source(("E1", h)), sharey=True)
    for ax, name in zip(axes.ravel(), OPERATING_POINTS):
        op = m["operating_points"][name]
        z = np.load(Path(results) / h / f"psf_{name}.npz")
        x, p = z["grid_um"], np.abs(z["profile"])
        p = p / p.max()
        w, wp = op["w_2way_um"], op["w_paraxial_um"]
        keep = np.abs(x) <= 3 * w
        ax.axvspan(-w / 2, w / 2, color=s.BLUE, alpha=s.WASH, lw=0)
        ax.plot(x[keep], p[keep], color=s.BLUE)
        for edge in (-wp / 2, wp / 2):
            ax.axvline(edge, color=s.INK_2, lw=0.9)
        ax.set_xlim(-3 * w, 3 * w)
        ax.set_ylim(0, 1.08)
        ax.set_title(f"{POINT_NAMES[name]}: {op['paraxial_discrepancy']:.2f} times", fontsize=9.5)
        ax.annotate(f"measured w: {w:,.0f} µm (shaded)\nparaxial: {wp:,.0f} µm (lines)", (w / 2, 0.97), xytext=(8, 0),
                    textcoords="offset points", ha="left", va="top", fontsize=8, color=s.INK_2, linespacing=1.5)
        s.thousands(ax)
    for ax in axes[-1]:
        ax.set_xlabel("lateral offset (µm)")
    for ax in axes[:, 0]:
        ax.set_ylabel("two-way response (normalised)")
    return s.save(fig, out, "psf_profiles")


def fig_depth_vs_snr(results: Path, out: Path) -> Path:
    """E3: mean depth against the level-0 SNR per γ, with the 6.02 and 12.04 dB-per-level lines."""
    h, m = s.need(results, "E3_depth_vs_snr")
    groups = sorted((g for g in m["groups"] if tuple(g["axes"].get("scene.kinds", ["centroid"])) == ("centroid",)
                     and float(g["axes"].get("calibration.epsilon_cal", 0.0)) == 0.0), key=lambda g: g["gamma"])
    fig, axes = s.figure(1, 1, 8.4, 5.4, "A level of depth costs 6 dB of SNR, not the appendix's 12",
                         "Mean depth reached by a six-level centroid ladder against the SNR of its level-0 source, "
                         "for three contrast decays γ (no calibration error).",
                         s.source(("E3", h)) + "; 24 seeds per point")
    ax = axes[0, 0]
    colours = s.ordinal(len(groups))
    starts = []
    for colour, g in zip(colours, groups):
        rho, ell = np.asarray(g["rho_db"], dtype=float), np.asarray(g["mean_ell"], dtype=float)
        rate = g.get("db_per_level")
        tag = f"{rate:.1f} dB per level" if rate is not None and np.isfinite(rate) and not g.get("inconclusive") \
            else "too few crossings to fit a rate"
        s.line(ax, rho, ell, colour, f"γ = {g['gamma']:g}: {tag}")
        starts.append((rho[0], ell[0], f"γ {g['gamma']:g}"))
    ref = _reference_group(m)
    if ref is not None:
        rho, ell = np.asarray(ref["rho_db"], dtype=float), np.asarray(ref["mean_ell"], dtype=float)
        top = float(max(ell))
        for slope, text in ((6.02, "6.02 dB per level:\nthe contrast step, 20 log₁₀(1/γ)"),
                            (12.04, "12.04 dB per level:\nthe appendix's octave rate")):
            x1 = rho[0] + slope * (top - ell[0])
            ax.plot([rho[0], x1], [ell[0], top], color=s.INK_2, lw=1.0, zorder=2)
            ax.annotate(text, (x1, top), xytext=(0, 9), textcoords="offset points", ha="center", va="bottom",
                        fontsize=8, color=s.INK_2, linespacing=1.3)
    s.ref_h(ax, 6.0, "ceiling: the ladder has six levels", where="left")
    ax.set_xlabel("aggregate SNR of the level-0 source (dB)")
    ax.set_ylabel("mean depth reached (levels)")
    ax.set_ylim(0, 7.2)
    ax.set_yticks(range(7))
    ax.set_xlim(19, 87)
    s.end_labels(ax, starts, left=True)
    s.legend(ax, loc="lower right", title="contrast decay per level")
    return s.save(fig, out, "depth_vs_snr")


def fig_gamma_sensitivity(results: Path, out: Path) -> Path:
    """E4: the instrument floor against γ, with the volume-scaling range of γ shaded."""
    h, m = s.need(results, "E4_gamma_sensitivity")
    groups = sorted(m["groups"], key=lambda g: g["gamma"])
    gam = np.array([g["gamma"] for g in groups])
    rhos = groups[0]["rho_db"]
    band = claims.load_gamma()["range"]
    fig, axes = s.figure(1, 1, 8.4, 5.2, "The discovery floor hangs on γ, which no data yet fix",
                         "Instrument floor w / 2^(mean depth) at the patch point against the contrast decay per level γ, "
                         "at two SNRs (strength reading).",
                         s.source(("E4", h)) + "; 24 seeds per point")
    ax = axes[0, 0]
    ax.axvspan(band["coherent"], band["incoherent"], color=s.INK_2, alpha=0.07, lw=0)
    ax.annotate(f"γ from volume scaling\n({band['coherent']:g}-{band['incoherent']:.3g})", (band["coherent"], 640),
                xytext=(5, 0), textcoords="offset points", ha="left", va="top", fontsize=8, color=s.INK_2)
    colours = s.ordinal(len(rhos))
    ends = []
    for i, (colour, rho) in enumerate(zip(colours, rhos)):
        floor = np.array([g["instrument_floor_um_measured"][i] for g in groups], dtype=float)
        s.line(ax, gam, floor, colour, f"{rho:g} dB")
        ends.append((gam[0], floor[0], f"{rho:g} dB"))
    ax.set_yscale("log")
    ax.set_ylim(10, 700)
    ax.set_yticks([10, 20, 50, 100, 200, 500])
    ax.set_yticks([], minor=True)
    ax.set_yticklabels(["10", "20", "50", "100", "200", "500"])
    ax.set_xlim(gam[0] - 0.10, gam[-1] + 0.03)
    lo = float(L_INDEP[0].to("um").magnitude)
    s.ref_h(ax, lo, f"biological independence scale, {lo:.0f} µm (an input)", where="right")
    exhausted = min(float(g["instrument_floor_um_measured"][-1]) for g in groups)
    s.ref_h(ax, exhausted, "ladder exhausted: the floor is only bounded below this line", where="right", above=False)
    s.dots(ax, [0.5], [41.0], s.INK, hollow=True)
    s.label_end(ax, 0.5, 41.0, "appendix: 41 µm at γ = 0.5, 48.3 dB")
    ax.set_xlabel("contrast decay per level, γ")
    ax.set_ylabel("instrument floor (µm, log scale)")
    s.end_labels(ax, ends, left=True)
    s.legend(ax, loc="center right", title="aggregate SNR")
    return s.save(fig, out, "gamma_sensitivity")


def fig_algorithm_variants(results: Path, out: Path) -> Path:
    """E5: greedy against refit against refit-from-truth, depth and false features."""
    h, m = s.need(results, "E5_algorithm_variants")
    sizes = sorted({int(g["axes"].get("array.n_elements", 128)) for g in m["groups"]})
    rows = (("ell_mean", "mean depth reached (levels)"), ("false_features_per_seed", "false features per seed"))
    fig, axes = s.figure(len(rows), len(sizes), 4.6 * len(sizes) + 1.4, 6.6,
                         "The joint refit removes the greedy peel's false features",
                         "Six-level centroid ladders, split guard on. At 128 elements every peel reaches all six "
                         "levels, so there is no depth for the refit to add.",
                         s.source(("E5", h)) + "; 24 seeds per point", sharex=True, sharey="row")
    for j, n in enumerate(sizes):
        gs = [g for g in m["groups"] if int(g["axes"].get("array.n_elements", 128)) == n]
        guarded = [g for g in gs if g["axes"].get("estimator.split_guard", False)] or gs
        guarded.sort(key=lambda g: float(g["axes"]["noise.rho_agg_db"]))
        rho = np.array([float(g["axes"]["noise.rho_agg_db"]) for g in guarded])
        for i, (k, ylabel) in enumerate(rows):
            ax = axes[i, j]
            ends = []
            for variant, name, short, colour in VARIANTS:
                y = np.array([g["variants"].get(variant, {}).get(k, np.nan) for g in guarded], dtype=float)
                if np.isfinite(y).any():
                    s.line(ax, rho, y, colour, name)
                    ends.append((rho[-1], y[-1], short))
            ax.set_ylim((4.0, 6.25) if k == "ell_mean" else (0, 6.2))
            if i == 0:
                ax.set_title(f"{n} elements")
            if i == len(rows) - 1:
                ax.set_xlabel("aggregate SNR of the level-0 source (dB)")
            if j == 0:
                ax.set_ylabel(ylabel)
            if j == len(sizes) - 1:
                _merged_end_labels(ax, ends)
    s.legend(axes[0, 0], loc="lower right")
    return s.save(fig, out, "algorithm_variants")


def _merged_end_labels(ax, ends):
    """End labels where series that finish on exactly the same value share one label."""
    span = np.diff(ax.get_ylim())[0]
    merged = []
    for x, y, text in sorted(ends, key=lambda t: t[1]):
        if merged and abs(y - merged[-1][1]) < 0.005 * span:
            merged[-1] = (merged[-1][0], merged[-1][1], merged[-1][2] + [text])
        else:
            merged.append((x, y, [text]))
    named = [(x, y, "all three" if len(t) == len(VARIANTS) else " and ".join(t)) for x, y, t in merged]
    s.end_labels(ax, named, min_gap=0.12)


def fig_one_peel_anatomy(results: Path, out: Path) -> Path:
    """One peel, stage by stage: the evidence map before and after each subtraction.

    Simulated here, not read from ``results``: a three-level centroid ladder (12, 6, 3 nm) at
    72 dB on the patch operating point, peeled one feature at a time through one projector."""
    from ...estimator import detect
    from ...estimator.peel import PeelConfig, peel
    from ...estimator.whiten import build_whitener
    from ...forward.clutter import sample_field
    from ...forward.noise import sample, sigma_for_rho_agg
    from ...forward.operator import Operator
    from ...forward.primitives import Centroid, position
    from ...forward.skull import sample_screen
    from ...geometry.array import random_sparse
    from ...geometry.na import aperture_from_na, k_max, wavelength
    from ...units import Q_

    lam, z, na, n = wavelength(Q_(2.0, "MHz")), Q_(40.0, "mm"), 0.30, 128
    ap = random_sparse(n, aperture_from_na(na, z), np.random.default_rng(0))
    screen = sample_screen(1, n, n, 0.3, np.random.default_rng(1))
    op = Operator(ap, ap, lam, z, Q_([-30.0, 30.0], "mm")).with_gains(screen.gain_tx[0], screen.gain_rx[0])
    k_c = Q_(0.18, "cycle_per_mm")
    W = build_whitener(op, k_c, k_max(lam, na))
    grid = Q_(op.grid, "um")
    w = Q_(1084.0, "um")                                       # E1, on-axis, this layout
    prims = [Centroid(Q_(-12000.0, "um"), 12.0 + 0j, 0), Centroid(Q_(3000.0, "um"), 6.0j, 1),
             Centroid(Q_(15000.0, "um"), -3.0 + 0j, 2)]
    rng = np.random.default_rng(5)
    Y0 = op.K(prims[0])
    u0 = W.apply_model(op.K(op.unit_amplitude(prims[0]))).reshape(-1)
    sigma = sigma_for_rho_agg(u0 / np.linalg.norm(u0), Y0, 72.0)
    clutter = op.response(sample_field(grid, k_c, Q_(8.0, "nm"), rng).magnitude[0])
    Y = sum(op.K(p) for p in prims) + clutter + sample(Y0.shape, sigma, rng)
    cfg = PeelConfig(gate_z_db=14.0, ell_max=6, split_guard=False, kinds=("centroid",))
    tr = peel(Y, op, W, grid, sigma, w, cfg)

    r = W.apply(Y)
    stages = [("The whitened data: three sources, 12, 6 and 3 nm", r)]
    for i, f in enumerate(tr.fits):
        r = r - W.apply_model(op.K(f.theta))
        stages.append((f"After subtracting feature {i + 1}", r))
    x_mm = np.asarray(op.grid) / 1000.0
    truth_mm = [float(position(p).to("mm").magnitude) for p in prims]
    stop = tr.stop_reason.split(":")[0]
    fig, axes = s.figure(len(stages), 1, 8.6, 1.55 * len(stages) + 1.5,
                         "One peel, stage by stage: each subtraction removes one source and leaves the rest",
                         f"Evidence map across the focal line at 72 dB on the patch point, greedy peel. What stays above the "
                         f"14 dB gate at the end are\nresidues of sources already fitted, and the peel stops on them "
                         f"('{stop}'): the ceiling of a greedy peel, which the joint refit removes.",
                         "Simulated when the figure is drawn (layout seed 0, scene seed 5); not read from results/",
                         sharex=True, sharey=True)
    axes = axes[:, 0]
    for i, (ax, (title, res)) in enumerate(zip(axes, stages)):
        ev = detect.evidence_map(res, op, W, grid, sigma, "centroid").values
        ax.plot(x_mm, 20 * np.log10(np.maximum(ev, 1e-3)), color=s.BLUE, lw=1.4)
        ax.axhline(cfg.gate_z_db, color=s.INK_2, lw=1.0)
        for t in truth_mm:
            ax.axvline(t, color=s.MUTED, lw=0.8, ymin=0.90, ymax=1.0)
        note = ""
        if 0 < i <= len(tr.fits):
            f = tr.fits[i - 1]
            got = float(position(f.theta).to("mm").magnitude)
            err = 1000.0 * (got - min(truth_mm, key=lambda t: abs(t - got)))
            note = f": located {s.num(err, '+.1f')} µm from the truth"
        ax.set_title(title + note, fontsize=9, fontweight="normal")
        ax.set_ylim(-10, 82)
        ax.set_ylabel("evidence (dB)")
    axes[0].annotate("gate, 14 dB", (x_mm[0], cfg.gate_z_db), xytext=(2, 3), textcoords="offset points",
                     color=s.INK_2, fontsize=8)
    axes[0].annotate("ticks: true positions", (truth_mm[0], 80), xytext=(5, -2), textcoords="offset points",
                     color=s.INK_2, fontsize=8, va="top")
    axes[-1].set_xlabel("lateral position (mm)")
    return s.save(fig, out, "one_peel_anatomy")


def fig_tissue_ladder(results: Path, out: Path) -> Path:
    """E18: what a level costs on speckle and on a sheet, which levels clear the gate, and the
    false features that grow with the SNR (tissue reading)."""
    h, m = s.need(results, "E18_tissue_ladder")
    cells = m["cells"]

    def cell(medium, null, rho):
        return next(c for c in cells if c["axes"]["tissue.medium"] == medium and c["axes"]["tissue.clutter_null"] == null
                    and abs(float(c["axes"]["noise.rho_agg_db"]) - rho) < 0.05)

    rhos = sorted({float(c["axes"]["noise.rho_agg_db"]) for c in cells})
    pred = m.get("predictions", {})
    fig, axes = s.figure(1, 3, 13.2, 4.9,
                         "On speckle a level costs 8.6 dB, and three of six levels clear the gate at the appendix's SNR",
                         "Six patches of a medium of scatterers; level ℓ is w / 2^ℓ wide and 12 nm × 0.5^ℓ high "
                         "(tissue reading). The null is the one built from the known scatterers unless marked learned.",
                         s.source(("E18", h)) + "; 24 seeds per cell")
    a, b, c = axes[0]
    levels = np.arange(len(cell("diffuse", "known", 48.3)["raw_rms_db"]))
    for medium, key_ in (("diffuse", "speckle_raw_db_per_level"), ("sheet", "sheet_raw_db_per_level_from_level_2")):
        name, colour = MEDIA[medium]
        amp = np.asarray(cell(medium, "known", 48.3)["raw_rms_db"], dtype=float)
        p = pred.get(key_, {})
        rate = f": {p['value']:.1f} dB per level" if p else ""
        rate += " from level 2" if medium == "sheet" and p else ""
        s.line(a, levels, amp - amp[0], colour, name + rate)
    for slope, text in ((6.02, "6.02 dB per level\n(strength reading)"), (12.04, "12.04 dB per level\n(appendix)")):
        a.plot(levels, -slope * levels, color=s.INK_2, lw=1.0, zorder=2)
        a.annotate(text, (levels[-1], -slope * levels[-1]), xytext=(6, 0), textcoords="offset points", va="center",
                   ha="left", fontsize=8, color=s.INK_2, annotation_clip=False)
    a.set_title("Amplitude of each level's patch, before the null")
    a.set_xlabel("level ℓ")
    a.set_ylabel("rms amplitude relative to level 0 (dB)")
    a.set_xticks(levels)
    a.set_ylim(-64, 4)
    s.legend(a, loc="lower left")

    colours = s.ordinal(len(rhos))
    ends = []
    for colour, rho in zip(colours, rhos):
        frac = np.asarray(cell("diffuse", "learned", rho)["located_fraction"], dtype=float)
        s.line(b, levels, frac, colour, f"{rho:g} dB")
        if frac[-1] > 0.05:
            ends.append((levels[-1], frac[-1], f"{rho:g} dB"))
    s.ref_h(b, 0.5, "located in half the seeds", where="left", above=True)
    b.set_title("Share of seeds in which each level is located")
    b.set_xlabel("level ℓ")
    b.set_ylabel("located fraction (speckle, learned null)")
    b.set_xticks(levels)
    b.set_ylim(-0.02, 1.04)
    b.set_xlim(-0.2, 5.2)
    s.end_labels(b, ends, min_gap=0.08)
    s.legend(b, loc="lower left", title="aggregate SNR")

    for medium, null, colour, name in (("diffuse", "known", s.BLUE, "speckle"), ("diffuse", "learned", s.AQUA,
                                                                                    "speckle, learned null"),
                                       ("sheet", "known", s.ORANGE, "uniform sheet")):
        y = [cell(medium, null, r)["false_features_per_seed"] for r in rhos]
        s.line(c, rhos, y, colour, name)
    c.set_title("False features per seed")
    c.set_xlabel("aggregate SNR (dB)")
    c.set_ylabel("false features per seed")
    c.set_ylim(0, 9)
    s.legend(c, loc="upper left")
    return s.save(fig, out, "tissue_ladder")
