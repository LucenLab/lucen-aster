"""Publication figures, one function per figure, each from a results directory.

Each function takes the results root and an output directory and returns the PNG it wrote.
Runs are found the way the tables find them (:func:`tables.pick`); a figure whose run does
not exist raises ``FileNotFoundError`` rather than drawing an empty frame.

House style (static, light surface): one y-axis per panel; categorical hues in a fixed
order that follows the entity (a variant keeps its colour in every panel); 2 px lines with
ringed markers; a legend whenever there are two or more series plus a direct label at each
line's end; reference lines and all text in ink, never in a series colour; hairline solid
grid. The four hues are the first four slots of a palette checked for colour-vision-
deficiency separation on this surface; the third and fourth are below 3:1 contrast against
it, which is why every series is also labelled directly.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..constants import L_INDEP
from . import claims
from .tables import OPERATING_POINTS, _reference_group, pick

SURFACE, INK, INK_2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e0"
SERIES = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100")
VARIANTS = ("greedy", "refit", "oracle_position")            # fixed order: the colour follows the variant


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": GRID, "axes.labelcolor": INK_2, "text.color": INK, "axes.titlecolor": INK,
        "xtick.color": INK_2, "ytick.color": INK_2, "xtick.labelcolor": INK_2, "ytick.labelcolor": INK_2,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "grid.linestyle": "-",
        "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
        "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "legend.frameon": False, "legend.fontsize": 8.5, "lines.linewidth": 2.0, "lines.solid_capstyle": "round",
        "figure.dpi": 100, "savefig.dpi": 200,
    })
    return plt


def _line(ax, x, y, colour, label):
    ax.plot(x, y, color=colour, label=label, marker="o", markersize=6.5, markeredgecolor=SURFACE, markeredgewidth=1.5,
            clip_on=False, zorder=3)


def _end_labels(ax, items, left: bool = False) -> None:
    """Direct labels at line ends (or starts, ``left``), nudged apart vertically so they do
    not collide; series that end on the same value share one label. ``items`` = [(x, y, text)]
    in data coordinates."""
    if not items:
        return
    lo, hi = ax.get_ylim()
    log = ax.get_yscale() == "log"
    f = (lambda v: np.log10(v)) if log else (lambda v: v)
    span = f(hi) - f(lo)
    merged = []
    for x, y, text in sorted(items, key=lambda t: f(t[1])):
        if merged and abs(f(y) - f(merged[-1][1])) < 0.004 * span:
            merged[-1] = (merged[-1][0], merged[-1][1], merged[-1][2] + " = " + text)
        else:
            merged.append((x, y, text))
    placed = []
    for x, y, text in merged:
        fy = f(y)
        if placed and fy - placed[-1] < 0.055 * span:
            fy = placed[-1] + 0.055 * span
        placed.append(fy)
        ax.annotate(text, (x, 10**fy if log else fy), xytext=(-7 if left else 7, 0), textcoords="offset points", va="center",
                    ha="right" if left else "left", color=INK_2, fontsize=8.5, annotation_clip=False)


def _save(fig, out: Path, name: str) -> Path:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{name}.png"
    fig.savefig(path, bbox_inches="tight")
    import matplotlib.pyplot as plt

    plt.close(fig)
    return path


def _need(results: Path, name: str) -> tuple:
    run = pick(results, name)
    if run is None:
        raise FileNotFoundError(f"no {name} run under {results}")
    return run


def fig_psf_profiles(results: Path, out: Path) -> Path:
    """E1: two-way profiles at the four operating points, measured w vs paraxial."""
    plt = _plt()
    h, m = _need(results, "E1_psf_metrology")
    fig, axes = plt.subplots(2, 2, figsize=(9.0, 5.6), sharey=True)
    for ax, name in zip(axes.ravel(), OPERATING_POINTS):
        op = m["operating_points"][name]
        z = np.load(Path(results) / h / f"psf_{name}.npz")
        x, p = z["grid_um"], np.abs(z["profile"])
        p = p / p.max()
        w, wp = op["w_2way_um"], op["w_paraxial_um"]
        keep = np.abs(x) <= 3 * w
        ax.axvspan(-w / 2, w / 2, color=SERIES[0], alpha=0.10, lw=0)
        ax.plot(x[keep], p[keep], color=SERIES[0])
        for edge in (-wp / 2, wp / 2):
            ax.axvline(edge, color=INK_2, lw=0.8)
        ax.set_xlim(-3 * w, 3 * w)
        ax.set_ylim(0, 1.05)
        ax.set_title(name.replace("_", " "))
        ax.text(0.98, 0.60, f"measured w {w:.0f} um (shaded)\nparaxial {wp:.0f} um (lines)\nratio {op['paraxial_discrepancy']:.2f}",
                transform=ax.transAxes, ha="right", va="top", color=INK_2, fontsize=8.5)
    for ax in axes[-1]:
        ax.set_xlabel("lateral offset (um)")
    for ax in axes[:, 0]:
        ax.set_ylabel("two-way response (normalised)")
    fig.suptitle(f"Measured two-way width against the paraxial figure, four operating points (E1 {h})",
                 x=0.01, ha="left", fontsize=11, fontweight="bold")
    fig.tight_layout()
    return _save(fig, out, "psf_profiles")


def fig_depth_vs_snr(results: Path, out: Path) -> Path:
    """E3: ell_realised vs rho_agg per gamma, with the 12.04 and 6.02 dB/octave lines."""
    plt = _plt()
    h, m = _need(results, "E3_depth_vs_snr")
    groups = sorted((g for g in m["groups"] if tuple(g["axes"].get("scene.kinds", ["centroid"])) == ("centroid",)
                     and float(g["axes"].get("calibration.epsilon_cal", 0.0)) == 0.0), key=lambda g: g["gamma"])
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    ends = []
    for colour, g in zip(SERIES, groups):
        rho, ell = np.asarray(g["rho_db"], dtype=float), np.asarray(g["mean_ell"], dtype=float)
        _line(ax, rho, ell, colour, f"gamma {g['gamma']:g}")
        ends.append((rho[-1], ell[-1], f"gamma {g['gamma']:g}"))
    ref = _reference_group(m)
    if ref is not None:
        rho, ell = np.asarray(ref["rho_db"], dtype=float), np.asarray(ref["mean_ell"], dtype=float)
        top = float(max(ell))
        for slope in (12.04, 6.02):
            # from the first gamma 0.5 point up to the ceiling
            ax.plot([rho[0], rho[0] + slope * (top - ell[0])], [ell[0], top], color=INK_2, lw=1.0, zorder=2)
        note = ("thin lines, from the first gamma 0.5 point:", "6.02 dB per level (steeper) and",
                "12.04 dB per level (the appendix at gamma 0.5)")
        ax.text(0.02, 0.04, chr(10).join(note), transform=ax.transAxes, color=INK_2, fontsize=8.5, va="bottom")
    ax.set_xlabel("aggregate SNR of the level-0 primitive, rho_agg (dB)")
    ax.set_ylabel("mean depth reached (levels)")
    ax.set_ylim(0, 6.6)
    ax.set_title(f"Depth against SNR, centroid ladders, eps_cal 0 (E3 {h})")
    _end_labels(ax, ends)
    ax.legend(loc="lower right", title="contrast decay per level")
    fig.tight_layout()
    return _save(fig, out, "depth_vs_snr")


def fig_gamma_sensitivity(results: Path, out: Path) -> Path:
    """E4: instrument floor vs gamma with the volume-scaling band shaded."""
    plt = _plt()
    h, m = _need(results, "E4_gamma_sensitivity")
    groups = sorted(m["groups"], key=lambda g: g["gamma"])
    gam = np.array([g["gamma"] for g in groups])
    rhos = groups[0]["rho_db"]
    band = claims.load_gamma()["range"]
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    ax.axvspan(band["coherent"], band["incoherent"], color=INK_2, alpha=0.08, lw=0)
    ends = []
    for i, (colour, rho) in enumerate(zip(SERIES, rhos)):
        floor = np.array([g["instrument_floor_um_measured"][i] for g in groups], dtype=float)
        _line(ax, gam, floor, colour, f"{rho:g} dB")
        ends.append((gam[0], floor[0], f"{rho:g} dB"))
    ax.set_yscale("log")
    ax.set_ylim(12, 700)
    ax.set_yticks([20, 50, 100, 200, 500])
    ax.set_yticks([], minor=True)
    ax.set_yticklabels(["20", "50", "100", "200", "500"])
    ax.set_xlim(gam[0] - 0.09, gam[-1] + 0.03)
    lo = float(L_INDEP[0].to("um").magnitude)
    ax.axhline(lo, color=INK_2, lw=1.0)
    ax.annotate(f"biological independence from {lo:.0f} um (an input, not measured)", (gam[-1], lo), xytext=(0, 4),
                textcoords="offset points", color=INK_2, fontsize=8.5, ha="right")
    ax.annotate("volume-scaling range of gamma", (band["coherent"], ax.get_ylim()[0]), xytext=(3, 5),
                textcoords="offset points", color=INK_2, fontsize=8.5)
    ax.set_xlabel("contrast decay per level, gamma")
    ax.set_ylabel("instrument floor, w / 2^(mean depth) (um)")
    ax.set_title(f"Instrument floor against gamma (E4 {h})")
    _end_labels(ax, ends, left=True)
    ax.legend(loc="center right", title="aggregate SNR")
    fig.tight_layout()
    return _save(fig, out, "gamma_sensitivity")


def fig_algorithm_variants(results: Path, out: Path) -> Path:
    """E5: greedy vs refit vs oracle-position; gap attributed to a named cause."""
    plt = _plt()
    h, m = _need(results, "E5_algorithm_variants")
    sizes = sorted({int(g["axes"].get("array.n_elements", 128)) for g in m["groups"]})
    rows = (("ell_mean", "mean depth reached (levels)"), ("false_features_per_seed", "false features per seed"))
    fig, axes = plt.subplots(len(rows), len(sizes), figsize=(4.4 * len(sizes) + 0.6, 6.2), sharex=True, sharey="row", squeeze=False)
    for j, n in enumerate(sizes):
        gs = [g for g in m["groups"] if int(g["axes"].get("array.n_elements", 128)) == n]
        guarded = [g for g in gs if g["axes"].get("estimator.split_guard", False)] or gs
        guarded.sort(key=lambda g: float(g["axes"]["noise.rho_agg_db"]))
        rho = np.array([float(g["axes"]["noise.rho_agg_db"]) for g in guarded])
        for i, (key, ylabel) in enumerate(rows):
            ax = axes[i, j]
            ends = []
            for colour, variant in zip(SERIES, VARIANTS):
                y = np.array([g["variants"].get(variant, {}).get(key, np.nan) for g in guarded], dtype=float)
                if np.isfinite(y).any():
                    name = variant.replace("_", " ")
                    _line(ax, rho, y, colour, name)
                    ends.append((rho[-1], y[-1], name))
            ax.set_ylim(0, 6.9 if key == "ell_mean" else None)
            if i == 0:
                ax.set_title(f"{n} elements, split guard on")
            if i == len(rows) - 1:
                ax.set_xlabel("aggregate SNR, rho_agg (dB)")
            if j == 0:
                ax.set_ylabel(ylabel)
            if j == len(sizes) - 1:
                _end_labels(ax, ends)
    axes[0, 0].legend(loc="lower right")
    cause = next((g.get("named_cause", "") for g in m["groups"] if abs(float(g["axes"]["noise.rho_agg_db"]) - 72) < 3
                  and int(g["axes"].get("array.n_elements", 128)) == 128 and g["axes"].get("estimator.split_guard", False)), "")
    fig.suptitle(f"Greedy, refit and oracle-position peels (E5 {h})" + (f"\n128 elements, 72 dB: {cause}" if cause else ""),
                 x=0.01, ha="left", fontsize=11, fontweight="bold")
    fig.tight_layout()
    return _save(fig, out, "algorithm_variants")


def fig_one_peel_anatomy(results: Path, out: Path) -> Path:
    """Notebook 02 as a figure: residual, evidence map, fit, subtraction, orthogonality.

    Simulated here, not read from ``results``: a three-level centroid ladder (12, 6, 3 nm) at
    72 dB on the patch operating point, peeled one feature at a time through one projector."""
    from ..estimator.peel import PeelConfig, peel
    from ..estimator import detect
    from ..estimator.whiten import build_whitener
    from ..forward.clutter import sample_field
    from ..forward.noise import sample, sigma_for_rho_agg
    from ..forward.operator import Operator
    from ..forward.primitives import Centroid, position
    from ..forward.skull import sample_screen
    from ..geometry.array import random_sparse
    from ..geometry.na import aperture_from_na, k_max, wavelength
    from ..units import Q_

    plt = _plt()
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
    stages = [("whitened data", r)]
    for i, f in enumerate(tr.fits):
        r = r - W.apply_model(op.K(f.theta))
        stages.append((f"after subtracting feature {i + 1}", r))
    x_mm = np.asarray(op.grid) / 1000.0
    truth_mm = [float(position(p).to("mm").magnitude) for p in prims]
    fig, axes = plt.subplots(len(stages), 1, figsize=(8.2, 1.75 * len(stages) + 0.9), sharex=True, sharey=True)
    for i, (ax, (title, res)) in enumerate(zip(np.atleast_1d(axes), stages)):
        ev = detect.evidence_map(res, op, W, grid, sigma, "centroid").values
        ax.plot(x_mm, 20 * np.log10(np.maximum(ev, 1e-3)), color=SERIES[0], lw=1.4)
        ax.axhline(cfg.gate_z_db, color=INK_2, lw=1.0)
        for t in truth_mm:
            ax.axvline(t, color=INK_2, lw=0.6, ymin=0.93, ymax=1.0)
        note = ""
        if 0 < i <= len(tr.orthogonality):
            k_r, dk_r, score = tr.orthogonality[i - 1]
            f = tr.fits[i - 1]
            err = float(position(f.theta).to("um").magnitude) - 1000.0 * min(truth_mm, key=lambda t: abs(t - float(position(f.theta).to("mm").magnitude)))
            note = f": position error {err:+.1f} um, residue against the model {k_r:.0e}, against its derivative {dk_r:.0e}"
        ax.set_title(title + note, fontsize=9, fontweight="normal")
        ax.set_ylim(-10, 80)
        ax.set_ylabel("evidence (dB)")
    ax0 = np.atleast_1d(axes)[0]
    ax0.annotate("gate 14 dB", (x_mm[0], cfg.gate_z_db), xytext=(2, 3), textcoords="offset points", color=INK_2, fontsize=8.5)
    ax0.annotate("ticks: true positions", (truth_mm[0], 80), xytext=(4, -9), textcoords="offset points", color=INK_2, fontsize=8.5)
    np.atleast_1d(axes)[-1].set_xlabel("lateral position (mm)")
    fig.suptitle(f"One peel, stage by stage: three centroids (12, 6, 3 nm) at 72 dB; stops on '{tr.stop_reason.split(':')[0]}'",
                 x=0.01, ha="left", fontsize=11, fontweight="bold")
    fig.tight_layout()
    return _save(fig, out, "one_peel_anatomy")


FIGURES = (fig_psf_profiles, fig_depth_vs_snr, fig_gamma_sensitivity, fig_algorithm_variants, fig_one_peel_anatomy)


if __name__ == "__main__":
    import sys

    root = Path("results")
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else root / "figures"
    for fn in FIGURES:
        try:
            print(fn(root, target))
        except FileNotFoundError as e:
            print(f"{fn.__name__}: {e}")
