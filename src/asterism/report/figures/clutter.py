"""Figures on clutter and the null: speckle against a sheet (E12), how fast the clutter changes
(E3_clutter_coherence), a null learned from the recording (E16 and its fallback), and heartbeat
and breathing (E19)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from . import style as s

E12_NULLS = (
    ("existing", "modelled: 21 band-limited modes"),
    ("displacement", "modelled modes through the\ndisplacement kernel"),
    ("carrier_das", "resting echo as carrier,\ndelay-and-sum"),
    ("carrier_ls_1e-10", "resting echo as carrier,\nleast squares"),
    ("learned", "learned from 42 other\nclutter fields"),
    ("carrier_known", "built from the known scatterers"),
)
E16_NULLS = (
    ("known", "known scatterers (oracle)"),
    ("learned", "learned from stimulus-off blocks"),
    ("hybrid", "learned + resting echo (fallback)"),
    ("carrier", "resting echo as carrier"),
    ("modelled", "modelled (the harness's null)"),
)
E19_CASES = (
    ("no_motion", "no motion (reference)"),
    ("baseline", "regression lock-in (baseline)"),
    ("difference", "plain on/off difference"),
    ("regression_linear", "regression, bulk motion to first order"),
    ("clutter_per_block", "clutter new every block"),
    ("periodic", "periodic stimulus, no jitter"),
    ("bulk_x0p1", "motion × 0.1"),
    ("bulk_x3", "motion × 3 (33 µm rms)"),
    ("locked_1e-3", "0.1 % of the heartbeat locked to the stimulus"),
    ("locked_1e-2", "1 % of the heartbeat locked to the stimulus"),
    ("vessel", "a pulsing vessel 2 mm away"),
    ("regression_known", "regression lock-in, null of the medium at rest"),
    ("difference_known", "plain on/off difference, null of the medium at rest"),
)


def fig_speckle_null(results: Path, out: Path) -> Path:
    """E12: how much of an 8 nm clutter displacement each null removes, sheet against speckle."""
    h, m = s.need(results, "E12_speckle")
    cl = m["summary"]["clutter"]
    fig, axes = s.figure(1, 1, 8.8, 5.4, "On speckle the modelled null removes 1.2 dB of clutter; a learned null removes 87 dB",
                         "Rejection of an 8 nm band-limited clutter displacement by each null, on a uniformly reflecting "
                         "sheet and on diffuse scatterers (speckle); noise-free, exact gains.",
                         s.source(("E12", h)) + "; 24 seeds, 95 % intervals")
    ax = axes[0, 0]
    rows = list(range(len(E12_NULLS)))[::-1]
    for medium, name, colour, dy in (("sheet", "uniform sheet", s.ORANGE, 0.14), ("diffuse", "speckle", s.BLUE, -0.14)):
        for y, (key_, _) in zip(rows, E12_NULLS):
            r = cl[medium]["nulls"].get(key_)
            if r is None:
                continue
            v = r["rejection_db"]["mean"]
            lo, hi = r["rejection_db"]["ci95"]
            s.dots(ax, [v], [y + dy], colour, xerr=[[v - lo], [hi - v]])
            s.label_end(ax, max(hi, v), y + dy, f"{v:.1f}", dx=7, fontsize=8)
    ax.set_yticks(rows)
    ax.set_yticklabels([name for _, name in E12_NULLS], fontsize=8.5)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, 112)
    ax.set_xlabel("clutter removed by the null (dB)")
    s.legend(ax, loc="upper center", bbox_to_anchor=(0.66, 1.0), handles=[s.key(s.ORANGE, line=False),
             s.key(s.BLUE, line=False)], labels=["uniform sheet", "speckle (diffuse scatterers)"], title="medium")
    return s.save(fig, out, "speckle_null")


def fig_clutter_coherence(results: Path, out: Path) -> Path:
    """E3_clutter_coherence: depth and clutter leak against the clutter's coherence time."""
    h, m = s.need(results, "E3_clutter_coherence")
    rho = 48.3
    cells = [c for c in m["cells"] if abs(float(c["axes"]["noise.rho_agg_db"]) - rho) < 0.05]
    eps = sorted({float(c["axes"]["calibration.epsilon_cal"]) for c in cells})
    times = [0.02, 0.6, 6.0, 60.0, 600.0, None]
    xpos = {t: i for i, t in enumerate(times)}
    ticks = ["0.02 s\n(every block)", "0.6 s", "6 s", "60 s", "600 s", "never\nchanges"]
    fig, axes = s.figure(1, 2, 11.2, 4.7,
                         "Whether a 0.19 % gain error is tolerable depends on how fast the clutter changes",
                         "Six-level centroid ladder at 48.3 dB behind the modelled null, no leak projection, against the "
                         "clutter's coherence time (strength reading, the harness's clutter model).",
                         s.source(("E3_clutter_coherence", h)) + "; 24 seeds per point")
    a, b = axes[0]
    colours = s.ordinal(len(eps))
    for colour, e in zip(colours, eps):
        sel = {c["axes"]["clutter.coherence_time_s"]: c for c in cells if float(c["axes"]["calibration.epsilon_cal"]) == e}
        x = [xpos[t] for t in times if t in sel]
        s.line(a, x, [sel[t]["ell_mean"] for t in times if t in sel], colour, f"ε_cal = {e:g}")
        s.line(b, x, [sel[t]["clutter_leak_snr_db_mean"] for t in times if t in sel], colour, f"ε_cal = {e:g}")
    s.ref_h(a, 6.0, "the ladder has six levels", where="right", above=False)
    a.set_ylim(0, 6.5)
    a.set_ylabel("mean depth reached (levels)")
    a.set_title("Depth")
    s.ref_h(b, 0.0, "leak equal to the noise", where="right", above=True)
    b.set_ylabel("clutter leak in the evidence map (dB re noise)")
    b.set_title("What leaks through the null")
    for ax in (a, b):
        ax.set_xticks(range(len(times)))
        ax.set_xticklabels(ticks, fontsize=8)
        ax.set_xlabel("coherence time of the 8 nm clutter")
    s.legend(a, loc="lower left", title="gain error")
    s.legend(b, loc="upper left", title="gain error")
    return s.save(fig, out, "clutter_coherence")


def fig_learned_null(results: Path, out: Path) -> Path:
    """E16 and its fallback: clutter left per seed by each null against gate G1, and what each
    null then costs in false features."""
    h1, m1 = s.need(results, "E16_learned_null")
    h2, m2 = s.need(results, "E16_fallback")
    cells = m1["cells"] + [c for c in m2["cells"] if c["axes"]["tissue.clutter_null"] == "hybrid"]

    def cell(null, held, rho, locked=0.0):
        return next(c for c in cells if c["axes"]["tissue.clutter_null"] == null
                    and int(c["axes"]["tissue.clutter_held_blocks"]) == held
                    and abs(float(c["axes"]["tissue.locked_fraction"]) - locked) < 1e-9
                    and abs(float(c["axes"]["noise.rho_agg_db"]) - rho) < 0.05)

    fig, axes = s.figure(1, 3, 13.4, 4.9,
                         "A null learned from the recording keeps the clutter under the noise; the modelled null does not",
                         "Clutter left in the stimulus-locked average per seed, at 48.3 dB, on the tissue ladder (tissue "
                         "reading). Gate G1: at most −6 dB in 23 of 24 seeds.",
                         s.source(("E16", h1), ("E16_fallback", h2)) + "; 24 seeds per cell", sharey=True)
    rows = list(range(len(E16_NULLS)))[::-1]
    rng = np.random.default_rng(0)
    for ax, held, title in ((axes[0, 0], 1, "Clutter new every block"), (axes[0, 1], 30, "Clutter held 30 blocks (0.6 s)")):
        for y, (null, _) in zip(rows, E16_NULLS):
            c = cell(null, held, 48.3)
            leak = np.asarray(c["per_seed"]["leak_db"], dtype=float)
            if null == "known":
                ax.annotate("under −270 dB in every seed:\nround-off, off the scale", (-3, y), va="center", ha="left",
                            fontsize=8, color=s.INK_2)
                ax.annotate("seeds at or\nunder −6 dB", (1.0, y), xycoords=("axes fraction", "data"), xytext=(4, 0),
                            textcoords="offset points", va="center", ha="left", fontsize=8, color=s.INK_2,
                            annotation_clip=False)
                continue
            jitter = rng.uniform(-0.17, 0.17, leak.size)
            ax.plot(leak, y + jitter, linestyle="none", marker="o", markersize=4.6, markerfacecolor=s.BLUE,
                    markeredgecolor=s.SURFACE, markeredgewidth=0.8, alpha=0.9, zorder=3, clip_on=False)
            under = int((leak <= -6.0).sum())
            ax.annotate(f"{under} of {leak.size}", (1.0, y), xycoords=("axes fraction", "data"), xytext=(4, 0),
                        textcoords="offset points", va="center", ha="left", fontsize=8, color=s.INK_2,
                        annotation_clip=False)
        s.ref_v(ax, -6.0, "G1: −6 dB", where="bottom")
        ax.set_xlim(-40, 60)
        ax.set_title(title)
        ax.set_xlabel("clutter left, relative to the noise (dB)")
        ax.grid(axis="y", visible=False)
    c_ax = axes[0, 2]
    colours = s.ordinal(2)
    for colour, rho, dy in ((colours[0], 48.3, 0.13), (colours[1], 62.8, -0.13)):
        vals = [cell(null, 30, rho)["false_features_per_seed"] for null, _ in E16_NULLS]
        s.stems(c_ax, np.array(rows) + dy, vals, colour)
    c_ax.set_xlim(0, 21)
    c_ax.set_title("False features per seed, clutter held 30 blocks")
    c_ax.set_xlabel("false features per seed")
    c_ax.grid(axis="y", visible=False)
    s.legend(c_ax, loc="upper right", handles=[s.key(colours[0]), s.key(colours[1])], labels=["48.3 dB", "62.8 dB"],
             title="aggregate SNR")
    axes[0, 0].set_yticks(rows)
    axes[0, 0].set_yticklabels([name for _, name in E16_NULLS], fontsize=8.5)
    for ax in axes[0]:
        ax.tick_params(axis="y", length=0)
    return s.save(fig, out, "learned_null")


def fig_physiology(results: Path, out: Path) -> Path:
    """E19: depth and false features when the tissue moves with the heart and the breath."""
    h, m = s.need(results, "E19_time_axis")
    by = {c["case"]: c for c in m["cells"]}
    cases = [(k, v) for k, v in E19_CASES if k in by]
    rows = list(range(len(cases)))[::-1]
    fig, axes = s.figure(1, 2, 12.0, 6.2,
                         "The learned null removes heartbeat and breathing; the null of the medium at rest does not",
                         "Tissue ladder at 48.3 dB from 30,000 jittered on/off blocks while the medium moves 5 µm rms "
                         "with the heart and 10 µm with breathing (assumed sizes). One change at a time; vertical lines: "
                         "no motion.",
                         s.source(("E19", h)) + "; 24 seeds per case, 95 % intervals", sharey=True)
    a, b = axes[0]
    ref = by["no_motion"]
    for y, (k, name) in zip(rows, cases):
        c = by[k]
        colour = s.ORANGE if k.endswith("_known") else s.BLUE
        v = c["summed_located_fraction"]
        lo, hi = c["n_located_ci95"]
        s.dots(a, [v], [y], colour, xerr=[[v - lo], [hi - v]])
        s.stems(b, [y], [c["false_features_per_seed"]], colour)
        s.label_end(b, c["false_features_per_seed"], y, f"{c['false_features_per_seed']:.2f}", dx=8, fontsize=8)
    a.axvline(ref["summed_located_fraction"], color=s.INK_2, lw=1.0, zorder=1)
    b.axvline(ref["false_features_per_seed"], color=s.INK_2, lw=1.0, zorder=1)
    a.set_xlim(1.5, 3.6)
    a.set_title("Levels located (summed located fraction)")
    a.set_xlabel("levels located, of 6")
    b.set_xlim(0, 17)
    b.set_title("False features per seed")
    b.set_xlabel("false features per seed")
    a.set_yticks(rows)
    a.set_yticklabels([name for _, name in cases], fontsize=8.5)
    for ax in (a, b):
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="y", visible=False)
    n_rest = sum(1 for k, _ in cases if k.endswith("_known"))      # the at-rest rows sit at the bottom
    for ax in (a, b):
        ax.axhline(n_rest - 0.5, color=s.AXIS, lw=0.9, zorder=1)
    s.legend(b, loc="center right", handles=[s.key(s.BLUE), s.key(s.ORANGE)],
             labels=["null learned from stimulus-off blocks", "null of the medium at rest"], title="clutter null")
    return s.save(fig, out, "physiology")
