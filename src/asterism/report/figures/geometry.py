"""Figures on geometry and the feature model: a source off the focal plane (E25), one side of a
region in two dimensions (E26), and what a template can say about a displaced patch of tissue
(E17)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from . import style as s

AXIS_POS = ((0.0, "on axis", s.BLUE), (10.0, "10 mm off axis", s.ORANGE))
E17_TEMPLATES = (("carrier_real", "resting echo × height, real amplitude", s.BLUE),
                 ("displaced", "displaced point, free amplitude", s.ORANGE),
                 ("local", "local modes (point and derivatives)", s.AQUA))


def fig_depth_offset(results: Path, out: Path) -> Path:
    """E25: residue and lateral bias when a source sits off the focal plane."""
    h, m = s.need(results, "E25_depth")
    curves = m["focal_plane"]["curves"]
    rhos = sorted({float(c["rho_agg_db"]) for c in curves})
    in_plane = float(np.asarray(curves[0]["residue_db_mean"], dtype=float)[0])
    fig, axes = s.figure(1, len(rhos) + 1, 13.2, 4.8,
                         "A quarter of a millimetre off the focal plane is enough to leave a residue above the gate",
                         "One source displaced in depth by dz, peeled by the focal-plane estimator: the residue it leaves "
                         f"(mean and 5-95 % of seeds; {in_plane:.0f} dB in the plane) and the lateral position the fit reports.",
                         s.source(("E25", h)) + "; labels: where the mean residue crosses the gate")
    dz_ticks = [0.05, 0.1, 0.2, 0.5, 1, 2, 5]
    for ax, rho in zip(axes[0][:-1], rhos):
        for (x_mm, name, colour), dy in zip(AXIS_POS, (10, -12)):
            c = next(c for c in curves if float(c["rho_agg_db"]) == rho and float(c["x_mm"]) == x_mm)
            dz = np.asarray(c["dz_mm"], dtype=float)[1:]
            ax.fill_between(dz, c["residue_db_p05"][1:], c["residue_db_p95"][1:], color=colour, alpha=0.13, lw=0)
            s.line(ax, dz, c["residue_db_mean"][1:], colour, name)
            cross = c.get("gate_crossing_mm")
            if cross is not None and np.isfinite(cross):
                ax.plot([cross], [c["gate_z_db"]], marker="|", markersize=9, color=s.INK, zorder=4)
                ax.annotate(f"{cross:.2f} mm", (cross, c["gate_z_db"]), xytext=(5, dy), textcoords="offset points",
                            fontsize=8, color=s.INK_2, ha="left", va="center")
        gate = float(curves[0]["gate_z_db"])
        s.ref_h(ax, gate, f"gate, {gate:g} dB", where="right", above=False)
        ax.set_xscale("log")
        ax.set_xlim(0.04, 6)
        s.plain_log_ticks(ax, "x", dz_ticks)
        ax.set_ylim(0, 55)
        ax.set_title(f"Residue at {rho:g} dB")
        ax.set_xlabel("distance off the focal plane, dz (mm, log scale)")
        ax.set_ylabel("residue after the peel (dB)")
    s.legend(axes[0, 0], loc="upper left")
    b = axes[0, -1]
    for x_mm, name, colour in AXIS_POS:
        c = next(c for c in curves if float(c["rho_agg_db"]) == rhos[0] and float(c["x_mm"]) == x_mm)
        dz = np.asarray(c["dz_mm"], dtype=float)[1:]
        bias = np.abs(np.asarray(c["bias_um_noise_free"], dtype=float)[1:])
        s.line(b, dz, bias, colour, name)
        rate = c.get("bias_um_per_mm")
        if rate is not None:
            text = f"{abs(rate):.0f} µm per mm" if abs(rate) >= 10 else f"{abs(rate):.1f} µm per mm"
            s.label_end(b, dz[-2], bias[-2], text, dx=-10, dy=9, ha="right", fontsize=8)
    b.set_xscale("log")
    b.set_yscale("log")
    s.plain_log_ticks(b, "x", dz_ticks)
    s.plain_log_ticks(b, "y", [0.1, 1, 10, 100, 1000])
    b.set_xlim(0.04, 6)
    b.set_title(f"Lateral position error at {rhos[0]:g} dB (noise-free)")
    b.set_xlabel("dz (mm, log scale)")
    b.set_ylabel("|lateral shift| (µm, log scale)")
    s.legend(b, loc="upper left")
    return s.save(fig, out, "depth_offset")


def fig_border_precision(results: Path, out: Path) -> Path:
    """E26: the precision of one side of a known region against its length."""
    h, m = s.need(results, "E26_border_precision")
    ref = m["reference_group"]
    other = next((g for g in m["groups"] if g["axes"].get("border.snr") == "total"
                  and all(g["axes"].get(k) == v for k, v in ref["axes"].items() if k != "border.snr")), None)
    claim = m.get("claims", {}).get("C4-boundary-precision", {})
    quoted = float(claim.get("quoted", 0.32))
    fig, axes = s.figure(1, 1, 8.6, 5.6,
                         "A 10 mm border is located to 1.03 µm, not 0.32 µm, and the error shrinks as L^−0.39, not L^−0.5",
                         "RMS error of one side of a known region in two dimensions against its length L, phase unknown, "
                         f"behind the 2-D clutter null, at 48.3 dB (w = {ref['w_um']:,.0f} µm).",
                         s.source(("E26", h)) + "; 95 % intervals; lines: the Cramér-Rao bound")
    ax = axes[0, 0]
    for g, name, colour in ((ref, "SNR fixed per resolution cell (the tissue reading)", s.BLUE),
                            (other, "SNR fixed for the whole border", s.ORANGE)):
        if g is None:
            continue
        L = np.asarray(g["lengths_mm"], dtype=float)
        r = np.asarray(g["rms_error_um"], dtype=float)
        ci = np.asarray(g["rms_error_ci95"], dtype=float)
        ax.plot(L, g["crb_rms_um"], color=colour, lw=1.2, zorder=2)
        s.dots(ax, L, r, colour, yerr=[r - ci[:, 0], ci[:, 1] - r], label=f"{name}: exponent {s.num(g['exponent'], '.2f')}")
    L = np.asarray(ref["lengths_mm"], dtype=float)
    r10 = float(np.interp(np.log(10.0), np.log(L), np.asarray(ref["rms_error_um"], dtype=float)))
    ax.plot(L, quoted * (L / 10.0) ** -0.5, color=s.INK_2, lw=1.0, zorder=1)
    s.label_end(ax, L[0], quoted * (L[0] / 10.0) ** -0.5, "the appendix: 0.32 µm at 10 mm, L^−0.5", dx=0, dy=10,
                ha="left", fontsize=8)
    s.dots(ax, [10.0], [quoted], s.INK, hollow=True, size=8)
    s.label_end(ax, 10.0, r10, f"{r10:.2f} µm", dx=9, dy=6, fontsize=8)
    ax.set_xscale("log")
    ax.set_yscale("log")
    s.plain_log_ticks(ax, "x", [2.5, 5, 10, 20])
    s.plain_log_ticks(ax, "y", [0.2, 0.5, 1, 2, 4])
    ax.set_ylim(0.15, 4.6)
    ax.set_xlabel("border length L (mm, log scale)")
    ax.set_ylabel("rms position error (µm, log scale)")
    s.legend(ax, loc="lower left")
    return s.save(fig, out, "border_precision")


def _stat(x):
    """A summary statistic as one number: a share ({fraction, n}) or a mean ({mean, sd, ...})."""
    if isinstance(x, dict):
        return float(x["fraction"] if "fraction" in x else x["mean"])
    return float(x)


def fig_tissue_feature(results: Path, out: Path) -> Path:
    """E17: what each template says about one displaced patch of speckle, by the patch's extent."""
    h, m = s.need(results, "E17_tissue_feature")
    first = m["cells"][0]["hash"]
    cell = s.load_json(Path(results) / h / "cells" / first / "metrics.json")
    feats = cell["summary"]["features"]

    def series(x0, snr, arm, k):
        rows = [f for f in feats if abs(_stat(f["x0_mm"]) - x0) < 1e-9]
        rows.sort(key=lambda f: -_stat(f["extent_w"]))
        ext = np.array([_stat(f["extent_w"]) for f in rows])
        val = []
        for f in rows:
            block = f["snr"].get(str(snr)) or f["snr"].get(snr) or {}
            val.append(_stat(block[arm][k]) if arm in block and k in block[arm] else np.nan)
        return ext, np.asarray(val, dtype=float)

    fig, axes = s.figure(1, 3, 13.4, 4.8,
                         "Below one resolution cell a patch's sign is lost; above it no single template explains the patch",
                         "One patch of speckle displaced by a height, behind the null built from the known scatterers, by "
                         "the patch's extent in units of w (tissue reading; Gaussian profile). G2 asked 0.8 under half a cell.",
                         s.source(("E17", h)) + f" (cell {first}); 48 seeds per point", sharex=True)
    a, b, c = axes[0]
    for x0, name, colour in AXIS_POS:
        ext, v = series(x0, "48.3", "carrier_real", "sign_right")
        s.line(a, ext, v, colour, name)
    s.ref_h(a, 0.5, "chance", where="right", above=False)
    a.set_ylim(0.4, 1.03)
    a.set_title("Sign of the height read right (resting-echo template)")
    a.set_ylabel("share of seeds, 48.3 dB")
    s.legend(a, loc="lower left")
    for arm, name, colour in E17_TEMPLATES:
        ext, v = series(0.0, "48.3", arm, "under_gate")
        s.line(b, ext, v, colour, name)
        ext, v = series(0.0, "20", arm, "located")
        s.line(c, ext, v, colour, name)
    b.set_title("Residue left under the gate, 48.3 dB, on axis")
    b.set_ylabel("share of seeds")
    b.set_ylim(-0.03, 1.03)
    c.set_title("Patch located, 20 dB, on axis")
    c.set_ylabel("share of seeds")
    c.set_ylim(-0.03, 1.03)
    s.ref_h(c, 0.8, "G2: 0.8", where="right", above=False)
    s.legend(c, loc="lower left", handles=[s.key(s.BLUE), s.key(s.AQUA)],
             labels=["resting echo × height", "displaced point = local modes\n(one position fit, lines coincide)"])
    s.legend(b, loc="upper left", title="template")
    for ax in (a, b, c):
        ax.set_xscale("log", base=2)
        ax.set_xticks([4, 2, 1, 0.5, 0.25, 0.125, 0.0625])
        ax.set_xticklabels(["4", "2", "1", "1/2", "1/4", "1/8", "1/16"])
        ax.minorticks_off()
        ax.invert_xaxis()
        ax.set_xlabel("patch extent (w)")
    return s.save(fig, out, "tissue_feature")
