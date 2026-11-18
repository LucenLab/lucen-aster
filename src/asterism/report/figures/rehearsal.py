"""Figures that bring the findings toward a real recording: where the SNR the appendix assumes
sits against a paper noise budget (data/derived, metrics/budget.py, E18), and the sealed blind
rehearsal (P08, docs/protocols/P08_reveal/)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from . import style as s

ROOT = Path(__file__).resolve().parents[4]
REVEAL = ROOT / "docs" / "protocols" / "P08_reveal"
DISPLACEMENT = ROOT / "data" / "derived" / "displacement_inputs.json"


def _budget_rows() -> list:
    """(label, central dB, half range dB) of the aggregate SNR the paper budget gives, as
    docs/studies/noise_budget.md tabulates it (central estimate, root sum of squares of half spans)."""
    from ...metrics import budget as b

    inputs = b.load_inputs()
    rows = []
    for key, how in (("exposure_bound", "best transmit coding"), ("mi_cap", "one element at a time")):
        for t in inputs["skull_thickness_mm"]:
            if key == "mi_cap" and float(t) != 2.5:
                continue
            central = b.budget(inputs, float(t), "central")[key]["aggregate_snr_db"]
            half = float(np.sqrt(sum((x["span_db"] / 2.0) ** 2 for x in b.sensitivity(inputs, float(t), key))))
            rows.append((f"budget: {float(t):g} mm skull, {how}", central, half))
    return rows


def fig_snr_budget(results: Path, out: Path) -> Path:
    """The aggregate SNR of the level-0 feature: the appendix, its source paper, a paper noise
    budget; and the depth the tissue ladder reaches at the SNRs it was run at (E18)."""
    h, m = s.need(results, "E18_tissue_ladder")
    disp = s.load_json(DISPLACEMENT)
    agg = disp["aggregate_snr_db"]
    stated = [("appendix: 12 nm over an 8 nm floor", agg["appendix"]),
              ("its source paper, table: 8.03 nm", agg["paper_table"]),
              ("its source paper, text: 6.7 nm", agg["paper_text"])]
    budget = _budget_rows()
    fig, axes = s.figure(2, 1, 10.6, 6.8,
                         "A paper noise budget's central estimate sits 18 dB under the appendix's SNR, below every tissue run",
                         "Aggregate SNR of the level-0 feature (12 nm over 30,000 blocks unless stated), and the levels the "
                         "tissue ladder locates at the SNRs it was run at.",
                         s.source(("E18", h)) + "; data/derived/displacement_inputs.json; budget: asterism.metrics.budget "
                         "(docs/studies/noise_budget.md), electronics only",
                         sharex=True, gridspec_kw={"height_ratios": [1.25, 1.0]})
    a, b = axes[:, 0]
    labels = [n for n, _ in stated] + [n for n, _, _ in budget]
    rows = list(range(len(labels)))[::-1]
    for y, (_, v) in zip(rows, stated):
        s.dots(a, [v], [y], s.BLUE)
        s.label_end(a, v, y, f"{s.num(v)} dB", dx=9, fontsize=8)
    for y, (_, v, half) in zip(rows[len(stated):], budget):
        s.dots(a, [v], [y], s.ORANGE, xerr=[[half], [half]])
        s.label_end(a, v + half, y, f"{s.num(v)} dB ({s.num(v - half, '.0f')} to {s.num(v + half, '.0f')})", dx=7,
                    fontsize=8)
    a.set_yticks(rows)
    a.set_yticklabels(labels, fontsize=8.5)
    a.tick_params(axis="y", length=0)
    a.grid(axis="y", visible=False)
    a.set_ylim(-0.6, len(labels) - 0.4)
    a.set_title("Where the SNR comes from")
    s.legend(a, loc="upper left", handles=[s.key(s.BLUE, line=False), s.key(s.ORANGE, line=False)],
             labels=["stated, or derived from a stated height", "paper budget: central estimate and range"])

    cells = sorted((c for c in m["cells"] if c["axes"]["tissue.medium"] == "diffuse" and c["axes"]["tissue.clutter_null"] == "learned"),
                   key=lambda c: float(c["axes"]["noise.rho_agg_db"]))
    x = np.array([float(c["axes"]["noise.rho_agg_db"]) for c in cells])
    y = np.array([c["summed_located_fraction"] for c in cells])
    ci = np.array([c["n_located_ci95"] for c in cells])
    b.axvspan(-15, x[0], color=s.INK_2, alpha=0.06, lw=0)
    b.annotate(f"no tissue ladder was run under {x[0]:g} dB", (x[0], 5.6), xytext=(-8, 0), textcoords="offset points",
               ha="right", va="center", fontsize=8, color=s.INK_2)
    b.plot(x, y, color=s.BLUE, lw=s.LW, zorder=2)
    s.dots(b, x, y, s.BLUE, yerr=[y - ci[:, 0], ci[:, 1] - y])
    for xi, yi, c in zip(x, y, cells):
        if xi == x[-1] or abs(xi - 62.8) < 0.1 or abs(xi - 48.3) < 0.1:
            b.annotate(f"{c['depth_50']} of 6 in\nhalf the seeds", (xi, yi), xytext=(0, -26), textcoords="offset points",
                       ha="center", va="top", fontsize=7.5, color=s.INK_2)
    b.set_ylim(0, 6.2)
    b.set_xlim(-15, 76)
    b.set_ylabel("levels located (summed fraction)")
    b.set_xlabel("aggregate SNR of the level-0 feature (dB)")
    b.set_title("What the tissue ladder locates (E18: speckle, learned null)")
    return s.save(fig, out, "snr_budget")


def fig_rehearsal(results: Path, out: Path) -> Path:
    """P08, sealed set (E36): per scenario, the noise the analysis read against the truth, the
    validated features that are true and false, and the element-position error the generator drew."""
    score = s.load_json(REVEAL / "score.json")
    truth = s.load_json(REVEAL / "sealed_truth.json")
    h, _ = s.need(results, "E36_rehearsal_sealed")
    scen = truth["scenarios"]
    names = sorted(score["marks"]["4"]["ratios"])
    kinds = {n: (scen[i]["kind"] if isinstance(scen, list) else scen[n]["kind"]) for i, n in enumerate(names)}
    jitter = {n: (scen[i] if isinstance(scen, list) else scen[n]).get("element_jitter_um", [np.nan, np.nan]) for i, n in enumerate(names)}
    rows = list(range(len(names)))[::-1]
    fig, axes = s.figure(1, 3, 13.4, 5.6,
                         "On sealed data the pipeline maps false features beside real ones and misreads its own noise",
                         "P08 sealed set: twelve recordings made by a generator the analysis never saw (eight with patches, "
                         "three empty, one artefact), analysed frozen, scored after the reveal.",
                         _marks_line(score["marks"]) + "\n" + s.source(("E36", h)) + "; docs/protocols/P08_reveal/score.json",
                         sharey=True, width_ratios=[1.15, 1.0, 0.8])
    a, b, c = axes[0]
    ratios = score["marks"]["4"]["ratios"]
    a.axvspan(0.9, 1.1, color=s.AQUA, alpha=0.18, lw=0)
    a.annotate("mark 4: within 10 %", (1.1, rows[0] + 0.45), xytext=(4, 0), textcoords="offset points", fontsize=8,
               color=s.INK_2, va="center")
    for y, n in zip(rows, names):
        s.dots(a, [ratios[n]], [y], s.BLUE)
        if abs(ratios[n] - 1.0) > 0.1:
            s.label_end(a, ratios[n], y, f"{ratios[n]:.2g}×", dx=8, fontsize=8)
    a.set_xscale("log")
    a.set_xlim(0.5, 60)
    a.set_xticks([0.5, 1, 2, 5, 10, 20, 50])
    a.set_xticklabels(["0.5", "1", "2", "5", "10", "20", "50"])
    a.minorticks_off()
    a.set_title("Noise read, over the true noise")
    a.set_xlabel("ratio (log scale)")
    table = score["table"]
    true_v = [sum(1 for r in table if r["scenario"] == n and r["validated"] and r["true"]) for n in names]
    false_v = [sum(1 for r in table if r["scenario"] == n and r["validated"] and not r["true"]) for n in names]
    s.stems(b, np.array(rows) + 0.15, true_v, s.BLUE)
    s.stems(b, np.array(rows) - 0.15, false_v, s.ORANGE)
    b.set_xlim(0, max(max(true_v), max(false_v)) + 1.5)
    b.set_title("Validated features")
    b.set_xlabel("features in the scenario")
    s.legend(b, loc="lower right", handles=[s.key(s.BLUE), s.key(s.ORANGE)], labels=["true", "false"])
    ax_j = [jitter[n][1] if len(jitter[n]) > 1 else np.nan for n in names]
    s.stems(c, rows, ax_j, s.INK_2)
    c.set_title("Element position error drawn")
    c.set_xlabel("axial, µm rms")
    c.set_xlim(0, max(np.nanmax(ax_j) * 1.15, 1.0))
    a.set_yticks(rows)
    a.set_yticklabels([f"{n} · {kinds[n]}" for n in names], fontsize=8.5)
    for ax in (a, b, c):
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="y", visible=False)
    return s.save(fig, out, "rehearsal")


def _marks_line(marks: dict) -> str:
    def held(k):
        return "held" if marks[k]["passed"] else "failed"

    return (f"Mark 1 (at most one false validated feature): {marks['1']['false_validated']}, {held('1')}.  "
            f"Mark 2: {marks['2']['n_found']} of {marks['2']['n_eligible']} patches found, {held('2')}.  "
            f"Mark 3: {marks['3']['misses']} of {marks['3']['n']} stated intervals miss, {held('3')}.  "
            f"Mark 4 (noise within 10 % everywhere): off in {len(marks['4']['failing'])} of 12, {held('4')}.")
