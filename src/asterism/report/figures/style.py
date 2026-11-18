"""House style shared by every figure, and the helpers that apply it.

Static PNGs on a light surface, for Markdown documents. The rules, taken from the
reference palette the figures were designed against:

- one y-axis per panel; small multiples instead of a second scale;
- categorical hues in a fixed order, and the colour follows the entity (a null, a
  variant, a medium keeps its hue in every panel and every figure);
- sequential magnitude (an SNR, a skull thickness) as one hue, light to dark;
- 2 px lines, 8 px markers with a 2 px ring in the surface colour, thin stems instead
  of block bars, hairline solid grid;
- a legend whenever there are two or more series, plus selective direct labels;
- all text in ink (primary or secondary), never in a series colour; reference lines
  and gates in ink, labelled where they are drawn;
- every figure states its finding in its title, what is plotted in its subtitle, and
  the runs it was drawn from in a footer.

Three of the light hues (aqua, yellow, magenta) are under 3:1 against the surface,
which is why series are labelled directly as well as in the legend.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..tables import pick

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
WASH = 0.10

# categorical slots, in the validated order (adjacent pairs pass for all eight; any pair
# among the first three, so scatter-like forms use at most three)
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = (
    "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948")
SERIES = (BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED)

# sequential blue ramp; an ordinal set starts no lighter than step 250 on this surface
RAMP = ("#86b6ef", "#6da7ec", "#5598e7", "#3987e5", "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b")

HEADER_IN = 0.62          # inches reserved above the panels for title and subtitle
FOOTER_IN = 0.30          # inches reserved below the panels for the source line
LW = 1.75                 # line width (pt): about 2 px at the figure's 100 dpi
MS = 6.0                  # marker diameter (pt): about 8 px


def ordinal(n: int) -> list:
    """``n`` steps of the blue ramp, light to dark, spaced evenly over steps 250-650."""
    idx = np.linspace(0, 8, n).round().astype(int) if n > 1 else np.array([4])
    return [RAMP[i] for i in idx]


def plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as pyplot

    pyplot.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "Helvetica Neue", "Arial", "DejaVu Sans"],
        "axes.edgecolor": AXIS, "axes.labelcolor": INK_2, "text.color": INK, "axes.titlecolor": INK,
        "xtick.color": AXIS, "ytick.color": AXIS, "xtick.labelcolor": INK_2, "ytick.labelcolor": INK_2,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.75, "grid.linestyle": "-",
        "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
        "axes.linewidth": 0.75, "xtick.major.width": 0.75, "ytick.major.width": 0.75,
        "xtick.major.size": 3.0, "ytick.major.size": 3.0, "xtick.minor.size": 1.8, "ytick.minor.size": 1.8,
        "font.size": 9, "axes.titlesize": 9.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.titlepad": 7.0, "axes.labelsize": 9, "legend.frameon": False, "legend.fontsize": 8.5,
        "legend.title_fontsize": 8.5, "lines.linewidth": LW, "lines.solid_capstyle": "round",
        "lines.solid_joinstyle": "round", "figure.dpi": 100, "savefig.dpi": 200,
    })
    return pyplot


def figure(nrows: int, ncols: int, width: float, height: float, title: str, subtitle: str = "",
           source: str = "", **kw):
    """A figure with a header (finding as the title, what is plotted as the subtitle) and a
    footer naming the runs, the panels laid out in between by the constrained layout."""
    pyplot = plt()
    width_ratios = kw.pop("width_ratios", None)
    if width_ratios is not None:
        kw["gridspec_kw"] = dict(kw.get("gridspec_kw", {}), width_ratios=width_ratios)
    fig, axes = pyplot.subplots(nrows, ncols, figsize=(width, height), layout="constrained", squeeze=False, **kw)
    top = 1.0 - (HEADER_IN + 0.17 * subtitle.count("\n")) / height
    bottom = (FOOTER_IN + 0.16 * source.count("\n")) / height if source else 0.0
    fig.get_layout_engine().set(rect=(0.0, bottom, 1.0, top - bottom), h_pad=0.06, w_pad=0.06)
    fig.text(0.012, 1.0 - 0.10 / height, title, ha="left", va="top", fontsize=11.5, fontweight="bold", color=INK)
    if subtitle:
        fig.text(0.012, 1.0 - 0.34 / height, subtitle, ha="left", va="top", fontsize=9, color=INK_2)
    if source:
        fig.text(0.012, 0.06 / height, source, ha="left", va="bottom", fontsize=7.5, color=MUTED)
    return fig, axes


def save(fig, out: Path, name: str) -> Path:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{name}.png"
    fig.savefig(path, bbox_inches="tight", pad_inches=0.12)
    import matplotlib.pyplot as pyplot

    pyplot.close(fig)
    return path


def need(results: Path, name: str) -> tuple:
    """(hash, metrics) of the current run of ``name``, or FileNotFoundError."""
    run = pick(results, name)
    if run is None:
        raise FileNotFoundError(f"no {name} run under {results}")
    return run


def load_json(path: Path) -> dict:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(str(path))
    return json.loads(path.read_text(encoding="utf-8"))


def line(ax, x, y, colour, label=None, marker="o", zorder=3, **kw):
    """A series: 2 px line, 8 px markers ringed in the surface colour."""
    return ax.plot(x, y, color=colour, label=label, marker=marker, markersize=MS, markeredgecolor=SURFACE,
                   markeredgewidth=1.3, clip_on=False, zorder=zorder, **kw)


def dots(ax, x, y, colour, label=None, xerr=None, yerr=None, size=MS, zorder=3, hollow=False):
    """Point estimates with optional interval whiskers (thin, in the series colour)."""
    if xerr is not None or yerr is not None:
        ax.errorbar(x, y, xerr=xerr, yerr=yerr, fmt="none", ecolor=colour, elinewidth=1.2, capsize=0, zorder=zorder - 1)
    face = SURFACE if hollow else colour
    edge = colour if hollow else SURFACE
    return ax.plot(x, y, linestyle="none", marker="o", markersize=size, markerfacecolor=face, markeredgecolor=edge,
                   markeredgewidth=1.4 if hollow else 1.3, color=colour, label=label, zorder=zorder, clip_on=False)


def stems(ax, y, values, colour, label=None, horizontal=True, base=0.0, zorder=3):
    """Lollipops: a 2 px stem from the baseline and an 8 px head (bars, thinned)."""
    y = np.asarray(y, dtype=float)
    v = np.asarray(values, dtype=float)
    if horizontal:
        ax.hlines(y, base, v, color=colour, lw=LW, zorder=zorder - 1)
        return ax.plot(v, y, linestyle="none", marker="o", markersize=MS + 0.5, markerfacecolor=colour,
                       markeredgecolor=SURFACE, markeredgewidth=1.3, label=label, zorder=zorder, clip_on=False)
    ax.vlines(y, base, v, color=colour, lw=LW, zorder=zorder - 1)
    return ax.plot(y, v, linestyle="none", marker="o", markersize=MS + 0.5, markerfacecolor=colour,
                   markeredgecolor=SURFACE, markeredgewidth=1.3, label=label, zorder=zorder, clip_on=False)


def ref_h(ax, y, text="", where="right", colour=INK_2, lw=1.0, above=True, fontsize=8):
    """A horizontal reference line (gate, quoted value, ceiling) labelled where it is drawn."""
    ax.axhline(y, color=colour, lw=lw, zorder=2)
    if text:
        x = 0.995 if where == "right" else 0.005
        ax.annotate(text, (x, y), xycoords=("axes fraction", "data"), xytext=(0, 3 if above else -3),
                    textcoords="offset points", ha="right" if where == "right" else "left",
                    va="bottom" if above else "top", color=INK_2, fontsize=fontsize)


def ref_v(ax, x, text="", where="top", colour=INK_2, lw=1.0, right=True, fontsize=8):
    """A vertical reference line labelled at the top (or bottom) of the panel."""
    ax.axvline(x, color=colour, lw=lw, zorder=2)
    if text:
        y = 0.99 if where == "top" else 0.01
        ax.annotate(text, (x, y), xycoords=("data", "axes fraction"), xytext=(4 if right else -4, 0),
                    textcoords="offset points", ha="left" if right else "right",
                    va="top" if where == "top" else "bottom", color=INK_2, fontsize=fontsize)


def label_end(ax, x, y, text, dx=6, dy=0, ha="left", fontsize=8.5, colour=INK_2):
    """A direct label beside a line end or a point (in ink, never in the series colour)."""
    ax.annotate(text, (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, va="center",
                color=colour, fontsize=fontsize, annotation_clip=False)


def end_labels(ax, items, left: bool = False, min_gap: float = 0.06) -> None:
    """Direct labels 8 pt past line ends (or before line starts, ``left``). Labels closer
    than ``min_gap`` of the axis span are moved apart and joined to their line end by a
    thin leader, so a moved label never floats free of its line. ``items`` = [(x, y, text)]."""
    if not items:
        return
    from matplotlib.transforms import ScaledTranslation

    lo, hi = ax.get_ylim()
    log = ax.get_yscale() == "log"
    f = (lambda v: np.log10(v)) if log else (lambda v: v)
    g = (lambda v: 10 ** v) if log else (lambda v: v)
    span = f(hi) - f(lo)
    shift = ax.transData + ScaledTranslation((-8 if left else 8) / 72, 0, ax.figure.dpi_scale_trans)
    placed = []
    for x, y, text in sorted(items, key=lambda t: f(t[1])):
        fy = f(y)
        if placed and fy - placed[-1] < min_gap * span:
            fy = placed[-1] + min_gap * span
        placed.append(fy)
        moved = abs(fy - f(y)) > 1e-9 * max(1.0, abs(span))
        ax.annotate(text, (x, y), xytext=(x, g(fy)), textcoords=shift, ha="right" if left else "left",
                    va="center", color=INK_2, fontsize=8.5, annotation_clip=False,
                    arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6, shrinkA=1, shrinkB=4) if moved else None)


def num(v: float, spec: str = ".1f") -> str:
    """A number for display, with a true minus sign."""
    return format(v, spec).replace("-", "−")


def plain_log_ticks(ax, axis: str, ticks) -> None:
    """Plain-number tick labels on a log axis (0.1, 1, 10, 1,000), no minor ticks."""
    labels = [f"{t:,.0f}" if float(t).is_integer() else f"{t:g}" for t in ticks]
    if axis == "x":
        ax.set_xticks(ticks)
        ax.set_xticklabels(labels)
    else:
        ax.set_yticks(ticks)
        ax.set_yticklabels(labels)
    ax.minorticks_off()


def thousands(ax, axis="x"):
    """Tick labels in full with thousands separators (1,000 / 2,000)."""
    from matplotlib.ticker import FuncFormatter

    fmt = FuncFormatter(lambda v, _: f"{v:,.0f}".replace("-", "−") if abs(v) >= 1 or v == 0 else f"{v:g}")
    (ax.xaxis if axis == "x" else ax.yaxis).set_major_formatter(fmt)


def legend(ax, loc="best", title=None, ncol=1, handles=None, labels=None, **kw):
    if handles is not None:
        return ax.legend(handles, labels, loc=loc, title=title, ncol=ncol, handlelength=1.6, borderaxespad=0.3, **kw)
    return ax.legend(loc=loc, title=title, ncol=ncol, handlelength=1.6, borderaxespad=0.3, **kw)


def key(colour, marker="o", line=True):
    """A legend handle for a series drawn in pieces (stems, strips)."""
    from matplotlib.lines import Line2D

    return Line2D([0], [0], color=colour if line else "none", lw=LW, marker=marker, markersize=MS,
                  markerfacecolor=colour, markeredgecolor=SURFACE, markeredgewidth=1.3)


def ref_key(colour=INK_2, lw=1.0):
    from matplotlib.lines import Line2D

    return Line2D([0], [0], color=colour, lw=lw)


def source(*runs) -> str:
    """Footer text: the experiments and run folders a figure was drawn from."""
    return "Source: " + "; ".join(f"{name} results/{h}" for name, h in runs)
