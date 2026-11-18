"""Figures for docs/FINDINGS.md, one function per figure, each drawn from committed results.

Each function takes the results root and an output directory and returns the PNG it wrote.
Runs are found the way the tables find them (:func:`asterism.report.tables.pick`: the newest
run of a config that ``results/SUPERSEDED.yaml`` does not replace); a figure whose run does
not exist raises ``FileNotFoundError`` rather than drawing an empty frame. The house style is
in :mod:`.style`.

    python -m asterism.report.figures [--results results] [--out docs/figures] [names...]
"""

from __future__ import annotations

from .calibration import fig_calibration_chain, fig_skull_screen, fig_skull_unknowns
from .clutter import fig_clutter_coherence, fig_learned_null, fig_physiology, fig_speckle_null
from .depth import (
    fig_algorithm_variants,
    fig_depth_vs_snr,
    fig_gamma_sensitivity,
    fig_one_peel_anatomy,
    fig_psf_profiles,
    fig_tissue_ladder,
)
from .geometry import fig_border_precision, fig_depth_offset, fig_tissue_feature
from .rehearsal import fig_rehearsal, fig_snr_budget

FIGURES = (
    fig_psf_profiles, fig_depth_vs_snr, fig_gamma_sensitivity, fig_algorithm_variants, fig_one_peel_anatomy,
    fig_tissue_ladder, fig_snr_budget, fig_speckle_null, fig_clutter_coherence, fig_learned_null, fig_physiology,
    fig_tissue_feature, fig_calibration_chain, fig_skull_screen, fig_skull_unknowns, fig_depth_offset,
    fig_border_precision, fig_rehearsal,
)


def main(argv=None) -> int:
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description="Draw the figures of docs/FINDINGS.md from results/.")
    parser.add_argument("--results", default="results")
    parser.add_argument("--out", default="docs/figures")
    parser.add_argument("names", nargs="*", help="figure names without the fig_ prefix (default: all)")
    args = parser.parse_args(argv)
    chosen = [fn for fn in FIGURES if not args.names or fn.__name__.removeprefix("fig_") in args.names]
    missing = 0
    for fn in chosen:
        try:
            print(fn(Path(args.results), Path(args.out)))
        except FileNotFoundError as e:
            missing += 1
            print(f"{fn.__name__}: {e}")
    return 1 if missing else 0
