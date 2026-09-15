"""Publication figures, one function per figure, each from a results directory."""

from __future__ import annotations

from pathlib import Path

from .. import NotBuiltYet


def fig_psf_profiles(results: Path, out: Path) -> Path:
    """E1: two-way profiles at the four operating points, measured w vs paraxial."""
    raise NotBuiltYet("report.figures.fig_psf_profiles", step=6)


def fig_depth_vs_snr(results: Path, out: Path) -> Path:
    """E3: ell_realised vs rho_agg per gamma, with the 12.04 and 6.02 dB/octave lines."""
    raise NotBuiltYet("report.figures.fig_depth_vs_snr", step=6)


def fig_gamma_sensitivity(results: Path, out: Path) -> Path:
    """E4: instrument floor vs gamma with the volume-scaling band shaded."""
    raise NotBuiltYet("report.figures.fig_gamma_sensitivity", step=6)


def fig_algorithm_variants(results: Path, out: Path) -> Path:
    """E5: greedy vs refit vs oracle-position; gap attributed to a named cause."""
    raise NotBuiltYet("report.figures.fig_algorithm_variants", step=6)


def fig_one_peel_anatomy(results: Path, out: Path) -> Path:
    """Notebook 02 as a figure: residual, evidence map, fit, subtraction, orthogonality."""
    raise NotBuiltYet("report.figures.fig_one_peel_anatomy", step=6)
