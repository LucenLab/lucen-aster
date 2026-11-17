"""Measured PSF: two-way FWHM, sidelobe floor, k-support.

Every configuration reports a MEASURED ``w_2way`` from here and the reporting
layer uses it, never the formula (spec 2.2). At NA 0.85 the paraxial
expression gives 231 um; the non-paraxial two-way response measures 437 um on the helmet line (E1).
The discrepancy is recorded on the report, not hidden.

The sidelobe floor beyond 3w matters more than it looks: the spec expected
-12 dB for a 128-element random sparse aperture and argued it governs peel
depth more tightly than SNR does, because every primitive not yet peeled leaks
its sidelobes into every fit (spec 4.3). E1 measures -30.5 dB at the patch
(128 elements over 25 mm is quarter-wavelength pitch: dense, not sparse).

``k_support`` is the formula 2NA/lam. E1 is built and adopted no measured
definition (it reports the same formula as ``k_max_cpmm``), so
``k_support_measured`` is None. That is deliberate: a half-measured number
is worse than a labelled formula.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..geometry.array import Aperture
from ..geometry.na import k_max, w_paraxial
from ..units import Q_, Quantity, db_from_amplitude_ratio, quantities
from .steering import steering_matrix, steering_vector


@dataclass(frozen=True)
class PSFReport:
    w_2way: Quantity                      # measured two-way FWHM [length]
    w_paraxial: Quantity                  # 0.51 lam / 2NA -- cross-check only
    paraxial_discrepancy: float           # w_2way / w_paraxial
    sidelobe_floor_db: float              # max beyond 3 w_2way, amplitude dB re mainlobe
    k_support: Quantity                   # 2NA/lam (the formula; no measured definition was adopted)
    k_support_measured: Quantity | None   # always None
    profile: np.ndarray                   # normalised |two-way response| on grid
    grid: Quantity                        # lateral grid [length]


def _fwhm(x: np.ndarray, y: np.ndarray) -> float:
    """Full width at half maximum of a unimodal profile, linearly interpolated."""
    i0 = int(np.argmax(y))
    half = y[i0] / 2

    def cross(idx_range):
        prev = i0
        for i in idx_range:
            if y[i] < half:
                # interpolate between prev (>= half) and i (< half)
                t = (y[prev] - half) / (y[prev] - y[i])
                return x[prev] + t * (x[i] - x[prev])
            prev = i
        raise ValueError("profile never falls below half maximum inside the grid")

    return float(cross(range(i0 + 1, len(y))) - cross(range(i0 - 1, -1, -1)))


@quantities(focus="[length]", lam="[length]", grid="[length]")
def measure_psf(
    aperture_tx: Aperture,
    aperture_rx: Aperture,
    focus: Quantity,
    lam: Quantity,
    grid: Quantity,
    na: float,
) -> PSFReport:
    """Two-way lateral response through ``focus`` along ``grid`` (1-D lateral offsets).

    profile(x) = |<Y(r0), Y(r0 + x e_x)>| / ||Y(r0)||^2
               = |a_tx0^H a_tx(x)| |a_rx0^H a_rx(x)| / (||a_tx0||^2 ||a_rx0||^2)
    """
    r0 = np.asarray(focus.to("um").magnitude, dtype=float).reshape(3)
    gx = np.asarray(grid.to("um").magnitude, dtype=float).reshape(-1)
    pts = np.tile(r0, (gx.size, 1))
    pts[:, 0] += gx

    a_tx0 = steering_vector(aperture_tx, focus, lam)
    a_rx0 = steering_vector(aperture_rx, focus, lam)
    A_tx = steering_matrix(aperture_tx, Q_(pts, "um"), lam)
    A_rx = steering_matrix(aperture_rx, Q_(pts, "um"), lam)
    prof = np.abs(a_tx0.conj() @ A_tx) * np.abs(a_rx0.conj() @ A_rx)
    prof = prof / (np.vdot(a_tx0, a_tx0).real * np.vdot(a_rx0, a_rx0).real)

    w = _fwhm(gx, prof)
    x_peak = gx[int(np.argmax(prof))]
    outside = np.abs(gx - x_peak) > 3 * w
    floor_db = float(db_from_amplitude_ratio(prof[outside].max())) if outside.any() else float("nan")

    w_q = Q_(w, "um")
    w_par = w_paraxial(lam, na)
    return PSFReport(
        w_2way=w_q,
        w_paraxial=w_par,
        paraxial_discrepancy=float((w_q / w_par).to("dimensionless").magnitude),
        sidelobe_floor_db=floor_db,
        k_support=k_max(lam, na),
        k_support_measured=None,
        profile=prof,
        grid=grid,
    )
