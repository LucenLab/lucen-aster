"""Measured two-way width in the plane: the largest FWHM over lateral directions.

In 1-D "w" is one number per position: the full width at half maximum of the two-way response
along the line (forward/psf.py). In the plane the mainlobe is an ellipse -- round on axis for
a disc aperture, stretched radially off axis as the aperture foreshortens -- and the
separation rule, the isolation annulus and the w/10 tolerance of a correct peel all need one
width. It is taken as the LARGEST of the widths along ``n_directions`` equally spaced lateral
directions through the point (x, the diagonal, y, the anti-diagonal for four), which is the
conservative choice for a separation rule. For a filled disc of diameter D the two-way
amplitude response is (2 J1(v) / v)**2, v = pi D r / (lam z), FWHM 1.029 lam z / D: 1.26 mm at
the patch operating point, against 0.886 lam z / D = 1.08 mm for the 1-D line aperture.

The sidelobe floor is read on the same cuts (beyond 3 w): a 1-D proxy for a 2-D quantity.
"""

from __future__ import annotations

import numpy as np

from ..geometry.array import Aperture
from ..units import Q_, Quantity, db_from_amplitude_ratio, quantities
from .psf import _fwhm
from .steering import steering_matrix, steering_vector


@quantities(focus="[length]", lam="[length]", half_width="[length]")
def two_way_width(aperture_tx: Aperture, aperture_rx: Aperture, focus: Quantity, lam: Quantity,
                  half_width: Quantity, *, n_points: int = 2401, n_directions: int = 4) -> dict:
    """Two-way FWHM through ``focus`` (3,) along ``n_directions`` lateral directions.

    profile(s) = |<Y(r0), Y(r0 + s e)>| / ||Y(r0)||**2 on ``n_points`` offsets in
    [-half_width, half_width]. Returns ``w`` (the largest width, a Quantity), the width per
    direction, the directions in degrees and the largest sidelobe beyond 3 w on any cut.
    """
    r0 = np.asarray(focus.to("um").magnitude, dtype=float).reshape(3)
    s = np.linspace(-1.0, 1.0, int(n_points)) * float(half_width.to("um").magnitude)
    a_tx0 = steering_vector(aperture_tx, focus, lam)
    a_rx0 = steering_vector(aperture_rx, focus, lam)
    norm = np.vdot(a_tx0, a_tx0).real * np.vdot(a_rx0, a_rx0).real
    widths, floors, angles = [], [], []
    for d in range(int(n_directions)):
        ang = np.pi * d / int(n_directions)
        pts = np.tile(r0, (s.size, 1))
        pts[:, 0] += s * np.cos(ang)
        pts[:, 1] += s * np.sin(ang)
        A_tx = steering_matrix(aperture_tx, Q_(pts, "um"), lam)
        A_rx = steering_matrix(aperture_rx, Q_(pts, "um"), lam)
        prof = np.abs(a_tx0.conj() @ A_tx) * np.abs(a_rx0.conj() @ A_rx) / norm
        w = _fwhm(s, prof)
        outside = np.abs(s - s[int(np.argmax(prof))]) > 3 * w
        widths.append(float(w))
        floors.append(float(db_from_amplitude_ratio(prof[outside].max())) if outside.any() else float("nan"))
        angles.append(float(np.degrees(ang)))
    return {"w": Q_(float(max(widths)), "um"), "w_by_direction_um": widths, "directions_deg": angles,
            "sidelobe_floor_db": float(np.nanmax(floors)) if np.any(np.isfinite(floors)) else float("nan")}
