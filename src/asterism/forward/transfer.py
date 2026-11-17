"""The true hardware as a transfer over the nominal steering.

The estimator's operator is built from an aperture, a wavelength and a focal depth that are
never exactly the true ones. Writing the true steering as

    a_true_m(x) = T_m(x) a_nominal_m(x),        T = a_true / a_nominal,

turns any such difference into a per-element complex gain that varies with the lateral
position -- which is what ``skull.GainField`` already is. ``op_nominal.with_gains(field)`` is
then the operator of the true hardware (K, dK/dx, response, gram and everything built on them)
with no second operator class, and the screen of the skull is one more factor
(:meth:`TransferField.compose`). A transfer may equally come from elsewhere: a wave solver's
field over its own homogeneous reference, a measured table.

T is what gets interpolated, never the steering. At 2 MHz the steering phase turns by up to
0.5 rad between nodes 100 um apart (k sin(theta) dx), while T varies over millimetres: a 30 um
element displacement turns it by 6e-6 rad per um, a 0.5 % wavelength error by 1e-5. A cubic
spline through T on the operator's own nodes is exact at the nodes and good to round-off
between them; a spline through the steering would not be.

The splines are built once per field and cached. ``GainField.from_samples`` rebuilds its own on
every call, which is nothing for five pilots and far too much for a 1200-node table that the
fit reads at every evaluation.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import numpy as np
from scipy.interpolate import CubicSpline

from ..geometry.array import Aperture
from ..units import Quantity, amplitude_ratio_from_db, quantities
from .skull import GainField, PhaseScreen


@dataclass(frozen=True)
class TransferField(GainField):
    """Per-element complex transfer tabulated on lateral nodes: T[m, j] at x_j.

    A :class:`GainField` whose ``samples`` are the table, (x (J,), T_tx (J, M), T_rx (J, Q)),
    so everything the harness does to a sampled screen works on it unchanged
    (``Operator.with_gains``, ``validate.heldout.restrict_rx``, the self-calibration's
    rescaling). Between nodes the field is the cubic spline through the table (not-a-knot;
    natural below four nodes); beyond the outer nodes the value is held and its slope is zero,
    so a position outside the table is never extrapolated.
    """

    def __post_init__(self):
        if self.samples is None:
            raise ValueError("a TransferField is a table: build it with from_table (or from_samples)")

    @classmethod
    def from_table(cls, x_um, T_tx, T_rx=None) -> "TransferField":
        """``T_tx`` (M, J) and ``T_rx`` (Q, J): the transfer of every element at the nodes
        ``x_um`` (J,), strictly increasing. ``T_rx`` None takes ``T_tx`` (one aperture both ways)."""
        x = np.asarray(x_um, dtype=float).reshape(-1)
        T_tx = np.asarray(T_tx, dtype=complex)
        T_rx = T_tx if T_rx is None else np.asarray(T_rx, dtype=complex)
        for name, T in (("T_tx", T_tx), ("T_rx", T_rx)):
            if T.ndim != 2 or T.shape[1] != x.size:
                raise ValueError(f"{name} must be (elements, {x.size} nodes); got {T.shape}")
            if not np.all(np.isfinite(T)):
                raise ValueError(f"{name} holds a value that is not finite")
        if x.size > 1 and not np.all(np.diff(x) > 0):
            raise ValueError("the nodes x_um must increase strictly")
        return cls.from_samples(x, T_tx.T, T_rx.T)

    # -- the table -----------------------------------------------------------------
    @property
    def nodes_um(self) -> np.ndarray:
        return self.samples[0]

    @property
    def table(self) -> tuple:
        """((M, J), (Q, J)): the tabulated transfer, element by node."""
        return self.samples[1].T, self.samples[2].T

    @cached_property
    def _spline_pair(self):
        x, t_tx, t_rx = self.samples
        if x.size < 2:
            return None
        kind = "not-a-knot" if x.size >= 4 else "natural"
        return CubicSpline(x, t_tx, bc_type=kind), CubicSpline(x, t_rx, bc_type=kind)

    def _splines(self):
        """(transmit, receive) complex splines over the nodes, built on first use and kept."""
        return self._spline_pair

    def _clip(self, x):
        return np.clip(x, self.samples[0][0], self.samples[0][-1])

    # -- what Operator reads from a gain field ---------------------------------------
    def on_grid(self, grid_um) -> tuple:
        """((M, N), (Q, N)) transfer at every point of ``grid_um``."""
        x = np.atleast_1d(np.asarray(grid_um, dtype=float))
        s = self._splines()
        if s is None:
            return (np.tile(self.base_tx[:, None], (1, x.size)), np.tile(self.base_rx[:, None], (1, x.size)))
        xc = self._clip(x)
        return np.ascontiguousarray(s[0](xc).T), np.ascontiguousarray(s[1](xc).T)

    def at(self, x_um: float) -> tuple:
        s = self._splines()
        if s is None:
            return self.base_tx, self.base_rx
        xc = float(self._clip(float(x_um)))
        return s[0](xc), s[1](xc)

    def d_dx(self, x_um: float) -> tuple:
        """(dT_tx/dx (M,), dT_rx/dx (Q,)) per um; zero where the value is held."""
        s = self._splines()
        x = float(x_um)
        if s is None or not self.samples[0][0] <= x <= self.samples[0][-1]:
            return np.zeros_like(self.base_tx), np.zeros_like(self.base_rx)
        return s[0](x, 1), s[1](x, 1)

    # -- new fields from this one ------------------------------------------------------
    def perturbed(self, eps: float, e_tx: np.ndarray, e_rx: np.ndarray) -> "TransferField":
        """The estimator's copy: every element's transfer off by (1 + eps e), at all nodes."""
        x, t_tx, t_rx = self.samples
        return type(self).from_samples(x, t_tx * (1 + eps * np.asarray(e_tx))[None, :],
                                       t_rx * (1 + eps * np.asarray(e_rx))[None, :])

    def compose(self, screen, screen_rx=None) -> "TransferField":
        """The product of this transfer and a screen, tabulated on this field's nodes.

        ``screen`` is a ``skull.PhaseScreen`` of one patch, any ``GainField`` (constant, modes,
        samples, another transfer: read at these nodes), or a (M,) vector of transmit gains
        with ``screen_rx`` the (Q,) receive gains; a side given as None is left as it is. The
        product of the tables is exact for a screen that is constant across the ROI; for one
        that varies it is as good as the nodes resolve that screen, as for T itself.
        """
        x, t_tx, t_rx = self.samples
        if isinstance(screen, (PhaseScreen, GainField)):
            if screen_rx is not None:
                raise ValueError("compose: a screen object carries both sides; screen_rx must be None")
            if isinstance(screen, PhaseScreen):
                if screen.n_patches != 1:
                    raise ValueError("compose: a PhaseScreen of one patch only; a screen that varies is a GainField")
                g_tx, g_rx = screen.gain_tx, screen.gain_rx                     # (1, M), (1, Q)
            else:
                g_tx, g_rx = (g.T for g in screen.on_grid(x))                   # (J, M), (J, Q)
        else:
            g_tx = None if screen is None else np.asarray(screen, dtype=complex).reshape(1, -1)
            g_rx = None if screen_rx is None else np.asarray(screen_rx, dtype=complex).reshape(1, -1)
        for name, g, t in (("transmit", g_tx, t_tx), ("receive", g_rx, t_rx)):
            if g is not None and g.shape[1] != t.shape[1]:
                raise ValueError(f"compose: {g.shape[1]} {name} gains for {t.shape[1]} elements")
        return type(self).from_samples(x, t_tx if g_tx is None else t_tx * g_tx, t_rx if g_rx is None else t_rx * g_rx)


def _paths(aperture: Aperture, x_um: np.ndarray, z_um: float) -> tuple:
    """((M, J) element-to-point distance in um, (M, J) cosine to the element normal) for the
    points (x_j, 0, z): the geometry of ``steering.steering_matrix``, written the same way."""
    pos = aperture.positions.to("um").magnitude
    pts = np.zeros((x_um.size, 3))
    pts[:, 0] = x_um
    pts[:, 2] = z_um
    d = pts[None, :, :] - pos[:, None, :]
    dist = np.linalg.norm(d, axis=2)
    if np.any(dist == 0):
        raise ValueError("a point coincides with an element")
    return dist, np.einsum("mnj,mj->mn", d, aperture.normals) / dist


@quantities(lam_true="[length]", z_true="[length]", lam_nominal="[length]", z_nominal="[length]",
            element_width="[length]")
def transfer_from_steering(
    ap_true: Aperture,
    lam_true: Quantity,
    z_true: Quantity,
    ap_nominal: Aperture,
    lam_nominal: Quantity,
    z_nominal: Quantity,
    x_um,
    *,
    element_width: Quantity | None = None,
    attenuation_db_per_cm: float = 0.0,
) -> np.ndarray:
    """(M, J) T[m, j] = a_true_m(x_j) / a_nominal_m(x_j): the steering of the true hardware
    (aperture, wavelength, depth of the source plane) over the steering the estimator assumes,
    at the lateral nodes ``x_um`` (um). Both are ``forward.steering``'s: exp(-i k d) cos(theta) / d.

    The ratio is formed from the path difference, exp(-i (k_t d_t - k_n d_n)) (d_n / d_t)
    (cos_t / cos_n), not by dividing two steering matrices: identical hardware gives exactly 1.

    Two things the true hardware has and that steering model does not, off by default:

    ``element_width``          an element that wide is not a point: its response falls off as
                               sinc(width sin(theta) / lam_true) on top of the cos(theta).
    ``attenuation_db_per_cm``  amplitude loss along the one-way path, in dB per cm, counted
                               from the path of length ``z_true`` (a loss common to every element
                               and position is the source's amplitude, not an operator error).

    Raises where the nominal steering vanishes (an element that does not see a node): there is
    no ratio there.
    """
    x = np.asarray(x_um, dtype=float).reshape(-1)
    if ap_true.n_elements != ap_nominal.n_elements:
        raise ValueError(f"{ap_true.n_elements} true elements against {ap_nominal.n_elements} nominal ones")
    z_t, z_n = float(z_true.to("um").magnitude), float(z_nominal.to("um").magnitude)
    d_t, cos_t = _paths(ap_true, x, z_t)
    d_n, cos_n = _paths(ap_nominal, x, z_n)
    if np.any(cos_n <= 0):
        raise ValueError("the nominal steering vanishes at a node (an element that does not face it): no ratio exists")
    k_t = 2 * np.pi / float(lam_true.to("um").magnitude)
    k_n = 2 * np.pi / float(lam_nominal.to("um").magnitude)
    T = (d_n / d_t) * (np.clip(cos_t, 0.0, None) / cos_n) * np.exp(-1j * (k_t * d_t - k_n * d_n))
    if element_width is not None:
        sin_t = np.sqrt(np.clip(1.0 - cos_t**2, 0.0, None))
        T = T * np.sinc(float((element_width / lam_true).to("dimensionless").magnitude) * sin_t)
    if attenuation_db_per_cm:
        T = T * amplitude_ratio_from_db(-float(attenuation_db_per_cm) * (d_t - z_t) * 1e-4)
    return T
