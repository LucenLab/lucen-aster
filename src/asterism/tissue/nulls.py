"""Clutter nulls for a medium with speckle (docs/design/measurement_chain.md, sections 2.4 and 7.3).

A smooth displacement of diffuse scatterers is not band-limited in the matrix, so the null the
harness builds from the band limit alone removes about 1 dB of it. For a fixed set of
scatterers the clutter still fills only as many dimensions as it has modes; which ones depends
on the scatterers. Three ways to find them:

``carrier_whitener``  the modes riding on a reflectivity estimated from the resting matrix
                      (``carrier_fields``: least squares, or the matched-filter image)
``learned_whitener``  the leading singular vectors of the changes other clutter fields make on
                      the same scatterers: no model at all, only the number of modes
the scatterers known  ``medium.linear_change`` per mode, then ``whiten.from_clutter_basis``

``ensemble_energies`` is the closed form for a white reflectivity that the drawn media are
checked against.
"""

from __future__ import annotations

import numpy as np

from asterism.estimator import detect
from asterism.estimator.whiten import Whitener, from_clutter_basis, null_cost_db
from asterism.synth.scatter import Scatterers, displaced
from asterism.units import db_from_amplitude_ratio

from .medium import axial, direct_matrix

DB_CAP = 400.0                 # a null that leaves exactly nothing reads this many dB


def ratio_db(ratio: float) -> float:
    return float(db_from_amplitude_ratio(ratio)) if ratio > 0 else -DB_CAP


def rejection_db(W, dY: np.ndarray) -> float:
    """20 log10(|dY| / |P dY|): how far below itself a null leaves a matrix."""
    return float(min(-ratio_db(float(np.linalg.norm(W.apply(dY)) / np.linalg.norm(dY))), DB_CAP))


def carrier_fields(Y0: np.ndarray, op, eig: tuple, rconds: list) -> dict:
    """Reflectivity per um on the operator grid, estimated from the rest-frame matrix:
    ``das`` the matched-filter image <E_j, Y0> / (dx |E_j|**2); ``ls_<rcond>`` the minimum-norm
    least-squares solution of Y0 = sum_j c_j dx E_j, eigenvalues of the Gram below
    rcond * largest dropped."""
    eps = detect.point_evidence(op, Y0)                              # <E_j, Y0>
    lam_, V = eig
    out = {"das": (eps / (np.real(np.diag(op.gram)) * op.dx), op.n_nodes)}
    for rc in rconds:
        keep = lam_ > float(rc) * lam_[-1]
        out[f"ls_{float(rc):.0e}"] = ((V[:, keep] / lam_[keep]) @ (V[:, keep].conj().T @ eps) / op.dx, int(keep.sum()))
    return out


def carrier_whitener(carrier: np.ndarray, opD, modes: np.ndarray, n_signal_modes: float):
    """The null spanned by sum_j carrier_j mode_n(x_j) dx dE_j: the clutter modes riding on an
    estimated reflectivity, through the displacement kernel."""
    basis = np.stack([opD.response(carrier * m).reshape(-1) for m in modes], axis=1)
    return from_clutter_basis(basis, opD.shape, n_signal_modes)


def basis_coefficients(operator, W) -> np.ndarray:
    """(N, Nc) <B_k, E_j> for every node j and basis column k of ``W`` (as detect computes them)."""
    M, Q = operator.shape
    Bc = W.basis_H.reshape(-1, M, Q)
    T = np.einsum("kmq,mj->kqj", Bc, operator.A_tx)
    return np.einsum("kqj,qj->jk", T, operator.A_rx)


def ensemble_energies(opD, W, weights: np.ndarray) -> tuple:
    """(E|dY|**2, E|P dY|**2) in closed form for a white reflectivity of unit variance per um on
    the line, dY = sum_s chi_s u_s D(x_s):

        E|dY|**2 = sum_j u_j**2 |D_j|**2 dx,      E|P dY|**2 = sum_j u_j**2 |P D_j|**2 dx

    over the nodes (``weights`` = u_j**2 in nm**2). No scatterer is drawn: this is the second way
    the diffuse rejection is computed, and it also fixes the absolute level of the first."""
    hi, lo = opD.plus, opD.minus
    two_h = 2.0 * float(opD.h.to("nm").magnitude)

    def n2(o):
        return np.sum(np.abs(o.A_tx) ** 2, axis=0) * np.sum(np.abs(o.A_rx) ** 2, axis=0)

    # |D_j|**2 from the three norms: the difference keeps 4e-8 of them, so 2e-9 relative is left
    cross = np.sum(hi.A_tx.conj() * lo.A_tx, axis=0) * np.sum(hi.A_rx.conj() * lo.A_rx, axis=0)
    q = (n2(hi) + n2(lo) - 2.0 * np.real(cross)) / two_h**2
    C = (basis_coefficients(hi, W) - basis_coefficients(lo, W)) / two_h
    p = q - np.sum(np.abs(C) ** 2, axis=1)
    w = np.asarray(weights, dtype=float) * opD.dx
    return float(np.sum(w * q)), float(np.sum(w * p))


def learned_whitener(ap, lam, medium: Scatterers, displacements: list, n_modes: int, g_tx, g_rx, n_signal: float) -> tuple:
    """(null, s[n_modes] / s[0]): the null a receiver could learn without a model. Each entry
    of ``displacements`` is one block's clutter on the same scatterers; the changes they make
    (exact, one-sided, from ``forward.steering``) are stacked and the ``n_modes`` leading left
    singular vectors kept. No reflectivity, kernel or band limit is given to it, only the
    number of modes. The second number is how far the stack is from rank ``n_modes``."""
    rest = direct_matrix(ap, lam, medium, g_tx, g_rx)
    cols = np.stack([(direct_matrix(ap, lam, displaced(medium, axial(u)), g_tx, g_rx) - rest).reshape(-1)
                     for u in displacements], axis=1)
    U, sv, _ = np.linalg.svd(cols, full_matrices=False)
    W = Whitener(basis=U[:, :n_modes], shape=rest.shape, null_cost_db=null_cost_db(n_modes, n_signal),
                 n_signal_modes=float(n_signal), n_base_modes=int(n_modes))
    return W, float(sv[n_modes] / sv[0]) if sv.size > n_modes else 0.0
