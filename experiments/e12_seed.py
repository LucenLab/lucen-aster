"""E12, speckle: what breaks when a displacement moves scatterers instead of being a source.
Findings, no pass bar (docs/measurement_chain.md, questions (b) and (c)).

Per seed (one screen, one clutter field, one diffuse medium; draw order: screen, field,
scatterers, dither), everything through the channel path -- synthesised traces, gated
front end, on minus off:

``point``    a unit scatterer moved axially by ``synth.shift_nm`` at each ``synth.positions_mm``,
             fitted by ``fit.profile_likelihood`` with the point template (``Operator``) and with
             the displacement template (``DisplacementOperator``), both inside the existing
             null. sigma is the scatterer's own nulled change over rho_agg, so the residue is in
             the sigma of a level-0 source at the operating SNR. Reported: residue norm, and the
             peak of the residue's evidence map (what the peel's gate reads). A lateral shift of
             the same size is set beside it: how much weaker, and how much of it the point
             template can hold.
``clutter``  a band-limited displacement field of ``clutter.amplitude_nm`` on a uniform sheet
             and on diffuse random scatterers. Rejection 20 log10(|dY| / |P dY|) by
               existing        ``whiten.build_whitener`` on the point operator (the harness's null)
               displacement    the same on the displacement kernel (right kernel, uniform carrier)
               carrier_ls      modes times the least-squares reflectivity estimated from the
                               measured rest-frame matrix, through the displacement kernel
               carrier_das     the same with the delay-and-sum (matched-filter) image as carrier
               carrier_known   the same with the true scatterers: the ceiling, diffuse only
               learned         the leading singular vectors of ``observable.learned_blocks``
                               other clutter fields on the same scatterers: what a receiver could
                               learn from block-to-block clutter with no model at all
             Each null also reports what it costs a displaced on-axis scatterer and where the
             clutter it leaves stands against that scatterer (a level ratio that is a
             convention: measurement_chain section 3) and against a piece of the same medium
             ``synth.active_width_um`` wide moved by the same displacement (no convention: a
             source made of what the clutter is made of).
             Cross-checks, because this is the result that matters: (1) the same matrices from
             ``forward.steering`` at one frequency, which shares nothing with the synthesiser or
             the front end -- every rejection is computed on both; (2) for the diffuse medium,
             the closed-form ensemble expectation E|P dY|**2 / E|dY|**2 of a white reflectivity,
             from the kernel and the null alone, in absolute energies as well as in dB (a mean of
             ratios is not a ratio of means); (3) the linear kernel, which isolates the
             quadratic term of a one-sided on/off pair, and the same displacement as a
             symmetric pair (+-u/2 about rest), in which that term cancels.
``adc``      an ``acquisition.adc_bits`` ADC on the traces of the on-axis scatterer, full scale
             ``adc_backoff_db`` above the echo peak: ``undithered`` (deterministic: every frame
             is the same, so averaging changes nothing); ``dithered_mean``, the limit of many
             frames with Gaussian dither (the ADC's mean transfer curve, exact); ``dithered``,
             ``adc_pairs`` on/off pairs drawn, against the noise the front end predicts.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from asterism.acquisition import frontend
from asterism.estimator import detect, fit
from asterism.estimator.whiten import Whitener, build_whitener, from_clutter_basis, null_cost_db
from asterism.forward.clutter import band_modes, mode_count_1d, sample_field
from asterism.forward.displacement import DisplacementOperator
from asterism.forward.primitives import Centroid
from asterism.forward.skull import sample_screen
from asterism.geometry.na import k_max
from asterism.synth.scatter import Scatterers, diffuse, displaced, isolated, sheet
from asterism.units import Q_, Quantity, amplitude_ratio_from_db, db_from_amplitude_ratio

from .channel_data import (acquisition, channel_matrix, channel_traces, demodulate, direct_matrix, entry_sigma, field_at,
                           modes_at)
from .forward_data import acoustics, build_aperture, operator_for

DB_CAP = 400.0                 # a null that leaves exactly nothing reads this many dB


def _rel(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def _db(ratio: float) -> float:
    return float(db_from_amplitude_ratio(ratio)) if ratio > 0 else -DB_CAP


def rejection_db(W, dY: np.ndarray) -> float:
    """20 log10(|dY| / |P dY|): how far below itself a null leaves a matrix."""
    return float(min(-_db(float(np.linalg.norm(W.apply(dY)) / np.linalg.norm(dY))), DB_CAP))


def _outside(template: np.ndarray, Y: np.ndarray) -> float:
    """Relative norm of the part of ``Y`` that a complex multiple of ``template`` cannot hold."""
    c = abs(np.vdot(template, Y)) / (np.linalg.norm(template) * np.linalg.norm(Y))
    return float(np.sqrt(max(0.0, 1.0 - c**2)))


def _axial(u_nm) -> Quantity:
    """An axial displacement in nm as the (3,) or (S, 3) vector ``synth.scatter.displaced`` takes."""
    u = np.atleast_1d(np.asarray(u_nm, dtype=float))
    d = np.zeros((u.size, 3))
    d[:, 2] = u
    return Q_(d[0] if u.size == 1 else d, "nm")


def linear_change(ap, lam, medium: Scatterers, weight, h_nm: float, g_tx, g_rx) -> np.ndarray:
    """sum_s chi_s weight_s dE(r_s)/dz per nm: the part of a displacement's matrix change that is
    linear in it, as a central difference of ``forward.steering`` at +-h (no synthesiser)."""
    w = Scatterers(medium.positions, np.asarray(medium.chi) * np.asarray(weight))
    return (direct_matrix(ap, lam, displaced(w, _axial(h_nm)), g_tx, g_rx)
            - direct_matrix(ap, lam, displaced(w, _axial(-h_nm)), g_tx, g_rx)) / (2.0 * h_nm)


# -- (i) a displaced point scatterer -----------------------------------------------------------

def point_arm(acq, op, opD, W, lam, x_um: float, shift_nm: float, rho: float, gate_db: float) -> tuple:
    """(record, dY) for a unit scatterer at ``x_um`` moved axially by ``shift_nm``."""
    ap, z, grid = op.aperture_tx, op.focal_depth, Q_(op.grid, "um")
    g_tx, g_rx = op.gain_tx, op.gain_rx
    rest = isolated(Q_(x_um, "um"), z)
    moved = displaced(rest, _axial(shift_nm))
    Y0 = channel_matrix(acq, ap, rest, g_tx, g_rx)
    dY = frontend.lock_in(np.stack([Y0, channel_matrix(acq, ap, moved, g_tx, g_rx)]), [0.0, 1.0])
    direct = direct_matrix(ap, lam, moved, g_tx, g_rx) - direct_matrix(ap, lam, rest, g_tx, g_rx)
    s = np.linalg.svd(dY, compute_uv=False)
    r = W.apply(dY)
    sigma = float(np.linalg.norm(r)) / rho
    node = float(op.grid[int(np.argmin(np.abs(op.grid - x_um)))])
    cand = detect.Candidate(Q_(node, "um"), rho, "centroid")
    out = {"x_mm": x_um / 1000.0,
           "cross_check_rel": _rel(dY, direct),
           "change_over_rest": float(np.linalg.norm(dY) / np.linalg.norm(Y0)),
           "s2_over_s1": float(s[1] / s[0]), "s3_over_s1": float(s[2] / s[0]),
           "null_loss_db": _db(float(np.linalg.norm(r) / np.linalg.norm(dY))),
           "mismatch_at_truth": _outside(op.point_response(x_um), dY)}
    for name, operator in (("point", op), ("displacement", opD)):
        f = fit.profile_likelihood(r, cand, operator, W, sigma)
        res = W.apply(r - fit.nulled_model(f, operator, W))        # idempotent; keeps round-off inside the null
        peak_db = float(detect.residual_snr_db(res, op, W, grid, sigma))
        crb = float(f.position_std.to("um").magnitude)
        err = float(f.theta.x.to("um").magnitude) - x_um
        out[name] = {"residue_norm_sigma": float(np.linalg.norm(res)) / sigma,
                     "residue_rel": float(np.linalg.norm(res) / np.linalg.norm(r)),
                     "residue_peak_db": peak_db if np.isfinite(peak_db) else -DB_CAP,
                     "residue_peak_sigma": float(amplitude_ratio_from_db(peak_db)) if np.isfinite(peak_db) else 0.0,
                     "above_gate": bool(peak_db > gate_db),
                     "x_error_um": err, "crb_um": crb, "x_error_over_crb": abs(err) / crb,
                     "amplitude_abs": float(abs(f.theta.amplitude)), "converged": bool(f.converged)}
    lateral = displaced(rest, Q_([shift_nm, 0.0, 0.0], "nm"))
    dYl = channel_matrix(acq, ap, lateral, g_tx, g_rx) - Y0
    out["lateral"] = {"norm_over_axial": float(np.linalg.norm(dYl) / np.linalg.norm(dY)),
                      "outside_point_template": _outside(op.point_response(x_um), dYl),
                      "cross_check_rel": _rel(dYl, direct_matrix(ap, lam, lateral, g_tx, g_rx) - direct_matrix(ap, lam, rest, g_tx, g_rx))}
    return out, dY


# -- (ii) clutter on a sheet and on speckle ---------------------------------------------------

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


def _basis_coefficients(operator, W) -> np.ndarray:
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
    C = (_basis_coefficients(hi, W) - _basis_coefficients(lo, W)) / two_h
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
    cols = np.stack([(direct_matrix(ap, lam, displaced(medium, _axial(u)), g_tx, g_rx) - rest).reshape(-1)
                     for u in displacements], axis=1)
    U, sv, _ = np.linalg.svd(cols, full_matrices=False)
    W = Whitener(basis=U[:, :n_modes], shape=rest.shape, null_cost_db=null_cost_db(n_modes, n_signal),
                 n_signal_modes=float(n_signal), n_base_modes=int(n_modes))
    return W, float(sv[n_modes] / sv[0]) if sv.size > n_modes else 0.0


def clutter_arm(acq, op, opD, lam, medium: Scatterers, u_nm: np.ndarray, nulls: dict, eig: tuple, rconds: list,
                modes: np.ndarray, n_signal: float, dY_ref: np.ndarray, patch: tuple, extra=None, node_field=None) -> dict:
    """One medium: rest and displaced frames through the channel path, every null on the change.

    Two references say where the clutter that a null leaves stands. ``dY_ref`` is the unit
    scatterer on axis moved by the level-0 displacement. ``patch`` = (half-width in um, shift in
    nm) is a piece of this same medium, centred on axis, moved by that displacement: a source
    that is made of what the clutter is made of, so their ratio does not depend on a unit.
    ``node_field`` (the sheet only) also holds ``DisplacementOperator.response`` against the
    linear change computed from ``forward.steering``."""
    ap = op.aperture_tx
    g_tx, g_rx = op.gain_tx, op.gain_rx
    moved = displaced(medium, _axial(u_nm))
    Y0 = channel_matrix(acq, ap, medium, g_tx, g_rx)
    dY = channel_matrix(acq, ap, moved, g_tx, g_rx) - Y0
    D0 = direct_matrix(ap, lam, medium, g_tx, g_rx)
    dY_direct = direct_matrix(ap, lam, moved, g_tx, g_rx) - D0
    linear = linear_change(ap, lam, medium, u_nm, float(opD.h.to("nm").magnitude), g_tx, g_rx)
    half = 0.5 * np.asarray(u_nm, dtype=float)                  # the same displacement as +-u/2 about rest
    symmetric = (direct_matrix(ap, lam, displaced(medium, _axial(half)), g_tx, g_rx)
                 - direct_matrix(ap, lam, displaced(medium, _axial(-half)), g_tx, g_rx))

    all_nulls = dict(nulls)
    kept = {}
    for name, (carrier, n_kept) in carrier_fields(Y0, op, eig, rconds).items():
        all_nulls[f"carrier_{name}"] = carrier_whitener(carrier, opD, modes, n_signal)
        kept[f"carrier_{name}"] = n_kept
    all_nulls.update(extra or {})

    half_um, shift_nm = patch
    inside = np.abs(medium.positions.to("um").magnitude[:, 0]) <= half_um
    piece = Scatterers(Q_(medium.positions.to("um").magnitude[inside], "um"), np.asarray(medium.chi)[inside])
    dY_patch = direct_matrix(ap, lam, displaced(piece, _axial(shift_nm)), g_tx, g_rx) - direct_matrix(ap, lam, piece, g_tx, g_rx)

    def at_matched_filter(ref: np.ndarray, Wn=None) -> float:
        """Clutter power over source power at the output of the source's own matched filter:
        |<P ref, P dY>|**2 / |P ref|**4. One complex number per draw, so it is averaged as a
        power; E.1's +3.5 dB per block is this ratio at -3.5 dB."""
        t, c = (ref, dY) if Wn is None else (Wn.apply(ref), Wn.apply(dY))
        n2 = float(np.real(np.vdot(t, t)))
        return float(abs(np.vdot(t, c)) ** 2 / n2**2) if n2 > 0 else float("inf")

    out = {"n_scatterers": int(medium.n),
           "cross_check": {"rest_rel": _rel(Y0, D0), "change_rel": _rel(dY, dY_direct)},
           "symmetric_minus_one_sided_rel": _rel(symmetric, dY_direct),
           "level0_mf_clutter_power": at_matched_filter(dY_ref),
           "patch_mf_clutter_power": at_matched_filter(dY_patch),
           "change_over_rest": float(np.linalg.norm(dY) / np.linalg.norm(Y0)),
           "quadratic_term_rel": _rel(dY_direct, linear),
           "clutter_over_level0_db": _db(float(np.linalg.norm(dY) / np.linalg.norm(dY_ref))),
           "patch_scatterers": int(inside.sum()),
           "clutter_over_patch_db": _db(float(np.linalg.norm(dY) / np.linalg.norm(dY_patch))),
           "energy": float(np.real(np.vdot(dY, dY))),
           "nulls": {}}
    if node_field is not None:
        out["cross_check"]["kernel_response_rel"] = _rel(opD.response(node_field), linear)
    for name, Wn in all_nulls.items():
        left = float(np.linalg.norm(Wn.apply(dY)))
        ref = float(np.linalg.norm(Wn.apply(dY_ref)))
        ref_patch = float(np.linalg.norm(Wn.apply(dY_patch)))
        out["nulls"][name] = {"rejection_db": rejection_db(Wn, dY),
                              "rejection_direct_db": rejection_db(Wn, dY_direct),
                              "rejection_linear_db": rejection_db(Wn, linear),
                              "rejection_symmetric_db": rejection_db(Wn, symmetric),
                              "level0_mf_clutter_power": at_matched_filter(dY_ref, Wn),
                              "patch_mf_clutter_power": at_matched_filter(dY_patch, Wn),
                              "point_loss_db": _db(ref / float(np.linalg.norm(dY_ref))),
                              "leak_over_level0_db": _db(left / ref) if ref > 0 else DB_CAP,
                              "patch_loss_db": _db(ref_patch / float(np.linalg.norm(dY_patch))),
                              "leak_over_patch_db": _db(left / ref_patch) if ref_patch > 0 else DB_CAP,
                              "nulled_energy": left**2,
                              "n_modes": int(Wn.n_clutter_modes)}
        if name in kept:
            out["nulls"][name]["carrier_rank"] = kept[name]
    return out


# -- (iii) the ADC --------------------------------------------------------------------------

def _score(d: np.ndarray, truth: np.ndarray) -> dict:
    g = complex(np.vdot(truth, d) / np.vdot(truth, truth))
    return {"recovered_fraction": float(abs(g)), "gain_real": float(g.real), "gain_phase_rad": float(np.angle(g)) if g != 0 else 0.0,
            "error_rel": _rel(d, truth)}


def adc_arm(cfg: dict, acq, op, shift_nm: float, rng: np.random.Generator) -> list:
    """An on-axis unit scatterer moved by ``shift_nm`` through an ADC, per full-scale backoff."""
    aq = cfg["acquisition"]
    bits, pairs, dither = int(aq["adc_bits"]), int(aq["adc_pairs"]), float(aq["adc_dither_lsb"])
    ap, z = op.aperture_tx, op.focal_depth
    rest = isolated(Q_(0.0, "um"), z)
    tr0 = channel_traces(acq, ap, rest, op.gain_tx, op.gain_rx)
    tr1 = channel_traces(acq, ap, displaced(rest, _axial(shift_nm)), op.gain_tx, op.gain_rx)
    Y0 = demodulate(acq, tr0)
    dY = demodulate(acq, tr1) - Y0
    norm = float(np.linalg.norm(dY))
    peak = float(max(np.max(np.abs(tr0)), np.max(np.abs(tr1))))
    n_entries = float(np.sqrt(dY.size))
    rows = []
    for backoff in aq["adc_backoff_db"]:
        full = peak * float(amplitude_ratio_from_db(float(backoff)))
        step = frontend.lsb(bits, full)
        q0 = demodulate(acq, frontend.quantise(tr0, bits, full))
        plain = demodulate(acq, frontend.quantise(tr1, bits, full)) - q0
        noise_model = n_entries * entry_sigma(acq, step / np.sqrt(12.0)) * np.sqrt(2.0) / norm
        row = {"backoff_db": float(backoff), "echo_peak_lsb": peak / step,
               "shift_peak_lsb": float(np.max(np.abs(tr1 - tr0))) / step,
               "undithered": {**_score(plain, dY), "rest_error_rel": _rel(q0, Y0),
                              "error_over_quantisation_noise_model": _rel(plain, dY) / noise_model}}
        mean0 = demodulate(acq, frontend.quantise_mean(tr0, bits, full, dither * step))
        mean1 = demodulate(acq, frontend.quantise_mean(tr1, bits, full, dither * step))
        row["dithered_mean"] = {**_score(mean1 - mean0, dY), "rest_error_rel": _rel(mean0, Y0)}
        on, off = np.zeros_like(dY), np.zeros_like(dY)
        for _ in range(pairs):
            off += demodulate(acq, frontend.quantise(tr0 + rng.normal(0.0, dither * step, size=tr0.shape), bits, full))
            on += demodulate(acq, frontend.quantise(tr1 + rng.normal(0.0, dither * step, size=tr1.shape), bits, full))
        dithered = (on - off) / pairs
        predicted = n_entries * entry_sigma(acq, step * np.sqrt(dither**2 + 1.0 / 12.0)) * np.sqrt(2.0 / pairs) / norm
        row["dithered"] = {**_score(dithered, dY), "predicted_error_rel": float(predicted),
                           "error_over_predicted": _rel(dithered, dY) / float(predicted),
                           "predicted_gain_sd": float(predicted / n_entries)}
        rows.append(row)
    return rows


# -- the seed ----------------------------------------------------------------------------------

def run_seed(cfg: dict, seed: int) -> tuple:
    rng = np.random.default_rng(int(seed))
    lam, z, na = acoustics(cfg)
    ap = build_aperture(cfg, lam, z, na)
    op0 = operator_for(cfg, ap, lam, z)
    acq = acquisition(cfg)
    sy, ob = cfg["synth"], cfg["observable"]
    M, Q = op0.shape
    screen = sample_screen(1, M, Q, float(cfg["skull"]["gain_lognormal_sigma"]), rng)
    op = op0.with_gains(screen.gain_tx[0], screen.gain_rx[0])
    grid = Q_(op.grid, "um")
    k_c = Q_(float(cfg["clutter"]["k_c_cycles_per_mm"]), "cycle_per_mm")
    kmax = k_max(lam, na)
    opD = DisplacementOperator(op, h=Q_(float(ob.get("kernel_half_step_nm", 6.0)), "nm"))
    W, WD = build_whitener(op, k_c, kmax), build_whitener(opD, k_c, kmax)
    rho = float(amplitude_ratio_from_db(float(cfg["noise"]["rho_agg_db"])))
    gate_db = float(cfg["estimator"]["gate_z_db"])
    shift_nm = float(sy["shift_nm"])

    field = sample_field(grid, k_c, Q_(float(cfg["clutter"]["amplitude_nm"]), "nm"), rng).magnitude[0]
    speckle = diffuse(op.roi, z, int(sy["scatterers_per_node"]) * op.n_nodes, rng,
                      complex_chi=bool(sy.get("complex_reflectivity", False)))
    x_s = speckle.positions.to("um").magnitude[:, 0]

    # (i)
    points = []
    dY_ref = None
    for x_mm in sy["positions_mm"]:
        rec, dY = point_arm(acq, op, opD, W, lam, 1000.0 * float(x_mm), shift_nm, rho, gate_db)
        points.append(rec)
        if float(x_mm) == 0.0:
            dY_ref = dY
    if dY_ref is None:
        dY_ref = point_arm(acq, op, opD, W, lam, 0.0, shift_nm, rho, gate_db)[1]

    # the harness's own level ratio, for the record (measurement_chain section 3)
    level0 = op.K(Centroid(Q_(0.0, "um"), float(shift_nm) + 0j, 0))
    conventions = {"harness_clutter_over_level0": float(np.linalg.norm(op.response(field)) / np.linalg.norm(level0)),
                   "harness_clutter_over_level0_db": _db(float(np.linalg.norm(op.response(field)) / np.linalg.norm(level0))),
                   "harness_null_rejection_db": rejection_db(W, op.response(field)),
                   "field_rms_nm": float(np.sqrt(np.mean(field**2)))}

    # (ii)
    modes = band_modes(grid, k_c)
    n_signal = mode_count_1d(kmax, Q_(op.n_nodes * op.dx, "um"))
    eig = np.linalg.eigh(op.gram)
    rconds = [float(ob["ls_rcond"])] + [float(v) for v in ob.get("ls_rcond_sensitivity", [])]
    nulls = {"existing": W, "displacement": WD}
    uniform = sheet(grid, z)
    patch = (0.5 * float(sy["active_width_um"]), shift_nm)
    u_s = field_at(x_s, op.grid, field, k_c)
    h_nm = float(opD.h.to("nm").magnitude)
    known_basis = np.stack([linear_change(ap, lam, speckle, row, h_nm, op.gain_tx, op.gain_rx).reshape(-1)
                            for row in modes_at(x_s, op.grid, k_c)], axis=1)
    extra_sheet, extra_diffuse = {}, {"carrier_known": from_clutter_basis(known_basis, op.shape, n_signal)}
    # a null learned from other blocks' clutter on the same scatterers: its own generator, so
    # that asking for it moves no other draw
    n_blocks = int(ob.get("learned_blocks", 0) or 0)
    rank_gap = {}
    if n_blocks:
        block_rng = np.random.default_rng([int(seed), 1])
        blocks = [sample_field(grid, k_c, Q_(float(cfg["clutter"]["amplitude_nm"]), "nm"), block_rng).magnitude[0]
                  for _ in range(n_blocks)]
        extra_sheet["learned"], rank_gap["sheet"] = learned_whitener(
            ap, lam, uniform, blocks, modes.shape[0], op.gain_tx, op.gain_rx, n_signal)
        extra_diffuse["learned"], rank_gap["diffuse"] = learned_whitener(
            ap, lam, speckle, [field_at(x_s, op.grid, b, k_c) for b in blocks], modes.shape[0], op.gain_tx, op.gain_rx, n_signal)
    sheet_rec = clutter_arm(acq, op, opD, lam, uniform, field, nulls, eig, rconds, modes, n_signal, dY_ref, patch,
                            extra=extra_sheet, node_field=field)
    diffuse_rec = clutter_arm(acq, op, opD, lam, speckle, u_s, nulls, eig, rconds, modes, n_signal, dY_ref, patch,
                              extra=extra_diffuse)
    for name, rec in (("sheet", sheet_rec), ("diffuse", diffuse_rec)):
        if name in rank_gap:
            rec["nulls"]["learned"]["next_singular_value_rel"] = rank_gap[name]
            rec["nulls"]["learned"]["n_blocks"] = n_blocks
    for name, Wn in nulls.items():
        total, nulled = ensemble_energies(opD, Wn, field**2)
        d = diffuse_rec["nulls"][name]
        d["ensemble_rejection_db"] = float(-10.0 * np.log10(nulled / total))
        d["rejection_minus_ensemble_db"] = d["rejection_db"] - d["ensemble_rejection_db"]
        d["energy_over_ensemble"] = diffuse_rec["energy"] / total
        d["nulled_energy_over_ensemble"] = d["nulled_energy"] / nulled
        d["removed_energy_over_ensemble"] = (diffuse_rec["energy"] - d["nulled_energy"]) / (total - nulled)

    record = {"seed": int(seed), "n_elements": int(M), "rho_agg_db": float(cfg["noise"]["rho_agg_db"]),
              "gate_z_db": gate_db, "shift_nm": shift_nm, "conventions": conventions, "point": points,
              "clutter": {"sheet": sheet_rec, "diffuse": diffuse_rec}}
    if cfg["acquisition"].get("adc_bits") is not None:
        record["adc"] = adc_arm(cfg, acq, op, shift_nm, rng)
    return record, {"field_nm": field}


def _stats(values: list):
    """Mirror a list of per-seed records: numbers become mean / sd / 95 % interval / range over
    the seeds (the repository's normal interval: 1.96 sd / sqrt(n)), flags a fraction; dB values
    are averaged in dB."""
    first = values[0]
    if isinstance(first, dict):
        return {k: _stats([v[k] for v in values]) for k in first if all(k in v for v in values)}
    if isinstance(first, list):
        if all(isinstance(v, list) and len(v) == len(first) for v in values):
            return [_stats([v[i] for v in values]) for i in range(len(first))]
        return None
    if isinstance(first, bool):
        return {"fraction": float(np.mean([bool(v) for v in values])), "n": len(values)}
    if isinstance(first, (int, float)):
        v = np.array(values, dtype=float)
        v = v[np.isfinite(v)]
        if not v.size:
            return {"mean": float("nan"), "n": 0}
        m = float(v.mean())
        sd = float(v.std(ddof=1)) if v.size > 1 else float("nan")
        half = 1.96 * sd / np.sqrt(v.size) if v.size > 1 else float("nan")
        return {"mean": m, "sd": sd, "ci95": [m - half, m + half], "min": float(v.min()), "max": float(v.max()), "n": int(v.size)}
    return None


def summarise(records: list) -> dict:
    if not records:
        return {"n_seeds": 0}
    body = [{k: v for k, v in r.items() if k != "seed"} for r in records]
    return {"n_seeds": len(records), **_stats(body)}


def e12_speckle(cfg, outdir: Path, rng) -> dict:
    """The registered body: every seed is one draw; the summary is the finding."""
    from experiments.sweep import run_sweep

    sweep = run_sweep(cfg, outdir, n_workers=int(cfg.get("_workers", cfg["run"].get("n_workers", 1))),
                      body="experiments.e12_seed")
    cell = sweep["cells"][0]                       # no sweep block: one cell, every seed in it
    return {"passed": bool(cell["records"]), "cell": cell["hash"], "summary": cell["summary"],
            "claims": {}, "supports": [], "refutes": [], "violation_allowed": False,
            "sweep": {k: v for k, v in sweep.items() if k != "cells"}}
