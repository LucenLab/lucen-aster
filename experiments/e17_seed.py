"""E17, the feature in tissue: which template explains one displaced patch of speckle?

Under the tissue reading (docs/ASSUMPTIONS.md) a feature is a patch of the medium, ``extent``
across, displaced by a height. Its matrix is

    dY = height * sum_s chi_s p(x_s) dE(r_s)/dz,

a combination of the scatterers inside it, not ``A * E(x)`` with a deterministic amplitude. This
experiment takes ONE such patch on one speckle medium, behind the clutter null built from the
known scatterers (so that only the template is tested), adds white noise at a stated realised
SNR, and fits it with every template a receiver could form:

``point``            the harness's point template E(x), free complex amplitude
``displaced``        the displacement kernel of a point, dE/dz(x), free complex amplitude
``local``            the displaced point at the position ``displaced`` found, plus its local
                     modes d/dx, d2/dx2, d3/dx3 of the kernel with free complex coefficients, each
                     added while it explains more than the BIC penalty the refit uses (the
                     patch's reflectivity moments; ``local_order`` records how many were taken)
``carrier_complex``  the patch's profile times the reflectivity estimated from the resting
                     matrix (least squares), through the kernel, free complex amplitude; the
                     extent and the profile's shape are GIVEN (the best case for this template)
``carrier_real``     the same with a real, signed amplitude: the height in nm (assumption 4)
``oracle``           the patch's own matrix (the scatterers known): what is left is the noise

Per arm: where it put the patch (located = within max(w / 10, extent / 2) of the centre), the
peak of what it leaves in the point evidence map against the peel's gate, the residue norm, and
for the carrier arms the fitted height against the true one. Noise-free, per patch: what the
clutter null costs it, how much of it the carrier template holds at the true position, and how
its energy divides among the local modes at its centre.

The gate G2 and the rule that picks the ladder's template (E18) are in the config, fixed before
the first run; ``evaluate_gate`` applies them.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar

from asterism.estimator import detect, fit
from asterism.forward import noise as noise_model
from asterism.tissue.scene import profile
from asterism.units import Q_, db_from_amplitude_ratio

from .e12_seed import _stats
from .tissue_data import carrier, known_null, local_columns, orthonormal_sequence, tissue_world

ARMS = ("point", "displaced", "local", "carrier_complex", "carrier_real", "oracle")
LOCAL_ORDER_MAX = 3
SEARCH_XATOL_UM = 0.5


def tolerance_um(w_um: float, extent_um: float) -> float:
    """A patch is located when the fit is within this of its centre."""
    return max(w_um / 10.0, extent_um / 2.0)


def _candidate(world, W, r, sigma: float, x0_um: float, half_um: float):
    """The node of largest point evidence within +-``half_um`` of the patch's centre."""
    em = detect.evidence_map(r, world.op, W, Q_(world.op.grid, "um"), sigma, "centroid", None)
    window = np.abs(world.op.grid - x0_um) <= half_um
    j = int(np.argmax(np.where(window, em.values, -1.0)))
    return detect.Candidate(Q_(float(world.op.grid[j]), "um"), float(em.values[j]), "centroid")


def _residue(world, W, res_v: np.ndarray, sigma: float, gate_db: float) -> dict:
    res = W.apply(res_v.reshape(world.op.shape))                 # idempotent; keeps round-off inside the null
    peak = float(detect.residual_snr_db(res, world.op, W, Q_(world.op.grid, "um"), sigma))
    peak = peak if np.isfinite(peak) else -400.0
    return {"residue_norm_sigma": float(np.linalg.norm(res)) / sigma, "residue_peak_db": peak,
            "under_gate": bool(peak <= gate_db)}


def _place(x_um: float, x0_um: float, tol_um: float) -> dict:
    err = float(x_um) - float(x0_um)
    return {"x_error_um": err, "located": bool(abs(err) <= tol_um)}


def _point_arm(world, W, operator, r, cand, sigma, x0_um, tol_um, gate_db) -> tuple:
    f = fit.profile_likelihood(r, cand, operator, W, sigma)
    res = r - fit.nulled_model(f, operator, W)
    x = float(f.theta.x.to("um").magnitude)
    return {**_place(x, x0_um, tol_um), **_residue(world, W, res, sigma, gate_db),
            "crb_um": float(f.position_std.to("um").magnitude), "amplitude_abs": float(abs(f.theta.amplitude))}, x


def _local_arm(world, W, r, x_um, sigma, x0_um, tol_um, gate_db, penalty) -> dict:
    rv = r.reshape(-1)
    Qs = orthonormal_sequence([W.apply_model(c) for c in local_columns(world.opD, x_um, LOCAL_ORDER_MAX)])
    coef = Qs.conj().T @ rv
    energy = np.abs(coef) ** 2 / sigma**2
    order = 0
    for k in range(1, LOCAL_ORDER_MAX + 1):
        if not energy[k] > penalty:
            break
        order = k
    out = {**_place(x_um, x0_um, tol_um), "local_order": int(order),
           **_residue(world, W, rv - Qs[:, :order + 1] @ coef[:order + 1], sigma, gate_db)}
    # what each fixed order would leave: the table that says how many modes a patch of this size needs
    out["peak_db_by_order"] = [_residue(world, W, rv - Qs[:, :k + 1] @ coef[:k + 1], sigma, gate_db)["residue_peak_db"]
                               for k in range(LOCAL_ORDER_MAX + 1)]
    return out


def _carrier_arm(world, W, c_hat, r, sigma, x0_um, extent_um, kind, tol_um, gate_db, real: bool) -> dict:
    rv, grid = r.reshape(-1), world.op.grid

    def template(x):
        return W.apply_model(world.opD.response(c_hat * profile(grid, x, extent_um, kind))).reshape(-1)

    def captured(x):
        t = template(x)
        n2 = float(np.real(np.vdot(t, t)))
        z = np.vdot(t, rv)
        return 0.0 if n2 == 0 else (float(np.real(z)) ** 2 if real else abs(z) ** 2) / n2

    half = max(0.5 * world.w_um, 0.5 * extent_um)
    lo, hi = max(x0_um - half, float(grid[0])), min(x0_um + half, float(grid[-1]))
    res = minimize_scalar(lambda x: -captured(x), bounds=(lo, hi), method="bounded", options={"xatol": SEARCH_XATOL_UM})
    x = float(res.x)
    t = template(x)
    z = np.vdot(t, rv) / float(np.real(np.vdot(t, t)))
    A = complex(float(np.real(z))) if real else complex(z)
    return {**_place(x, x0_um, tol_um), **_residue(world, W, rv - A * t, sigma, gate_db),
            "height_re": float(np.real(A)), "height_im": float(np.imag(A))}


def run_seed(cfg: dict, seed: int) -> tuple:
    ts = cfg["tissue"]
    rng = np.random.default_rng(seed)
    world = tissue_world(cfg, rng)                               # draws: screen, scatterers
    W = known_null(world)
    c_hat = carrier(world)
    gate_db = float(cfg["estimator"]["gate_z_db"])
    M, Q = world.op.shape
    penalty = float(np.log(2.0 * (M * Q - W.n_clutter_modes)))  # refit.kind_penalty: one complex coefficient
    kind = str(ts["profile"])
    height = float(ts["height_nm"])
    snrs = [float(s) for s in ts["realised_snr_db"]]
    features = []
    for x0_mm in ts["positions_mm"]:
        x0 = 1000.0 * float(x0_mm)
        for ext_w in ts["extents_w"]:
            L = float(ext_w) * world.w_um
            tol = tolerance_um(world.w_um, L)
            p_s = profile(world.tissue.x_um, x0, L, kind)
            dY = height * world.tissue.change(p_s)
            r0 = W.apply(dY)
            r0v = r0.reshape(-1)
            n0 = float(np.linalg.norm(r0))
            unit_noise = noise_model.sample((M, Q), 1.0, rng)
            # noise-free: the null's cost, the carrier's hold at the true position, the local modes at the centre
            t_car = W.apply_model(world.opD.response(c_hat * profile(world.op.grid, x0, L, kind))).reshape(-1)
            carried = float(abs(np.vdot(t_car, r0v)) ** 2 / (np.real(np.vdot(t_car, t_car)) * n0**2))
            a_car = np.vdot(t_car, r0v) / np.real(np.vdot(t_car, t_car))
            Qs0 = orthonormal_sequence([W.apply_model(c) for c in local_columns(world.opD, x0, LOCAL_ORDER_MAX)])
            feat = {"x0_mm": float(x0_mm), "extent_w": float(ext_w), "extent_um": L, "tolerance_um": tol,
                    "null_loss_db": float(db_from_amplitude_ratio(np.linalg.norm(dY) / n0)),
                    "carried_fraction": carried,
                    "carrier_height_ratio_re": float(np.real(a_car)) / height,
                    "carrier_height_ratio_im": float(np.imag(a_car)) / height,
                    "local_energy": [float(v) for v in np.abs(Qs0.conj().T @ r0v) ** 2 / n0**2], "snr": {}}
            for snr_db in snrs:
                sigma = n0 / 10.0 ** (snr_db / 20.0)
                r = W.apply(dY + sigma * unit_noise)
                cand = _candidate(world, W, r, sigma, x0, max(world.w_um, L))
                arms = {}
                arms["point"], _ = _point_arm(world, W, world.op, r, cand, sigma, x0, tol, gate_db)
                arms["displaced"], x_d = _point_arm(world, W, world.opD, r, cand, sigma, x0, tol, gate_db)
                arms["local"] = _local_arm(world, W, r, x_d, sigma, x0, tol, gate_db, penalty)
                for name, real in (("carrier_complex", False), ("carrier_real", True)):
                    arms[name] = _carrier_arm(world, W, c_hat, r, sigma, x0, L, kind, tol, gate_db, real)
                    arms[name]["sign_right"] = bool(arms[name]["height_re"] * height > 0)
                rv = r.reshape(-1)
                a_true = np.vdot(r0v, rv) / n0**2
                arms["oracle"] = {**_place(x0, x0, tol), **_residue(world, W, rv - a_true * r0v, sigma, gate_db)}
                feat["snr"][f"{snr_db:g}"] = arms
            features.append(feat)
    record = {"seed": int(seed), "n_elements": int(M), "n_scatterers": int(world.tissue.n), "gate_z_db": gate_db,
              "profile": kind, "complex_reflectivity": bool(ts.get("complex_reflectivity", True)),
              "n_clutter_modes": int(W.n_clutter_modes), "features": features}
    return record, {}


def summarise(records: list) -> dict:
    if not records:
        return {"n_seeds": 0}
    ref = [{"x0_mm": f["x0_mm"], "extent_w": f["extent_w"]} for f in records[0]["features"]]
    return {"n_seeds": len(records), "features": _stats([r["features"] for r in records]), "_features_ref": ref}


def _fraction(cell_summary: dict, x0_mm: float, extent_w: float, snr_db: float, arm: str, flag: str) -> float:
    for feat, ref in zip(cell_summary["features"], cell_summary["_features_ref"]):
        if ref["x0_mm"] == x0_mm and ref["extent_w"] == extent_w:
            return float(feat["snr"][f"{snr_db:g}"][arm][flag]["fraction"])
    raise KeyError((x0_mm, extent_w, snr_db, arm, flag))


def evaluate_gate(cfg: dict, cells: list) -> dict:
    """G2 and the template rule, from the cell the config names. Each class passes when EVERY
    (position, extent) of it meets every threshold; the fractions are over the seeds."""
    g = cfg["gate"]
    want = {k: v for k, v in g["cell"].items()}
    cell = next((c for c in cells if all(c["axes"].get(k) == v for k, v in want.items())), None)
    if cell is None:
        return {"evaluated": False, "why": f"no cell {want}"}
    s = cell["summary"]
    positions = sorted({f["x0_mm"] for f in s["_features_ref"]})

    def klass(spec: dict) -> dict:
        worst = {}
        for flag, key in (("located", "located_min"), ("under_gate", "under_gate_min")):
            if key not in spec:
                continue
            vals = [_fraction(s, x, e, float(spec["snr_db"]), spec["arm"], flag) for x in positions for e in spec["extents_w"]]
            worst[flag] = {"worst": float(min(vals)), "needed": float(spec[key]), "ok": bool(min(vals) >= float(spec[key]))}
        return {"arm": spec["arm"], "snr_db": float(spec["snr_db"]), "extents_w": list(spec["extents_w"]), **worst,
                "passed": bool(all(v["ok"] for v in worst.values()))}

    one, two = klass(g["class_i"]), klass(g["class_ii"])
    rule = g["ladder_template"]
    local_ok = all(_fraction(s, x, e, float(rule["snr_db"]), "local", "under_gate") >= float(rule["under_gate_min"])
                   and _fraction(s, x, e, float(rule["snr_db"]), "local", "located") >= float(rule["located_min"])
                   for x in positions for e in rule["extents_w"])
    passed = bool(one["passed"] and two["passed"])
    template = "carrier_real above half a cell, displaced below" if passed else ("local" if local_ok else "clusters of displaced points")
    return {"evaluated": True, "name": g["name"], "class_i": one, "class_ii": two, "passed": passed,
            "local_meets_the_ladder_rule": bool(local_ok), "ladder_template": template}
