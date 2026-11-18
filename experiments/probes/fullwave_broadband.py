"""Broadband probe: what skull reverberation leaves inside a depth gate around a point target.
Prints markdown; docs/design/fullwave_design.md records the output and what it means.

    python experiments/probes/fullwave_broadband.py [--workers 12] [--seeds 4] [--save T.npz]

A point target on the axis at the focal depth of the E13 operating point. For 31 frequencies
from 1.4 to 2.6 MHz (40 kHz apart: a 25 us record) the wave solver gives every element's
response to the target through the skull and through the homogeneous fluid; their ratio is the
skull's transfer function T_m(f) on that element's path (one solve per medium and frequency,
with the source at the target: reciprocity, exact on this solver). asterism.fullwave.broadband
then forms the gated, demodulated Tx-Rx matrix of the target's echo for a raised-cosine pulse
over that band and a Tukey gate centred on the echo, and reports s2 / s1 against gate length,
with the traces aligned on the free-space arrival and on each element's own arrival.

Skulls: the E13 kinds (flat slab; layered, seeds 1000 upward) at 2.5, 4 and 6.5 mm. Absorption
follows f^1.1; sound speed is not dispersive; the grid is the 100 um lattice at every frequency
(5.9 points per wavelength at 2.6 MHz, where the solver is less accurate than at 2 MHz).
"""

from __future__ import annotations

import argparse
import copy
import multiprocessing
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import numpy as np                                                      # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from asterism.fullwave import broadband as bb                           # noqa: E402
from asterism.fullwave import helmholtz as hz                           # noqa: E402
from asterism.fullwave.skull import CORTICAL, FLUID, plane_wave_transmission    # noqa: E402
from asterism.units import Q_                                           # noqa: E402
from experiments import fullwave_seed as fs                             # noqa: E402
from experiments.registry import resolve_config                         # noqa: E402

CONFIG = ROOT / "configs" / "experiments" / "E13_fullwave_screen.yaml"
FREQS_MHZ = np.linspace(1.4, 2.6, 31)
F0_MHZ = 2.0
GATES_US = [2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0, 20.0, 24.0]
THICKNESSES = (2.5, 4.0, 6.5)
BAR = 1.9e-3


def to_target(task: tuple) -> np.ndarray:
    """(M,) responses of the elements to the on-axis target through one medium at one frequency."""
    kind, thickness, seed, f_mhz = task
    cfg = {k: v for k, v in resolve_config(CONFIG).items() if k != "sweep"}
    cfg = copy.deepcopy(cfg)
    cfg["acoustics"]["frequency_mhz"] = float(f_mhz)
    cfg["fullwave"]["skull"].update({"kind": kind, "thickness_mm": float(thickness)})
    geom = fs.geometry(cfg)
    med = fs.medium(cfg, geom, seed)
    fw = cfg["fullwave"]
    fact = hz.factorise(med.c, med.rho, med.alpha, Q_(geom.h_um, "um"), geom.frequency,
                        pml_cells=int(round(1000.0 * float(fw["pml_mm"]) / geom.h_um)), stencil=str(fw["stencil"]),
                        origin=Q_([geom.x_um[0], geom.z_um[0]], "um"))
    target = geom.roi[geom.roi_x_um.size // 2][None, :]
    field = fact.solve(fact.weights(target).T.toarray()[:, 0])
    return fact.source_scale * (fact.weights(geom.elements, obliquity=True) @ field)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--save", default=None, help="write the transfer functions to this .npz")
    a = ap.parse_args(argv)

    media = [("none", 0.0, 0)] + [("slab", t, 0) for t in THICKNESSES] + \
        [("layered", t, 1000 + s) for t in THICKNESSES for s in range(a.seeds)]
    tasks = [(kind, t, seed, f) for kind, t, seed in media for f in FREQS_MHZ]
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=a.workers, mp_context=ctx) as ex:
        results = list(ex.map(to_target, tasks, chunksize=1))
    G = {m: np.stack(results[i * FREQS_MHZ.size:(i + 1) * FREQS_MHZ.size]) for i, m in enumerate(media)}      # (F, M) each
    T = {m: G[m] / G[media[0]] for m in media[1:]}
    if a.save:
        np.savez(a.save, freqs_mhz=FREQS_MHZ, **{f"{k}_{t:g}_{s}": v for (k, t, s), v in T.items()})

    F, F0, gates = Q_(FREQS_MHZ, "MHz"), Q_(F0_MHZ, "MHz"), Q_(GATES_US, "us")
    S = bb.pulse_spectrum(F)
    c_fluid = float(resolve_config(CONFIG)["acoustics"]["sound_speed_m_s"])
    print(f"31 frequencies {FREQS_MHZ[0]:g} to {FREQS_MHZ[-1]:g} MHz; raised-cosine pulse; Tukey gate (taper 0.25) centred on the echo; "
          f"bar {BAR:g}. Depth gate = c t / 2: " + ", ".join(f"{g:g} us = {c_fluid * g * 1e-3 / 2:.1f} mm" for g in GATES_US) + "\n")

    for align, title in ((False, "traces aligned on the free-space arrival"), (True, "traces aligned on each element's own arrival")):
        print(f"### s2 / s1 of the gated matrix, {title}\n")
        print("| skull | " + " | ".join(f"{g:g} us" for g in GATES_US) + " | whole record, no taper |")
        print("|---|" + "---|" * (len(GATES_US) + 1))
        for kind in ("slab", "layered"):
            for t in THICKNESSES:
                rows = [bb.gate_rank(T[m], F, F0, gates, align_elements=align) for m in media[1:] if m[0] == kind and m[1] == t]
                r = np.array([row["s2_over_s1"] for row in rows])
                cells = [f"{r[:, j].mean():.1e}" + (f" ({r[:, j].min():.1e} to {r[:, j].max():.1e})" if len(rows) > 1 else "")
                         for j in range(len(GATES_US))]
                print(f"| {kind} {t:g} mm | " + " | ".join(cells) + f" | {max(row['full_record'] for row in rows):.0e} |")
        print()

    print("### What the transfer functions look like\n")
    print("| skull | per-element delay, ns rms about its mean (range over seeds) | mean delay, ns | ripple of abs(T) across the band, rms / mean |"
          " abs(T) at 2 MHz, dB |")
    print("|---|---|---|---|---|")
    for kind in ("slab", "layered"):
        for t in THICKNESSES:
            group = [T[m] for m in media[1:] if m[0] == kind and m[1] == t]
            d = [bb.remove_delays(Tm, F, S)[1] * 1e9 for Tm in group]
            spread = [float(np.std(x)) for x in d]
            ripple = [float(np.mean(np.std(np.abs(Tm), axis=0) / np.mean(np.abs(Tm), axis=0))) for Tm in group]
            level = [float(20 * np.log10(np.mean(np.abs(Tm[15])))) for Tm in group]
            print(f"| {kind} {t:g} mm | {np.mean(spread):.1f} ({min(spread):.1f} to {max(spread):.1f}) | {np.mean([x.mean() for x in d]):.0f} | "
                  f"{np.mean(ripple):.3f} | {np.mean(level):.1f} |")

    print("\n### The flat slab against the plane-wave formula (element nearest the axis)\n")
    geom = fs.geometry({k: v for k, v in resolve_config(CONFIG).items() if k != "sweep"})
    centre = int(np.argmin(np.abs(geom.element_x_um)))
    print("| slab | largest difference of abs(T) from the analytic normal-incidence value over the band | rms difference of phase, rad |")
    print("|---|---|---|")
    for t in THICKNESSES:
        Tm = T[("slab", t, 0)][:, centre]
        ana = np.array([plane_wave_transmission([(CORTICAL, Q_(t, "mm"))], FLUID, Q_(f, "MHz")) for f in FREQS_MHZ])
        ana = ana * np.exp(2j * np.pi * FREQS_MHZ * 1e6 * t * 1e-3 / c_fluid)        # the fluid the slab displaced
        ratio = Tm / ana
        ph = np.unwrap(np.angle(ratio))
        print(f"| {t:g} mm | {np.max(np.abs(np.abs(ratio) - 1.0)):.3f} | {np.std(ph - np.polyval(np.polyfit(FREQS_MHZ, ph, 1), FREQS_MHZ)):.3f} |")


if __name__ == "__main__":
    main()
