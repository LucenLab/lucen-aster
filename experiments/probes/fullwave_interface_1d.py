"""One-dimensional prototype of the solver's interface treatment: a plane wave through a slab.
Prints the numbers quoted in docs/design/fullwave_design.md (sections 3 and 4) and in
asterism/fullwave/skull.py.

    python experiments/probes/fullwave_interface_1d.py

For an x-invariant field the nine-point scheme of asterism.fullwave.helmholtz reduces to the
three-point scheme assembled here (second difference; mass 5/6 on the node, 1/12 on each
neighbour). Two questions decided the design:

1. Where may a face sit? ``offsets``: the error of the complex transmission coefficient
   against the analytic slab as the faces move through a cell, for
   V1      compressibility on nodes, density on edges, a cut cell or edge taking the average
           of the two materials (the scheme of the solver, with exact sub-cell averaging),
   V1node  the same with the density averaged on nodes first and then on edges,
   V2      compressibility and density per element, cut elements averaged.
   Offset 0.5 (V1) is a face half-way between two nodes, the only place the skull puts one.
2. Which symmetric mass at a face that is half-way between two nodes? ``variants``:
   arithmetic (the solver's), geometric or harmonic mean of the two node masses on the
   off-diagonal; a consistent-mass diagonal (V1b); the non-symmetric Numerov form (V1c);
   lumped mass; arithmetic mean of 1 / rho on the edge instead of rho.

Radiation conditions: a long, slowly growing absorbing tail on both sides.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve

C0, RHO0, F0 = 1540.0, 1000.0, 2.0e6
OMEGA = 2.0 * np.pi * F0
ALPHA_CORTICAL = 4.0 * 4.0**1.1 * 100.0 * np.log(10.0) / 20.0          # Np/m at 2 MHz (4 dB/cm at 0.5 MHz, f^1.1)
N, SOURCE, RECEIVER, FACE = 6000, 3e-3, 30e-3, 8e-3


def analytic(d: float, kb: complex, rhob: float) -> complex:
    """Transmission of a slab of thickness d between two half-spaces of the fluid (harness convention)."""
    y = OMEGA / C0 / RHO0
    M = np.array([[np.cos(kb * d), rhob / kb * np.sin(kb * d)], [-kb / rhob * np.sin(kb * d), np.cos(kb * d)]])
    lhs = np.array([[M[0, 0] + 1j * y * M[0, 1], -1.0], [M[1, 0] + 1j * y * M[1, 1], 1j * y]])
    rhs = np.array([-M[0, 0] + 1j * y * M[0, 1], -M[1, 0] + 1j * y * M[1, 1]])
    return complex(np.linalg.solve(lhs, rhs)[1])


def share(lo, hi, z0, z1):
    """Share of each interval [lo, hi] that lies inside [z0, z1]."""
    return np.clip(np.minimum(hi, z1) - np.maximum(lo, z0), 0.0, hi - lo) / (hi - lo)


def field(variant: str, h: float, z0: float, d: float, kb: complex, rhob: float) -> tuple:
    """(pressure on the nodes, index of the receiver) for a unit source in front of the slab [z0, z0 + d]."""
    z = (np.arange(N) - N // 3) * h
    k0 = OMEGA / C0
    comp0, compb = k0**2 / RHO0, kb**2 / rhob
    beyond = np.maximum(-5e-3 - z, 0.0) + np.maximum(z - 40e-3, 0.0)
    tail = (1.0 - 1j * 0.002 * (beyond / h) ** 2 / 100.0) ** 2
    on_nodes = share(z - h / 2, z + h / 2, z0, z0 + d)
    on_edges = share(z[:-1], z[1:], z0, z0 + d)
    harmonic_rho = variant.startswith("harmrho_")
    v = variant.replace("harmrho_", "")
    if v == "V2":
        m = (comp0 + on_edges * (compb - comp0)) * 0.5 * (tail[:-1] + tail[1:]) * RHO0 * h**2
        b = RHO0 / (RHO0 + on_edges * (rhob - RHO0))
        diag = np.zeros(N, dtype=complex)
        diag[:-1] += b - 5.0 / 12.0 * m
        diag[1:] += b - 5.0 / 12.0 * m
        A = sp.diags([diag, -b - m / 12.0, -b - m / 12.0], [0, 1, -1])
    else:
        m = (comp0 + on_nodes * (compb - comp0)) * tail * RHO0 * h**2
        rho_nodes = RHO0 + on_nodes * (rhob - RHO0)
        if v == "V1node":
            rho_e = 0.5 * (rho_nodes[:-1] + rho_nodes[1:])
        else:
            rho_e = RHO0 + on_edges * (rhob - RHO0)
        b = RHO0 * 0.5 * (1.0 / rho_nodes[:-1] + 1.0 / rho_nodes[1:]) if harmonic_rho else RHO0 / rho_e
        arith = 0.5 * (m[:-1] + m[1:])
        dm, upper, lower = 5.0 / 6.0 * m, arith / 12.0, arith / 12.0
        if v == "V1geom":
            upper = lower = np.sqrt(m[:-1] * m[1:]) / 12.0
        elif v == "V1harm":
            upper = lower = 2.0 * m[:-1] * m[1:] / (m[:-1] + m[1:]) / 12.0
        elif v == "V1b":
            dm = 2.0 / 3.0 * m
            dm[1:] += m[:-1] / 12.0
            dm[:-1] += m[1:] / 12.0
        elif v == "V1c":
            upper, lower = m[1:] / 12.0, m[:-1] / 12.0
        elif v == "lumped":
            dm, upper, lower = m, 0.0 * arith, 0.0 * arith
        diag = np.zeros(N, dtype=complex)
        diag[:-1] += b
        diag[1:] += b
        A = sp.diags([diag - dm, -b - upper, -b - lower], [0, 1, -1])
    rhs = np.zeros(N, dtype=complex)
    rhs[N // 3 + int(round(SOURCE / h))] = 1.0
    return spsolve(A.tocsc(), rhs), N // 3 + int(round(RECEIVER / h))


def error(variant: str, h: float, offset: float, d: float, kb: complex, rhob: float) -> float:
    """|T / T_analytic - 1| with the first face ``offset`` cells past a node."""
    p, jr = field(variant, h, FACE + offset * h, d, kb, rhob)
    p0, _ = field(variant, h, FACE, 0.0, kb, rhob)
    whole = int(np.floor(d / h + 1e-9))
    k_num = np.angle(p0[jr - 1] / p0[jr]) / h                        # the scheme's own wavenumber in the fluid
    incident = p0[jr - whole] * np.exp(1j * k_num * (d - whole * h))   # the free field after the same length of fluid
    return float(abs(p[jr] / incident / analytic(d, kb, rhob) - 1.0))


def offsets() -> None:
    print("### Error of the transmission coefficient against the position of the faces in a cell\n")
    grid = (0.0, 0.13, 0.25, 0.37, 0.5, 0.63, 0.75, 0.87)
    print("| spacing | slab | scheme | " + " | ".join(f"offset {o:g}" for o in grid) + " |")
    print("|---|---|---|" + "---|" * len(grid))
    for h in (100e-6, 50e-6):
        for lossy in (False, True):
            kb = OMEGA / 2800.0 - 1j * (ALPHA_CORTICAL if lossy else 0.0)
            for d in (2.5e-3, 4.0e-3, 6.5e-3, 2.53e-3, 4.07e-3):
                for variant in ("V1", "V1node", "V2"):
                    cells = " | ".join(f"{error(variant, h, o, d, kb, 1850.0):.4f}" for o in grid)
                    print(f"| {h * 1e6:.0f} um | cortical {d * 1e3:g} mm{'' if lossy else ', lossless'} | {variant} | {cells} |")


def variants() -> None:
    print("\n### Error with the faces half-way between two nodes, by mass and density rule\n")
    cases = [("cortical 2.5 mm, lossless", 2800.0, 1850.0, 0.0, 2.5e-3), ("cortical 2.5 mm", 2800.0, 1850.0, ALPHA_CORTICAL, 2.5e-3),
             ("cortical 4 mm", 2800.0, 1850.0, ALPHA_CORTICAL, 4.0e-3), ("cortical 6.5 mm", 2800.0, 1850.0, ALPHA_CORTICAL, 6.5e-3),
             ("trabecular 4 mm", 2300.0, 1700.0, 2.0 * ALPHA_CORTICAL, 4.0e-3)]
    print("| spacing | rule | " + " | ".join(c[0] for c in cases) + " |")
    print("|---|---|" + "---|" * len(cases))
    for h in (100e-6, 50e-6):
        for variant in ("V1", "V1geom", "V1harm", "V1b", "V1c", "lumped", "harmrho_V1"):
            cells = " | ".join(f"{error(variant, h, 0.5, d, OMEGA / cb - 1j * ab, rb):.4f}" for _, cb, rb, ab, d in cases)
            print(f"| {h * 1e6:.0f} um | {variant} | {cells} |")


if __name__ == "__main__":
    offsets()
    variants()
