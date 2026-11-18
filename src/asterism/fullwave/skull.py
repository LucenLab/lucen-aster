"""A seeded synthetic layered skull on the solver grid: sound speed, density, absorption.

Why synthetic. The question put to the wave solver is how far across the region of interest
one per-element screen stays valid, and that is set by the geometry of the bone -- how thick
it is, how its thickness wanders, how rough its interfaces are -- more than by any one head.
A layered model with those three knobs, drawn from a seed, gives intervals over
realisations; a CT-derived skull would give one head and no interval. The owner chose this.

Geometry. Three layers between four interfaces z_0(x) <= z_1(x) <= z_2(x) <= z_3(x) (depth
below the array; the array side is z < z_0):

    outer table (cortical bone)   z_0 = standoff + r_0(x)
    diploe (trabecular bone)      z_1 = standoff + f_outer T(x) + r_1(x)
    inner table (cortical bone)   z_2 = standoff + (f_outer + f_diploe) T(x) + r_2(x)
                                  z_3 = standoff + T(x) + r_3(x)

with T(x) = T0 (1 + s_T u(x)) the local thickness. u and the four r_i are independent
zero-mean Gaussian random functions with a Gaussian autocorrelation, built as Fourier series
whose coefficients are drawn in a fixed order (:func:`smooth_random`): the same seed gives
the same skull on any grid, which is what lets a refined grid be compared with a coarse one.

Material values and where they come from.

* Cortical bone 2800 m/s, 1850 kg/m^3, 4 dB/cm at 500 kHz; trabecular bone 2300 m/s,
  1700 kg/m^3, 8 dB/cm at 500 kHz: Table I of Aubry et al., "Benchmark problems for
  transcranial ultrasound simulation: Intercomparison of compressional wave models",
  J. Acoust. Soc. Am. 152, 1003 (2022) -- compressional-wave values the paper calls
  representative rather than definitive. Layer proportions 1.5 : 4 : 1 (outer table : diploe
  : inner table) are that paper's multi-layer benchmark, which is 6.5 mm thick in total, the
  thickest case here; the thinner cases keep the proportions (an assumption: thin temporal
  bone has proportionally less diploe).
* Absorption is scaled from 500 kHz to the working frequency as f^1.1, the exponent the
  appendix itself uses for skull loss (D.3, ``constants.SKULL_LOSS_EXPONENT``): 18.4 and
  36.8 dB/cm at 2 MHz. Sound speed is not made dispersive.
* The fluid on both sides is the harness's medium: 1540 m/s (``acoustics.sound_speed_m_s``),
  1000 kg/m^3, lossless -- the harness has no absorption in soft tissue either.
* Thickness variation: 5 % rms of the thickness with an autocorrelation FWHM of 3.3 mm;
  interface roughness: 50 um rms, FWHM 1 mm, on each of the four interfaces. These are
  ASSUMPTIONS, chosen so that the arrival-time aberration the skull produces is of the size
  measured through skull bone: 31 and 45 ns rms with a correlation length near 3.3 mm (FWHM)
  on castings of temporal bone (Ivancevich et al., IEEE Trans. UFFC, 2006-2009; figures
  taken from the abstracts, not checked against the papers). A thickness error dT delays the
  wave by dT (1/c_fluid - 1/c_bone), about 0.29 ns per um of cortical bone. The experiment
  reports the aberration each realisation actually produces.

What the model leaves out: shear waves (the solver is a fluid), the trabecular
microstructure of the diploe (it is a homogeneous lossy layer here), curvature of the skull,
and any variation along the out-of-plane axis.

The skull is voxelised on the lattice it is drawn on (the 100 um grid of the operating
point): a node belongs to the layer its centre lies in, so every face sits half-way between
two rows of nodes. That is where the solver's interface error is smallest -- the transmitted
amplitude of a slab is 1 % low there at 7.7 points per wavelength, against 3 to 13 % for a
face placed elsewhere in a cell by averaging the two materials (docs/design/fullwave_design.md) --
and it is what a CT-derived skull is, at a coarser pitch. The price is stated here: each
interface is rounded to the lattice, which adds 29 um rms (pitch / sqrt 12) to its
roughness. A finer solver grid does not re-draw the skull; :func:`refine` copies each voxel
onto the finer nodes, so the two grids solve the same medium.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..constants import SKULL_LOSS_EXPONENT
from ..units import Q_, Quantity, amplitude_ratio_from_db, quantities

FWHM_TO_SIGMA = 1.0 / (2.0 * np.sqrt(2.0 * np.log(2.0)))
SERIES_PERIOD = Q_(200.0, "mm")           # period of the Fourier series: wider than any grid here


@dataclass(frozen=True)
class Material:
    """A fluid: sound speed, density, and amplitude absorption in dB per cm at ``alpha_at``."""

    c: Quantity
    rho: Quantity
    alpha_db_cm: float = 0.0
    alpha_at: Quantity = Q_(0.5, "MHz")

    def alpha(self, frequency: Quantity, exponent: float = SKULL_LOSS_EXPONENT) -> Quantity:
        """Amplitude absorption at ``frequency`` in nepers per metre (power law in frequency)."""
        scale = float((frequency / self.alpha_at).to("dimensionless").magnitude) ** float(exponent)
        return Q_(100.0 * float(np.log(amplitude_ratio_from_db(self.alpha_db_cm))) * scale, "1/m")

    def wavenumber(self, frequency: Quantity, exponent: float = SKULL_LOSS_EXPONENT) -> complex:
        """omega / c - i alpha in rad per metre (harness convention: outgoing exp(-i k r))."""
        omega = 2.0 * np.pi * float(frequency.to("Hz").magnitude)
        return omega / float(self.c.to("m/s").magnitude) - 1j * float(self.alpha(frequency, exponent).to("1/m").magnitude)


# Aubry et al. (2022), Table I (see the module docstring).
CORTICAL = Material(Q_(2800.0, "m/s"), Q_(1850.0, "kg/m**3"), 4.0)
TRABECULAR = Material(Q_(2300.0, "m/s"), Q_(1700.0, "kg/m**3"), 8.0)
FLUID = Material(Q_(1540.0, "m/s"), Q_(1000.0, "kg/m**3"), 0.0)
LAYER_FRACTIONS = (1.5 / 6.5, 4.0 / 6.5, 1.0 / 6.5)        # outer table, diploe, inner table


@dataclass(frozen=True)
class Medium:
    """Maps on the solver grid, (nx, nz), plus the interfaces that made them."""

    c: Quantity                 # sound speed
    rho: Quantity               # density
    alpha: Quantity             # amplitude absorption, nepers per length
    interfaces: Quantity | None = None        # (4, nx) depth of each interface, or None


@quantities(x="[length]", fwhm="[length]")
def smooth_random(x: Quantity, fwhm: Quantity, rng: np.random.Generator) -> np.ndarray:
    """A zero-mean, unit-variance Gaussian random function of x with a Gaussian
    autocorrelation of the given FWHM, evaluated at ``x``.

    It is a Fourier series of period ``SERIES_PERIOD`` whose coefficients are drawn from
    ``rng`` in a fixed order that does not depend on ``x``: the same generator state gives
    the same function on any grid. (A filtered white-noise field would change with the grid.)
    """
    ell = float(fwhm.to("um").magnitude) * FWHM_TO_SIGMA        # autocorrelation exp(-x^2 / (2 ell^2))
    period = float(SERIES_PERIOD.to("um").magnitude)
    n = int(np.ceil(5.0 * period / (2.0 * np.pi * ell)))        # spectrum exp(-q^2 ell^2 / 2), kept to q ell = 5
    q = 2.0 * np.pi * np.arange(1, n + 1) / period
    w = np.exp(-0.25 * (q * ell) ** 2)
    w = w / np.sqrt(np.sum(w**2))
    a, b = rng.normal(size=n), rng.normal(size=n)
    phase = np.outer(np.asarray(x.to("um").magnitude, dtype=float), q)
    return np.cos(phase) @ (w * a) + np.sin(phase) @ (w * b)


@quantities(x="[length]", thickness="[length]", standoff="[length]", thickness_fwhm="[length]",
            roughness_rms="[length]", roughness_fwhm="[length]")
def draw_interfaces(x: Quantity, thickness: Quantity, standoff: Quantity, rng: np.random.Generator, *,
                    fractions: tuple = LAYER_FRACTIONS, thickness_rms_fraction: float = 0.05,
                    thickness_fwhm: Quantity = Q_(3.3, "mm"), roughness_rms: Quantity = Q_(50.0, "um"),
                    roughness_fwhm: Quantity = Q_(1.0, "mm")) -> Quantity:
    """(4, nx) depths of the four interfaces of a layered skull (module docstring).

    Draw order: the thickness function, then the roughness of interfaces 0 to 3. A zero rms
    draws nothing for that term. Interfaces are kept ordered (a layer may pinch out, never
    invert)."""
    f = np.asarray(fractions, dtype=float)
    if f.shape != (3,) or np.any(f < 0) or not np.isclose(f.sum(), 1.0):
        raise ValueError("fractions must be three non-negative numbers that sum to one")
    t0, z0 = float(thickness.to("um").magnitude), float(standoff.to("um").magnitude)
    n = np.asarray(x.magnitude).size
    u = smooth_random(x, thickness_fwhm, rng) if thickness_rms_fraction > 0 else np.zeros(n)
    local = t0 * (1.0 + float(thickness_rms_fraction) * u)
    cum = np.concatenate([[0.0], np.cumsum(f)])
    cum[-1] = 1.0
    rms = float(roughness_rms.to("um").magnitude)
    z = np.empty((4, n))
    for i in range(4):
        r = rms * smooth_random(x, roughness_fwhm, rng) if rms > 0 else 0.0
        z[i] = z0 + cum[i] * local + r
    return Q_(np.maximum.accumulate(z, axis=0), "um")


@quantities(x="[length]", z="[length]", interfaces="[length]", frequency="[frequency]")
def maps(x: Quantity, z: Quantity, interfaces: Quantity, layers: tuple, fluid: Material, frequency: Quantity, *,
         exponent: float = SKULL_LOSS_EXPONENT) -> Medium:
    """Node maps of a layered medium, voxelised: the node at (x_i, z_j) takes layer l (three
    :class:`Material` in ``layers``) when interfaces[l, i] <= z_j < interfaces[l + 1, i], and
    ``fluid`` otherwise (module docstring: every face then lies half-way between two rows)."""
    zs = np.asarray(z.to("um").magnitude, dtype=float)
    zi = np.asarray(interfaces.to("um").magnitude, dtype=float)
    nx = np.asarray(x.magnitude).size
    if zi.shape != (4, nx):
        raise ValueError(f"interfaces must be (4, {nx}); got {zi.shape}")
    c = np.full((nx, zs.size), float(fluid.c.to("m/s").magnitude))
    rho = np.full((nx, zs.size), float(fluid.rho.to("kg/m**3").magnitude))
    alpha = np.full((nx, zs.size), float(fluid.alpha(frequency, exponent).to("1/m").magnitude))
    for i, mat in enumerate(layers):
        inside = (zs[None, :] >= zi[i][:, None]) & (zs[None, :] < zi[i + 1][:, None])
        c[inside] = float(mat.c.to("m/s").magnitude)
        rho[inside] = float(mat.rho.to("kg/m**3").magnitude)
        alpha[inside] = float(mat.alpha(frequency, exponent).to("1/m").magnitude)
    return Medium(c=Q_(c, "m/s"), rho=Q_(rho, "kg/m**3"), alpha=Q_(alpha, "1/m"), interfaces=Q_(zi, "um"))


def refine(medium: Medium, factor: int) -> Medium:
    """The same voxels on a grid ``factor`` times finer: every node becomes factor x factor
    nodes inside its own voxel. The finer grid's node [0, 0] sits (1 - 1 / factor) / 2 coarse
    spacings before the coarse node [0, 0] along both axes (:func:`refined_origin`); the
    faces stay where they were, half-way between two rows of the finer grid too."""
    f = int(factor)
    if f < 1:
        raise ValueError("factor must be a positive integer")

    def rep(q: Quantity) -> Quantity:
        return Q_(np.repeat(np.repeat(np.asarray(q.magnitude), f, axis=0), f, axis=1), q.units)

    zi = None if medium.interfaces is None else Q_(np.repeat(np.asarray(medium.interfaces.magnitude), f, axis=1),
                                                    medium.interfaces.units)
    return Medium(c=rep(medium.c), rho=rep(medium.rho), alpha=rep(medium.alpha), interfaces=zi)


@quantities(origin="[length]", spacing="[length]")
def refined_origin(origin: Quantity, spacing: Quantity, factor: int) -> Quantity:
    """(x, z) of node [0, 0] of the grid :func:`refine` maps onto, given the coarse grid's."""
    shift = 0.5 * (1.0 - 1.0 / int(factor)) * float(spacing.to("um").magnitude)
    return Q_(np.asarray(origin.to("um").magnitude, dtype=float).reshape(2) - shift, "um")


@quantities(x="[length]", z="[length]", thickness="[length]", standoff="[length]", frequency="[frequency]")
def layered_skull(x: Quantity, z: Quantity, thickness: Quantity, standoff: Quantity, frequency: Quantity,
                  rng: np.random.Generator, *, fluid: Material = FLUID, cortical: Material = CORTICAL,
                  trabecular: Material = TRABECULAR, exponent: float = SKULL_LOSS_EXPONENT, **geometry) -> Medium:
    """A seeded layered skull of mean thickness ``thickness`` whose outer surface sits
    ``standoff`` below z = 0. ``geometry`` goes to :func:`draw_interfaces` (layer fractions,
    thickness variation, roughness)."""
    zi = draw_interfaces(x, thickness, standoff, rng, **geometry)
    return maps(x, z, zi, (cortical, trabecular, cortical), fluid, frequency, exponent=exponent)


@quantities(x="[length]", z="[length]", thickness="[length]", standoff="[length]", frequency="[frequency]")
def flat_slab(x: Quantity, z: Quantity, thickness: Quantity, standoff: Quantity, frequency: Quantity, *,
              fluid: Material = FLUID, bone: Material = CORTICAL, exponent: float = SKULL_LOSS_EXPONENT) -> Medium:
    """The control: a flat homogeneous slab of ``bone`` from ``standoff`` to ``standoff + thickness``."""
    z0, t = float(standoff.to("um").magnitude), float(thickness.to("um").magnitude)
    n = np.asarray(x.magnitude).size
    zi = Q_(np.repeat(np.array([z0, z0, z0 + t, z0 + t])[:, None], n, axis=1), "um")
    return maps(x, z, zi, (bone, bone, bone), fluid, frequency, exponent=exponent)


@quantities(x="[length]", z="[length]", frequency="[frequency]")
def homogeneous(x: Quantity, z: Quantity, frequency: Quantity, *, fluid: Material = FLUID,
                exponent: float = SKULL_LOSS_EXPONENT) -> Medium:
    """The reference medium: ``fluid`` everywhere."""
    shape = (np.asarray(x.magnitude).size, np.asarray(z.magnitude).size)
    return Medium(c=Q_(np.full(shape, float(fluid.c.to("m/s").magnitude)), "m/s"),
                  rho=Q_(np.full(shape, float(fluid.rho.to("kg/m**3").magnitude)), "kg/m**3"),
                  alpha=Q_(np.full(shape, float(fluid.alpha(frequency, exponent).to("1/m").magnitude)), "1/m"))


@quantities(frequency="[frequency]")
def plane_wave_transmission(layers: list, fluid: Material, frequency: Quantity, *,
                            exponent: float = SKULL_LOSS_EXPONENT) -> complex:
    """Analytic pressure transmission coefficient at normal incidence through flat layers
    ``[(Material, thickness), ...]`` between two half-spaces of ``fluid``: the transmitted
    amplitude just behind the stack over the incident amplitude just in front of it, in the
    harness convention (a forward wave is exp(-i k z)).

    Pressure and (1 / rho) dp/dz are continuous; across a layer of thickness d they map by
    [[cos kd, (rho / k) sin kd], [-(k / rho) sin kd, cos kd]]. For one lossless layer this is
    the textbook three-layer result 1 / (cos kd + (i / 2)(Z2 / Z1 + Z1 / Z2) sin kd).
    """
    M = np.eye(2, dtype=complex)
    for mat, thickness in layers:
        k, rho = mat.wavenumber(frequency, exponent), float(mat.rho.to("kg/m**3").magnitude)
        kd = k * float(thickness.to("m").magnitude)
        M = np.array([[np.cos(kd), rho / k * np.sin(kd)], [-k / rho * np.sin(kd), np.cos(kd)]]) @ M
    y = fluid.wavenumber(frequency, exponent) / float(fluid.rho.to("kg/m**3").magnitude)
    # incident 1 + reflected R in front, transmitted T behind:  [T, -i y T] = M [1 + R, -i y (1 - R)]
    lhs = np.array([[M[0, 0] + 1j * y * M[0, 1], -1.0], [M[1, 0] + 1j * y * M[1, 1], 1j * y]])
    rhs = np.array([-M[0, 0] + 1j * y * M[0, 1], -M[1, 0] + 1j * y * M[1, 1]])
    return complex(np.linalg.solve(lhs, rhs)[1])
