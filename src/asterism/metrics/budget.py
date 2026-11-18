"""A paper noise budget: what displacement noise a real array delivers through a skull.

Every simulated result of this repository takes the signal-to-noise ratio as an input. This
module estimates it from published numbers instead (docs/studies/noise_budget.md is the reading; the
inputs and their sources are data/derived/budget_inputs.yaml). Nothing here is measured, and
nothing here feeds an experiment: it is arithmetic on a link budget, kept as small functions so
that each factor can be checked, replaced by a bench measurement, or argued with on its own.

The chain, for one transmit element, one receive element and one resolution cell of tissue:

    surface pressure          p0 = transmit sensitivity x drive, capped by the exposure limits
    at the cell               p0 x A / (lambda r) x directivity x 10^(-(tissue + skull) / 20)
    scattered back            x sqrt(eta V) / r                    eta: backscatter coefficient
    at the receive element    x directivity x 10^(-(tissue + skull) / 20)
    echo voltage              x receive sensitivity
    noise voltage             sqrt(4 k T R x noise factor x gate bandwidth)
    focused over M x Q pairs  x sqrt(M Q) x coherence
    displacement noise        sigma_u = lambda / (4 pi rho)

Conventions, all of them needed to compare with the appendix:

* SNR is an AMPLITUDE ratio in 20 log10 dB (asterism.units): the echo's amplitude over the
  standard deviation of the noise in ONE quadrature. Efficiencies, noise figures and intensity
  ratios are power ratios in 10 log10 dB, as everywhere else; a loss in dB applies to pressure
  as 10^(-L / 20) and to energy as 10^(-L / 10).
* A FRAME is one full transmit-receive matrix. A displacement u is a two-way phase 4 pi u /
  lambda, and the phase noise of an echo of SNR rho is 1 / rho, so one frame reads the position
  of a cell to lambda / (4 pi rho). An on/off PAIR is a difference of two frames: sqrt(2) more.
* The appendix (E.1) writes the aggregate SNR as (height / floor) x sqrt(blocks). For a lock-in
  over N blocks, half with the stimulus on and half off, the standard error is 2 sigma_frame /
  sqrt(N); E.1's "per-block floor" is therefore 2 sigma_frame (:func:`block_floor`).
* Attenuation coefficients are pint quantities of dB per length per frequency with the dB
  carried as the number: ``Q_(0.6, "1/cm/MHz")``. A backscatter coefficient is per length (per
  steradian, which pint does not carry): ``Q_(4e-4, "1/cm")``.

``python -m asterism.metrics.budget`` prints the tables that docs/studies/noise_budget.md quotes.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

from ..constants import C_TISSUE
from ..forward.steering import steering_matrix
from ..geometry.array import random_sparse
from ..geometry.na import aperture_from_na, wavelength
from ..units import Q_, Quantity, amplitude_ratio_from_db, db_from_amplitude_ratio, quantities

K_B = Q_(1.380649e-23, "J/K")                      # exact (SI 2019)
INPUTS = Path(__file__).resolve().parents[3] / "data" / "derived" / "budget_inputs.yaml"
CASES = ("favourable", "central", "unfavourable")
LINE_APERTURE_FWHM = 0.886                         # two-way FWHM of an unapodised line aperture, in lambda z / D (E1)
DERATING = Q_(0.3, "1/cm/MHz")                     # the regulatory derating, dB per cm per MHz


def _power_ratio(db: float) -> float:
    """10^(dB / 10): efficiencies, noise figures and losses applied to energy are power ratios."""
    return float(10.0 ** (float(db) / 10.0))


def _power_db(ratio: float) -> float:
    return float(10.0 * np.log10(float(ratio)))


def _amp(db: float) -> float:
    return float(amplitude_ratio_from_db(db))


# ---- displacement from the SNR of the focused echo --------------------------------------------

@quantities(frequency="[frequency]", sound_speed="[length]/[time]")
def displacement_noise(snr_db: float, frequency: Quantity, sound_speed: Quantity = C_TISSUE) -> Quantity:
    """sigma_u = lambda / (4 pi rho): the position noise of a cell whose echo has amplitude SNR
    rho, in the measurement the SNR is quoted for (a frame, a pair, a whole acquisition)."""
    return (wavelength(frequency, sound_speed) / (4.0 * np.pi * _amp(snr_db))).to("nm")


@quantities(sigma="[length]", frequency="[frequency]", sound_speed="[length]/[time]")
def snr_db_for(sigma: Quantity, frequency: Quantity, sound_speed: Quantity = C_TISSUE) -> float:
    """The echo SNR at which :func:`displacement_noise` is ``sigma``."""
    return float(db_from_amplitude_ratio((wavelength(frequency, sound_speed) / (4.0 * np.pi * sigma)).to("").magnitude))


@quantities(frame_noise="[length]")
def pair_noise(frame_noise: Quantity) -> Quantity:
    """One on/off pair is a difference of two frames."""
    return np.sqrt(2.0) * frame_noise


@quantities(frame_noise="[length]")
def block_floor(frame_noise: Quantity) -> Quantity:
    """The per-block floor in the sense of E.1: the number that, divided by sqrt(blocks), is the
    standard error of a lock-in over blocks split evenly between on and off."""
    return 2.0 * frame_noise


@quantities(height="[length]", floor="[length]")
def aggregate_snr_db(height: Quantity, floor: Quantity, n_blocks: int) -> float:
    """E.1: 20 log10(height / per-block floor) + 10 log10(blocks)."""
    return float(db_from_amplitude_ratio((height / floor).to("").magnitude * np.sqrt(float(n_blocks))))


# ---- focusing ----------------------------------------------------------------------------------

def focused_snr_db(pair_snr_db: float, n_tx: int, n_rx: int, coherence: float = 1.0) -> float:
    """Synthetic focusing sums n_tx x n_rx entries whose echoes from the cell align and whose
    noises do not: sqrt(n_tx n_rx) in amplitude, times the share of the coherent sum that the
    uncorrected part of the skull's aberration leaves (``coherence``, 1 when it is corrected)."""
    if not 0.0 < coherence <= 1.0:
        raise ValueError(f"coherence must be in (0, 1]; got {coherence}")
    return float(pair_snr_db + db_from_amplitude_ratio(np.sqrt(float(n_tx) * float(n_rx)) * coherence))


@quantities(delay_rms="[time]", frequency="[frequency]")
def coherence(delay_rms: Quantity, frequency: Quantity) -> float:
    """Two-way loss of the coherent sum to an uncorrected arrival-time error, independent and
    Gaussian per element: exp(-s^2 / 2) on transmit and again on receive, s = 2 pi f x delay."""
    s = float((2.0 * np.pi * frequency * delay_rms).to("").magnitude)
    return float(np.exp(-s * s))


# ---- the echo of one cell on one transmit-receive pair -----------------------------------------

@quantities(transmit_sensitivity="[pressure]/[electric_potential]", drive="[electric_potential]")
def surface_pressure(transmit_sensitivity: Quantity, drive: Quantity) -> Quantity:
    """Peak pressure at the element's face."""
    return (transmit_sensitivity * drive).to("MPa")


@quantities(element_area="[area]", lam="[length]", distance="[length]")
def spreading(element_area: Quantity, lam: Quantity, distance: Quantity) -> float:
    """A / (lambda r): on-axis pressure over surface pressure for an element in its far field,
    or at the focus of its lens in the dimension where it has one."""
    return float((element_area / (lam * distance)).to("").magnitude)


@quantities(element_width="[length]", lam="[length]", angle="[]")
def directivity(element_width: Quantity, lam: Quantity, angle: Quantity) -> float:
    """cos(theta) sinc(a sin(theta) / lambda): the obliquity the harness's steering uses, times
    the pattern of an element ``a`` wide."""
    th = float(angle.to("rad").magnitude)
    return float(np.cos(th) * np.sinc(float((element_width / lam).to("").magnitude) * np.sin(th)))


@quantities(coefficient="1/[length]/[frequency]", frequency="[frequency]", path="[length]")
def attenuation_db(coefficient: Quantity, frequency: Quantity, path: Quantity) -> float:
    """One-way loss in dB of a path through tissue whose attenuation is linear in frequency."""
    return float((coefficient * frequency * path).to("").magnitude)


@quantities(thickness="[length]", rate="1/[length]")
def skull_loss_db(thickness: Quantity, rate: Quantity, interface_db: float = 0.0) -> float:
    """One-way insertion loss of a skull: the two faces plus a rate (dB per length at the working
    frequency) times the thickness."""
    return float(interface_db + (rate * thickness).to("").magnitude)


@quantities(surface="[pressure]")
def incident_pressure(surface: Quantity, spreading_gain: float, element_factor: float, loss_db: float) -> Quantity:
    """Pressure at the cell from one element."""
    return (surface * spreading_gain * element_factor * _amp(-loss_db)).to("kPa")


@quantities(lam="[length]", depth="[length]", height="[length]")
def elevation_width(lam: Quantity, depth: Quantity, height: Quantity) -> Quantity:
    """Two-way FWHM across the scan plane of an element ``height`` tall whose lens is focused at
    ``depth``: the line-aperture figure 0.886 lambda z / D that E1 measured laterally."""
    return (LINE_APERTURE_FWHM * lam * depth / height).to("mm")


@quantities(frequency="[frequency]")
def pulse_durations(frequency: Quantity, fractional_bandwidth: float) -> tuple:
    """(integral of env, integral of env^2) for the harness's pulse: a Gaussian envelope of the
    given -6 dB fractional bandwidth (docs/design/measurement_chain.md, 2.1). The first sets what a
    long flat gate collects, the second the energy of the pulse and the matched bandwidth."""
    sigma_f = fractional_bandwidth * frequency / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    sigma_t = (1.0 / (2.0 * np.pi * sigma_f)).to("us")
    return np.sqrt(2.0 * np.pi) * sigma_t, np.sqrt(np.pi) * sigma_t


@quantities(lateral="[length]", elevation="[length]", axial="[length]")
def cell_volume(lateral: Quantity, elevation: Quantity, axial: Quantity) -> Quantity:
    """The resolution cell as the product of its three widths. The energy-equivalent width of a
    two-way sinc^2 response is 0.75 of its width at half maximum, so in the two lateral
    dimensions together this overstates the echo's SNR by up to 2.5 dB; that is not carried."""
    return (lateral * elevation * axial).to("mm**3")


@quantities(eta_ref="1/[length]", f_ref="[frequency]", frequency="[frequency]")
def backscatter(eta_ref: Quantity, f_ref: Quantity, frequency: Quantity, exponent: float) -> Quantity:
    """A backscatter coefficient measured at ``f_ref`` carried to ``frequency`` as f^exponent."""
    return (eta_ref * float((frequency / f_ref).to("").magnitude) ** float(exponent)).to("1/m")


@quantities(eta="1/[length]", volume="[volume]", distance="[length]")
def scattered_fraction(eta: Quantity, volume: Quantity, distance: Quantity) -> float:
    """sqrt(eta V) / r: RMS pressure a volume V of diffuse scatterers returns to a point r away,
    over the pressure incident on it (scattered intensity = incident x eta V / r^2)."""
    return float((np.sqrt((eta * volume).to("m**2").magnitude) / distance.to("m").magnitude))


@quantities(surface="[pressure]", element_area="[area]", lam="[length]", distance="[length]", eta="1/[length]",
            volume="[volume]")
def echo_pressure(surface: Quantity, element_area: Quantity, lam: Quantity, distance: Quantity, element_factor: float,
                  tissue_loss_db: float, skull_loss_db: float, eta: Quantity, volume: Quantity) -> Quantity:
    """RMS pressure at the receive element of the echo one cell returns to one transmit element.
    ``element_factor`` is the directivity (and extra path) of one element, applied each way."""
    one_way = element_factor * _amp(-(tissue_loss_db + skull_loss_db))
    out = surface * spreading(element_area, lam, distance) * one_way * scattered_fraction(eta, volume, distance) * one_way
    return out.to("Pa")


@quantities(resistance="[resistance]", area="[area]", impedance="[pressure]*[time]/[length]")
def receive_sensitivity(efficiency_db: float, resistance: Quantity, area: Quantity, impedance: Quantity) -> Quantity:
    """Open-circuit volts per pascal of an element of source resistance R and area A that turns
    the share ``efficiency_db`` (a power ratio, <= 0 dB) of the acoustic power it intercepts into
    available electrical power: M^2 p^2 / (8 R) = efficiency x p^2 A / (2 Z)."""
    if efficiency_db > 0.0:
        raise ValueError(f"an element cannot deliver more than it intercepts; got {efficiency_db} dB")
    return ((4.0 * resistance * area * _power_ratio(efficiency_db) / impedance) ** 0.5).to("uV/Pa")


@quantities(sensitivity="[electric_potential]/[pressure]", resistance="[resistance]", area="[area]",
            impedance="[pressure]*[time]/[length]")
def receive_efficiency_db(sensitivity: Quantity, resistance: Quantity, area: Quantity, impedance: Quantity) -> float:
    """The inverse of :func:`receive_sensitivity`: above 0 dB a quoted sensitivity is not physical."""
    return _power_db((sensitivity**2 * impedance / (4.0 * resistance * area)).to("").magnitude)


@quantities(transmit_sensitivity="[pressure]/[electric_potential]", drive="[electric_potential]", element_area="[area]",
            lam="[length]", distance="[length]", eta="1/[length]", volume="[volume]",
            receive_sensitivity="[electric_potential]/[pressure]")
def echo_per_pair(transmit_sensitivity: Quantity, drive: Quantity, element_area: Quantity, lam: Quantity,
                  distance: Quantity, directivity: float, tissue_loss_db: float, skull_loss_db: float, eta: Quantity,
                  volume: Quantity, receive_sensitivity: Quantity) -> Quantity:
    """Echo voltage of one cell on one transmit-receive pair, from the transducer's two
    sensitivities and everything between them."""
    p = echo_pressure(surface_pressure(transmit_sensitivity, drive), element_area, lam, distance, directivity,
                      tissue_loss_db, skull_loss_db, eta, volume)
    return (receive_sensitivity * p).to("nV")


# ---- the noise of one pair ---------------------------------------------------------------------

@quantities(resistance="[resistance]", temperature="[temperature]")
def thermal_noise_density(resistance: Quantity, temperature: Quantity) -> Quantity:
    """sqrt(4 k T R), one-sided."""
    return ((4.0 * K_B * temperature * resistance) ** 0.5).to("nV/Hz**0.5")


@quantities(amplifier_density="[electric_potential]/[frequency]**0.5", resistance="[resistance]",
            temperature="[temperature]")
def noise_figure_db(amplifier_density: Quantity, resistance: Quantity, temperature: Quantity) -> float:
    """10 log10(1 + e_amp^2 / (4 k T R)): what an amplifier's input-referred voltage noise adds to
    the thermal noise of the source it is connected to (its current noise is not carried)."""
    return _power_db(1.0 + ((amplifier_density / thermal_noise_density(resistance, temperature)) ** 2).to("").magnitude)


@quantities(pulse_duration="[time]", energy_duration="[time]")
def gate_bandwidth(pulse_duration: Quantity, energy_duration: Quantity, gate: Quantity | None = None) -> Quantity:
    """Noise bandwidth B of the range gate, defined so that amplitude SNR = echo peak / (noise
    density x sqrt(B)). A gate matched to the pulse has B = 1 / integral(env^2); a flat gate of
    duration T that holds the whole pulse has B = T / (integral env)^2 and is never better."""
    matched = (1.0 / energy_duration).to("MHz")
    if gate is None:
        return matched
    flat = (gate / pulse_duration**2).to("MHz")
    return flat if flat > matched else matched


@quantities(resistance="[resistance]", temperature="[temperature]", bandwidth="[frequency]")
def noise_per_pair(resistance: Quantity, temperature: Quantity, noise_figure_db: float, bandwidth: Quantity) -> Quantity:
    """Noise voltage of one transmit-receive pair in one quadrature: source thermal noise times
    the noise factor, in the gate bandwidth."""
    return (thermal_noise_density(resistance, temperature) * np.sqrt(_power_ratio(noise_figure_db)) * bandwidth**0.5).to("nV")


@quantities(echo="[electric_potential]", noise="[electric_potential]")
def pair_snr_db(echo: Quantity, noise: Quantity) -> float:
    return float(db_from_amplitude_ratio((echo / noise).to("").magnitude))


# ---- converter, clock, temperature -------------------------------------------------------------

@quantities(full_scale="[electric_potential]")
def quantisation_noise(full_scale: Quantity, bits: int, dither_lsb: float = 0.0) -> Quantity:
    """RMS error per sample of an ideal converter of step q = full scale / 2^bits: q / sqrt(12),
    with ``dither_lsb`` steps RMS of Gaussian dither added in quadrature. The uniform figure
    holds only WITH dither: E12 (docs/design/measurement_chain.md 7.4) found the undithered error does
    not average, and half a step of dither makes it noise that does."""
    q = full_scale / 2.0 ** int(bits)
    return (q * np.sqrt(1.0 / 12.0 + float(dither_lsb) ** 2)).to("uV")


@quantities(full_scale="[electric_potential]", sample_rate="[frequency]")
def adc_noise_density(full_scale: Quantity, bits: int, sample_rate: Quantity, gain_db: float,
                      dither_lsb: float = 0.0) -> Quantity:
    """The converter's noise as a density at the amplifier's input: spread over the Nyquist band
    and divided by the gain ahead of it."""
    return (quantisation_noise(full_scale, bits, dither_lsb) / (sample_rate / 2.0) ** 0.5 / _amp(gain_db)).to("nV/Hz**0.5")


@quantities(full_scale="[electric_potential]", sample_rate="[frequency]")
def adc_noise_density_from_snr(full_scale: Quantity, snr_dbfs: float, sample_rate: Quantity, gain_db: float) -> Quantity:
    """The same from a data sheet's SNR (a full-scale sine over the noise in the Nyquist band): a
    real converter is noisier than its step, and that noise is its own dither."""
    rms = full_scale / (2.0 * np.sqrt(2.0)) * _amp(-snr_dbfs)
    return (rms / (sample_rate / 2.0) ** 0.5 / _amp(gain_db)).to("nV/Hz**0.5")


@quantities(feature_depth="[length]", gate="[time]", sound_speed="[length]/[time]")
def gate_dilution_db(feature_depth: Quantity, gate: Quantity, sound_speed: Quantity = C_TISSUE) -> float:
    """What a front end that keeps ONE number per trace and range gate (the harness's) loses on a
    displaced layer thinner than the gate: the layer's echo is the share 2 d / (c T) of the
    gate's energy while the noise is the whole gate's. In SNR (amplitude) dB; 0 when it fills it."""
    return float(min(0.0, _power_db((2.0 * feature_depth / (sound_speed * gate)).to("").magnitude)))


@quantities(noise_density="[electric_potential]/[frequency]**0.5", bandwidth="[frequency]",
            full_scale="[electric_potential]")
def dither_lsb(noise_density: Quantity, gain_db: float, bandwidth: Quantity, full_scale: Quantity, bits: int) -> float:
    """RMS of the front end's own noise at the converter, in steps: the dither it supplies."""
    return float((noise_density * _amp(gain_db) * bandwidth**0.5 / (full_scale / 2.0 ** int(bits))).to("").magnitude)


@quantities(jitter="[time]", sound_speed="[length]/[time]")
def jitter_displacement(jitter: Quantity, sound_speed: Quantity = C_TISSUE) -> Quantity:
    """A timing error t between transmit and sampling reads as a displacement c t / 2."""
    return (sound_speed * jitter / 2.0).to("nm")


@quantities(path="[length]", delta_t="[temperature]", dc_dt="[length]/[time]/[temperature]",
            sound_speed="[length]/[time]")
def thermal_displacement(path: Quantity, delta_t: Quantity, dc_dt: Quantity, sound_speed: Quantity = C_TISSUE) -> Quantity:
    """A temperature change over a path changes the echo's arrival time as a displacement of
    path x (dc/dT) x dT / c would (magnitude; warmer water-like tissue reads as closer)."""
    return (path * dc_dt * delta_t / sound_speed).to("nm")


# ---- the exposure limits as a cap on the drive -------------------------------------------------

@quantities(frequency="[frequency]")
def mi_pressure_cap(mechanical_index: float, frequency: Quantity) -> Quantity:
    """Derated peak rarefactional pressure at which MI = p [MPa] / sqrt(f [MHz]) reaches the limit."""
    return Q_(float(mechanical_index) * np.sqrt(float(frequency.to("MHz").magnitude)), "MPa")


@quantities(pressure="[pressure]", frequency="[frequency]")
def mechanical_index(pressure: Quantity, frequency: Quantity) -> float:
    return float(pressure.to("MPa").magnitude / np.sqrt(float(frequency.to("MHz").magnitude)))


@quantities(frequency="[frequency]", distance="[length]", coefficient="1/[length]/[frequency]")
def derating_db(frequency: Quantity, distance: Quantity, coefficient: Quantity = DERATING) -> float:
    """What the regulatory derating takes off a water measurement at ``distance``."""
    return attenuation_db(coefficient, frequency, distance)


@quantities(pressure="[pressure]", impedance="[pressure]*[time]/[length]")
def pulse_intensity(pressure: Quantity, impedance: Quantity) -> Quantity:
    """p^2 / (2 Z) for a pulse of peak pressure p."""
    return (pressure**2 / (2.0 * impedance)).to("W/cm**2")


@quantities(pressure="[pressure]", impedance="[pressure]*[time]/[length]", energy_duration="[time]", rate="[frequency]")
def time_average_intensity(pressure: Quantity, impedance: Quantity, energy_duration: Quantity, rate: Quantity) -> Quantity:
    """Pulse intensity x integral(env^2) x repetition rate."""
    return (pulse_intensity(pressure, impedance) * energy_duration * rate).to("mW/cm**2")


@quantities(transmit_sensitivity="[pressure]/[electric_potential]", frequency="[frequency]")
def drive_cap(transmit_sensitivity: Quantity, mechanical_index: float, frequency: Quantity) -> Quantity:
    """The drive at which an element's face reaches the mechanical-index limit."""
    return (mi_pressure_cap(mechanical_index, frequency) / transmit_sensitivity).to("V")


@quantities(ispta="[power]/[area]", block="[time]", eta="1/[length]", volume="[volume]", aperture_area="[area]",
            distance="[length]", temperature="[temperature]")
def exposure_bound_snr_db(ispta: Quantity, block: Quantity, forward_loss_db: float, derating_db: float, eta: Quantity,
                          volume: Quantity, aperture_area: Quantity, distance: Quantity, return_loss_db: float,
                          efficiency_db: float, noise_figure_db: float, temperature: Quantity) -> float:
    """The focused SNR of one cell in one block that no transmit scheme can exceed while the
    derated time-average intensity at the cell's depth stays at ``ispta``.

    Energy argument, independent of how the pulses are coded or steered: the fluence at the cell
    is I_SPTA.3 x block, corrected from the derated to the true path; the cell returns fluence x
    eta x V per steradian; the aperture subtends A / r^2; and a matched receiver has
    rho^2 = 2 x efficiency x E / (k T F)."""
    fluence = ispta * block * _power_ratio(-(forward_loss_db - derating_db))
    energy = fluence * eta * volume * (aperture_area / distance**2) * _power_ratio(-return_loss_db)
    rho2 = (2.0 * _power_ratio(efficiency_db) * energy / (K_B * temperature * _power_ratio(noise_figure_db))).to("").magnitude
    return float(db_from_amplitude_ratio(np.sqrt(rho2)))


# ---- the same requirement in the harness's matrix ----------------------------------------------

@quantities(height="[length]", lam="[length]", extent="[length]", effective_extent="[length]")
def level0_fraction(height: Quantity, lam: Quantity, extent: Quantity, effective_extent: Quantity,
                    obliquity: float = 1.0) -> float:
    """Norm of the change a displaced patch makes over the norm of the resting matrix, for white
    reflectivity on the focal line: (4 pi u / lambda) x obliquity x sqrt(extent / effective
    extent). ``extent`` is the integral of the patch profile squared; the effective extent is the
    length of line that returns the energy the whole ROI does at the on-axis sensitivity."""
    phase = float((4.0 * np.pi * height / lam).to("").magnitude)
    return float(phase * obliquity * np.sqrt((extent / effective_extent).to("").magnitude))


def aggregate_over_entry(fraction: float, n_tx: int, n_rx: int, n_blocks: int) -> float:
    """Aggregate matched-filter SNR of a change that is ``fraction`` of the resting matrix norm,
    over the echo SNR of one matrix entry in one block: fraction x sqrt(M Q) x sqrt(N) / 2 (the 2
    is the lock-in over blocks split between on and off). No null loss is taken."""
    return float(fraction * np.sqrt(float(n_tx) * float(n_rx)) * np.sqrt(float(n_blocks)) / 2.0)


@quantities(depth="[length]", lam="[length]", roi="[length]", step="[length]")
def matrix_geometry(n_elements: int, na: float, depth: Quantity, lam: Quantity, roi: Quantity, layout_seed: int = 0,
                    step: Quantity = Q_(50.0, "um")) -> dict:
    """What :func:`level0_fraction` needs from the harness's geometry (``forward.steering`` on the
    patch aperture): the effective extent of the ROI, sum |E(x)|^2 dx / |E(0)|^2, and the RMS over
    pairs of (cos theta_m + cos theta_q) / 2 that the displacement kernel carries."""
    ap = random_sparse(int(n_elements), aperture_from_na(na, depth), np.random.default_rng(layout_seed))
    lo, hi = (float(v) for v in roi.to("um").magnitude)
    dx = float(step.to("um").magnitude)
    x = np.arange(lo, hi + 0.5 * dx, dx)
    pts = np.zeros((x.size, 3))
    pts[:, 0] = x
    pts[:, 2] = float(depth.to("um").magnitude)
    a = steering_matrix(ap, Q_(pts, "um"), lam)
    energy = np.sum(np.abs(a) ** 2, axis=0) ** 2                               # |a a^T|_F^2 at each x
    centre = int(np.argmin(np.abs(x)))
    w = np.abs(a[:, centre]) ** 2
    w = w / w.sum()
    el = ap.positions.to("um").magnitude
    cos_t = float(depth.to("um").magnitude) / np.linalg.norm(pts[centre][None, :] - el, axis=1)
    mean, mean_sq = float(w @ cos_t), float(w @ cos_t**2)
    return {"effective_extent": Q_(float(energy.sum() * dx / energy[centre]), "um").to("mm"),
            "obliquity": float(np.sqrt(0.5 * (mean_sq + mean * mean)))}


# ---- the inputs and the assembled budget -------------------------------------------------------

GROUPS = {   # what moves together in the one-at-a-time sensitivity
    "skull_loss": ("skull_loss",),
    "backscatter": ("backscatter_reference", "backscatter_exponent"),
    "receive_efficiency": ("receive_efficiency",),
    "element_height": ("element_height",),
    "tissue_attenuation": ("tissue_attenuation",),
    "source_resistance": ("source_resistance",),
    "amplifier_noise": ("amplifier_noise",),
    "residual_aberration": ("residual_aberration",),
}
HARDWARE_GROUPS = {"transmit_sensitivity": ("transmit_sensitivity",), "drive": ("drive",)}


def load_inputs(path: Path = INPUTS) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def pick(inputs: dict, name: str, case: str = "central"):
    """The value of input ``name`` at ``case``; an input without a range has its value at all three."""
    if case not in CASES:
        raise ValueError(f"case must be one of {CASES}; got {case!r}")
    item = inputs["inputs"][name]
    return item["value"] if case == "central" else item.get(case, item["value"])


def _by_thickness(table: dict, thickness_mm: float) -> float:
    keys = sorted(float(k) for k in table)
    return float(np.interp(float(thickness_mm), keys, [float(table[k]) for k in keys]))


def _element_factor(pitch: Quantity, lam: Quantity, aperture: Quantity, depth: Quantity) -> float:
    """RMS over a filled aperture of one element's directivity times its extra spreading z / d."""
    half = float((aperture / 2.0).to("mm").magnitude)
    theta = np.arctan(np.linspace(-half, half, 513) / float(depth.to("mm").magnitude))
    f = np.cos(theta) ** 2 * np.sinc(float((pitch / lam).to("").magnitude) * np.sin(theta))   # directivity() x cos(theta)
    return float(np.sqrt(np.mean(f * f)))


def budget(inputs: dict, thickness_mm: float, case: str = "central", overrides: dict | None = None) -> dict:
    """The link budget for one skull thickness with every input at ``case``, except those named
    in ``overrides`` ({input: case}). Three rungs of drive:

    ``hardware``        single-element firing at transmit sensitivity x drive (both unsourced)
    ``mi_cap``          single-element firing with the element's face at the mechanical-index limit
    ``exposure_bound``  any coding of the transmissions, I_SPTA.3 reached at the cell's depth
    """
    overrides = overrides or {}

    def val(name):
        return pick(inputs, name, overrides.get(name, case))

    op, lim = inputs["operating_point"], inputs["exposure_limits"]
    f, c = Q_(float(op["frequency_mhz"]), "MHz"), Q_(float(op["sound_speed_m_s"]), "m/s")
    lam, z, n = wavelength(f, c), Q_(float(op["depth_mm"]), "mm"), int(op["n_elements"])
    block, n_blocks = Q_(float(op["block_ms"]), "ms"), int(op["n_blocks"])
    temperature = Q_(float(op["noise_temperature_k"]), "K")
    aperture = aperture_from_na(float(op["na"]), z)
    pitch, height = aperture / n, Q_(float(val("element_height")), "mm")
    area = (pitch * height).to("mm**2")
    t_p, t_e = pulse_durations(f, float(op["fractional_bandwidth"]))
    lateral, elevation, axial = Q_(float(op["lateral_width_um"]), "um"), elevation_width(lam, z, height), (c * t_e / 2.0).to("mm")
    volume = cell_volume(lateral, elevation, axial)
    eta = backscatter(Q_(float(val("backscatter_reference")), "1/cm"), Q_(float(inputs["inputs"]["backscatter_reference"]["at_mhz"]), "MHz"),
                      f, float(val("backscatter_exponent")))
    skull = val("skull_loss")
    thickness = Q_(float(thickness_mm), "mm")
    skull_db = skull_loss_db(thickness, Q_(float(skull["rate_db_per_mm"]), "1/mm"), float(skull["interface_db"]))
    tissue_db = attenuation_db(Q_(float(val("tissue_attenuation")), "1/cm/MHz"), f, z - thickness)
    factor = _element_factor(pitch, lam, aperture, z)
    impedance = (Q_(float(val("density")), "kg/m**3") * c).to("Pa*s/m")
    resistance = Q_(float(val("source_resistance")), "ohm")
    sens = receive_sensitivity(float(val("receive_efficiency")), resistance, area, impedance)
    nf_db = noise_figure_db(Q_(float(val("amplifier_noise")), "nV/Hz**0.5"), resistance, temperature)
    bandwidth = gate_bandwidth(t_p, t_e)
    noise = noise_per_pair(resistance, temperature, nf_db, bandwidth)
    delay = Q_(float(val("residual_aberration")) * _by_thickness(inputs["inputs"]["aberration_delay"]["value"], thickness_mm), "ns")
    coh = coherence(delay, f)
    cap = mi_pressure_cap(float(lim["mechanical_index"]["value"]), f)
    need_db = snr_db_for(Q_(float(inputs["appendix"]["per_block_floor_nm"]), "nm") / 2.0, f, c)
    height_nm = Q_(float(inputs["appendix"]["level0_height_nm"]), "nm")

    def finish(focused_db: float, extra: dict) -> dict:
        frame = displacement_noise(focused_db, f, c)
        floor = block_floor(frame)
        return {**extra, "focused_snr_db": float(focused_db), "frame_noise_nm": float(frame.to("nm").magnitude),
                "pair_noise_nm": float(pair_noise(frame).to("nm").magnitude), "block_floor_nm": float(floor.to("nm").magnitude),
                "aggregate_snr_db": aggregate_snr_db(height_nm, floor, n_blocks), "short_of_8nm_db": float(need_db - focused_db)}

    def firing(surface: Quantity) -> dict:
        p_cell = incident_pressure(surface, spreading(area, lam, z), factor, tissue_db + skull_db)
        p_echo = echo_pressure(surface, area, lam, z, factor, tissue_db, skull_db, eta, volume)
        pair_db = pair_snr_db(sens * p_echo, noise)
        return finish(focused_snr_db(pair_db, n, n, coh),
                      {"surface_pressure_mpa": float(surface.to("MPa").magnitude), "mechanical_index": mechanical_index(surface, f),
                       "ispta_mw_cm2": float(time_average_intensity(surface, impedance, t_e, 1.0 / block).to("mW/cm**2").magnitude),
                       "incident_kpa": float(p_cell.to("kPa").magnitude), "echo_pa": float(p_echo.to("Pa").magnitude),
                       "pair_snr_db": pair_db})

    hardware = surface_pressure(Q_(float(val("transmit_sensitivity")), "kPa/V"), Q_(float(val("drive")), "V"))
    one_way_db = tissue_db + skull_db
    bound_db = exposure_bound_snr_db(
        Q_(float(lim["ispta3_mw_cm2"]["value"]), "mW/cm**2"), block, one_way_db, derating_db(f, z), eta, volume,
        (aperture * height).to("mm**2"), z, one_way_db - float(db_from_amplitude_ratio(factor)), float(val("receive_efficiency")),
        nf_db, temperature) + float(db_from_amplitude_ratio(coh))      # the receiving elements' directivity is a power factor^2
    return {
        "thickness_mm": float(thickness_mm), "case": case,
        "cell": {"lateral_um": float(lateral.to("um").magnitude), "elevation_mm": float(elevation.to("mm").magnitude),
                 "axial_mm": float(axial.to("mm").magnitude), "volume_mm3": float(volume.to("mm**3").magnitude)},
        "element_area_mm2": float(area.to("mm**2").magnitude), "element_factor_db": float(db_from_amplitude_ratio(factor)),
        "skull_one_way_db": skull_db, "tissue_one_way_db": tissue_db, "eta_per_m": float(eta.to("1/m").magnitude),
        "receive_sensitivity_uv_pa": float(sens.to("uV/Pa").magnitude), "noise_figure_db": nf_db,
        "noise_density_nv_rthz": float((noise / bandwidth**0.5).to("nV/Hz**0.5").magnitude),
        "noise_equivalent_pressure_mpa_rthz": float((noise / bandwidth**0.5 / sens).to("mPa/Hz**0.5").magnitude),
        "gate_bandwidth_mhz": float(bandwidth.to("MHz").magnitude), "coherence": coh, "needed_focused_snr_db": need_db,
        "hardware": firing(hardware if hardware < cap else cap), "mi_cap": firing(cap),
        "exposure_bound": finish(bound_db, {}),
    }


def sensitivity(inputs: dict, thickness_mm: float, rung: str = "mi_cap") -> list:
    """One group of inputs at a time between its favourable and unfavourable ends, the others
    central: the focused SNR at each end and the span, largest first."""
    groups = dict(GROUPS, **(HARDWARE_GROUPS if rung == "hardware" else {}))
    out = []
    for name, members in groups.items():
        ends = {case: budget(inputs, thickness_mm, "central", {m: case for m in members})[rung]["focused_snr_db"]
                for case in ("favourable", "unfavourable")}
        out.append({"input": name, "favourable_db": ends["favourable"], "unfavourable_db": ends["unfavourable"],
                    "span_db": ends["favourable"] - ends["unfavourable"]})
    return sorted(out, key=lambda s: -s["span_db"])


def _nm(x: float) -> str:
    return f"{x / 1000.0:.3g} um" if x >= 1000.0 else f"{x:.3g} nm"


def render(inputs: dict | None = None) -> str:
    """The tables of docs/studies/noise_budget.md, as markdown."""
    inputs = inputs if inputs is not None else load_inputs()
    op, app = inputs["operating_point"], inputs["appendix"]
    f, c = Q_(float(op["frequency_mhz"]), "MHz"), Q_(float(op["sound_speed_m_s"]), "m/s")
    lam, n, n_blocks = wavelength(f, c), int(op["n_elements"]), int(op["n_blocks"])
    floor = Q_(float(app["per_block_floor_nm"]), "nm")
    need = snr_db_for(floor / 2.0, f, c)
    geo = matrix_geometry(n, float(op["na"]), Q_(float(op["depth_mm"]), "mm"), lam, Q_([float(v) for v in op["roi_mm"]], "mm"))
    w = Q_(float(op["lateral_width_um"]), "um")
    height = Q_(float(app["level0_height_nm"]), "nm")
    fractions = {"boxcar": level0_fraction(height, lam, w, geo["effective_extent"], geo["obliquity"]),
                 "gaussian": level0_fraction(height, lam, w * np.sqrt(np.pi / (8.0 * np.log(2.0))), geo["effective_extent"], geo["obliquity"]),
                 "design pass": float(app["level0_fraction_design_pass"])}
    lines = ["### What the appendix assumes, as an echo SNR", "",
             f"- {floor.to('nm').magnitude:g} nm per block (E.1) is {floor.to('nm').magnitude / 2:g} nm per frame: "
             f"{need:.1f} dB of focused echo SNR per frame and resolution cell ({snr_db_for(floor, f, c):.1f} dB if the "
             f"{floor.to('nm').magnitude:g} nm were the noise of the quantity itself; {snr_db_for(floor / np.sqrt(2.0), f, c):.1f} dB "
             "per frame if it were one on/off pair).",
             f"- Effective extent of the ROI {geo['effective_extent'].to('mm').magnitude:.1f} mm, obliquity "
             f"{geo['obliquity']:.4f} (forward.steering, {n} elements)."]
    for name, frac in fractions.items():
        ratio = aggregate_over_entry(frac, n, n, n_blocks)
        lines.append(f"- level-0 change over resting matrix norm, {name}: {frac:.3g}; aggregate over entry SNR {ratio:.3f}; "
                     f"{float(app['aggregate_snr_db']):g} dB needs {float(app['aggregate_snr_db']) - float(db_from_amplitude_ratio(ratio)):.1f} dB "
                     "per entry per block")
    lines += ["", "### Focused echo SNR per frame and cell, per-block floor (E.1 sense), aggregate SNR of "
              f"{height.to('nm').magnitude:g} nm over {n_blocks} blocks", "",
              "| skull | rung | favourable | central | unfavourable | short of 8 nm at the central estimate |", "|---|---|---|---|---|---|"]
    rungs = (("hardware", "single-element firing, hardware drive"), ("mi_cap", "single-element firing, MI at the limit"),
             ("exposure_bound", "any coding, I_SPTA.3 at the limit"))
    for t in inputs["skull_thickness_mm"]:
        by_case = {case: budget(inputs, t, case) for case in CASES}
        for key, label in rungs:
            cells = [f"{by_case[case][key]['focused_snr_db']:.1f} dB, {_nm(by_case[case][key]['block_floor_nm'])}, "
                     f"{by_case[case][key]['aggregate_snr_db']:.1f} dB" for case in CASES]
            lines.append(f"| {t:g} mm | {label} | " + " | ".join(cells) + f" | {by_case['central'][key]['short_of_8nm_db']:.1f} dB |")
    lines += ["", "### One input at a time (single-element firing at the MI limit): span of the focused SNR", "",
              "| input | " + " | ".join(f"{t:g} mm" for t in inputs["skull_thickness_mm"]) + " | status |", "|---|" + "---|" * (len(inputs["skull_thickness_mm"]) + 1)]
    spans = {t: {s["input"]: s for s in sensitivity(inputs, t)} for t in inputs["skull_thickness_mm"]}
    first = inputs["skull_thickness_mm"][0]
    for name in sorted(spans[first], key=lambda k: -spans[first][k]["span_db"]):
        status = ", ".join(sorted({inputs["inputs"][m]["status"] for m in GROUPS[name]}))
        lines.append(f"| {name} | " + " | ".join(f"{spans[t][name]['span_db']:.1f} dB" for t in inputs["skull_thickness_mm"]) + f" | {status} |")
    rss = {t: float(np.sqrt(sum((s["span_db"] / 2.0) ** 2 for s in spans[t].values()))) for t in inputs["skull_thickness_mm"]}
    lines.append("| root sum of squares of the half spans | " + " | ".join(f"+-{rss[t]:.1f} dB" for t in inputs["skull_thickness_mm"]) + " | |")
    lines += ["", "### Per-block floor (E.1 sense): central estimate and its root-sum-of-squares range", "",
              "| skull | rung | central | range | aggregate SNR of the central floor |", "|---|---|---|---|---|"]
    for t in inputs["skull_thickness_mm"]:
        cen_t = budget(inputs, t, "central")
        for key, label in rungs:
            half = float(np.sqrt(sum((s["span_db"] / 2.0) ** 2 for s in sensitivity(inputs, t, key))))
            snr = cen_t[key]["focused_snr_db"]
            ends = [float(block_floor(displacement_noise(snr + sign * half, f, c)).to("nm").magnitude) for sign in (+1.0, -1.0)]
            lines.append(f"| {t:g} mm | {label} | {snr:.1f} dB, {_nm(cen_t[key]['block_floor_nm'])} | +-{half:.1f} dB: {_nm(ends[0])} to "
                         f"{_nm(ends[1])} | {cen_t[key]['aggregate_snr_db']:.1f} dB ({cen_t[key]['aggregate_snr_db'] - half:.1f} to "
                         f"{cen_t[key]['aggregate_snr_db'] + half:.1f}) |")
    cen = budget(inputs, first, "central")
    lines += ["", f"### The chain at the central estimate, {first:g} mm, single-element firing at the MI limit", "",
              f"- element {cen['element_area_mm2']:.2f} mm^2; cell {cen['cell']['lateral_um']:.0f} um x {cen['cell']['elevation_mm']:.2f} mm x "
              f"{cen['cell']['axial_mm']:.3f} mm = {cen['cell']['volume_mm3']:.2f} mm^3; backscatter {cen['eta_per_m']:.3g} per m per sr",
              f"- face {cen['mi_cap']['surface_pressure_mpa']:.2f} MPa (MI {cen['mi_cap']['mechanical_index']:.2f}; I_SPTA at the face "
              f"{cen['mi_cap']['ispta_mw_cm2']:.1f} mW/cm^2); skull {cen['skull_one_way_db']:.1f} dB and tissue {cen['tissue_one_way_db']:.1f} dB "
              f"one way; element factor {cen['element_factor_db']:.2f} dB",
              f"- at the cell {cen['mi_cap']['incident_kpa']:.1f} kPa; echo at the receive element {cen['mi_cap']['echo_pa']:.3g} Pa",
              f"- receive sensitivity {cen['receive_sensitivity_uv_pa']:.1f} uV/Pa; noise {cen['noise_density_nv_rthz']:.2f} nV/rtHz "
              f"(noise figure {cen['noise_figure_db']:.2f} dB) = {cen['noise_equivalent_pressure_mpa_rthz']:.3f} mPa/rtHz in "
              f"{cen['gate_bandwidth_mhz']:.2f} MHz",
              f"- per pair {cen['mi_cap']['pair_snr_db']:.1f} dB; focused {cen['mi_cap']['focused_snr_db']:.1f} dB; per frame "
              f"{_nm(cen['mi_cap']['frame_noise_nm'])}, per pair of frames {_nm(cen['mi_cap']['pair_noise_nm'])}, per-block floor "
              f"{_nm(cen['mi_cap']['block_floor_nm'])}",
              ""] + _side_budgets(inputs, cen) + [
              "", "### Inputs", "", "| input | value | favourable | unfavourable | unit | status |", "|---|---|---|---|---|---|"]
    for name, item in inputs["inputs"].items():
        lines.append(f"| {name} | {item['value']} | {item.get('favourable', '')} | {item.get('unfavourable', '')} | {item['unit']} | {item['status']} |")
    return "\n".join(lines)


def _side_budgets(inputs: dict, cen: dict) -> list:
    """Converter, clock and temperature: the numbers docs/studies/noise_budget.md quotes for them."""
    op, conv, clock, temp = inputs["operating_point"], inputs["converter"], inputs["clock"], inputs["temperature"]
    c = Q_(float(op["sound_speed_m_s"]), "m/s")
    n, z, block = int(op["n_elements"]), Q_(float(op["depth_mm"]), "mm"), Q_(float(op["block_ms"]), "ms")
    fs, rate, bits = Q_(float(conv["full_scale_vpp"]["value"]), "V"), Q_(float(conv["sample_rate_msps"]["value"]), "MHz"), int(conv["bits"]["value"])
    hi, lo = float(conv["gain_db"]["value"]), float(conv["gain_db"]["low"])
    front = cen["noise_density_nv_rthz"]
    real = {g: float(adc_noise_density_from_snr(fs, float(conv["snr_dbfs"]["value"]), rate, g).to("nV/Hz**0.5").magnitude) for g in (hi, lo)}
    ideal = float(adc_noise_density(fs, bits, rate, hi).to("nV/Hz**0.5").magnitude)
    own_lsb = float((fs / (2.0 * np.sqrt(2.0)) * _amp(-float(conv["snr_dbfs"]["value"])) / (fs / 2.0**bits)).to("").magnitude)
    floor = Q_(float(inputs["appendix"]["per_block_floor_nm"]), "nm")
    per_ps = float(jitter_displacement(Q_(1.0, "ps"), c).to("nm").magnitude)
    common, channel = float(clock["common_jitter_ps"]["value"]), float(clock["channel_jitter_ps"]["value"])
    dc_dt = Q_(float(temp["dc_dt_m_s_k"]["value"]), "m/s/K")
    return [
        "### Converter, clock and temperature", "",
        f"- converter ({bits} bits, {float(conv['snr_dbfs']['value']):g} dBFS at {rate.to('MHz').magnitude:g} MSPS, {fs.to('V').magnitude:g} Vpp assumed): "
        f"{real[hi]:.3f} nV/rtHz at the input at {hi:g} dB of gain and {real[lo]:.2f} nV/rtHz at {lo:g} dB, against the front end's "
        f"{front:.2f} nV/rtHz: +{_power_db(1.0 + (real[hi] / front) ** 2):.3f} dB and +{_power_db(1.0 + (real[lo] / front) ** 2):.1f} dB of noise; "
        f"an ideal {bits}-bit step alone would be {ideal:.3f} nV/rtHz at {hi:g} dB; the converter's own noise is {own_lsb:.2f} steps RMS",
        f"- the front end's noise at the converter in a 15 MHz band: {dither_lsb(Q_(front, 'nV/Hz**0.5'), hi, Q_(15.0, 'MHz'), fs, bits):.0f} steps at {hi:g} dB, "
        f"{dither_lsb(Q_(front, 'nV/Hz**0.5'), lo, Q_(15.0, 'MHz'), fs, bits):.2f} steps at {lo:g} dB (half a step is needed)",
        f"- timing: 1 ps is {per_ps:.2f} nm; {common:g} ps common to a frame is {common * per_ps:.2f} nm per frame; the {floor.to('nm').magnitude:g} nm "
        f"per-block floor is {floor.to('nm').magnitude / 2.0 / per_ps:.1f} ps per frame; {channel:g} ps independent per channel and firing is "
        f"{channel * per_ps * np.sqrt(2.0 / n):.3f} nm per frame after focusing over {n} x {n}",
        f"- temperature: 1 mK over the {z.to('mm').magnitude:g} mm path reads as {thermal_displacement(z, Q_(1.0, 'mK'), dc_dt, c).to('nm').magnitude:.0f} nm; "
        f"a drift of 1 mK/s is {thermal_displacement(z, Q_(1.0, 'mK') * block.to('s').magnitude, dc_dt, c).to('nm').magnitude:.2f} nm between frames "
        f"{block.to('ms').magnitude:g} ms apart; 10 mK locked to the stimulus over 1 mm reads as "
        f"{thermal_displacement(Q_(1.0, 'mm'), Q_(10.0, 'mK'), dc_dt, c).to('nm').magnitude:.1f} nm behind it",
        f"- one number per trace and gate: a displaced layer 2.5 mm deep in a 13 us gate {gate_dilution_db(Q_(2.5, 'mm'), Q_(13.0, 'us'), c):.1f} dB, "
        f"in a 40 us gate {gate_dilution_db(Q_(2.5, 'mm'), Q_(40.0, 'us'), c):.1f} dB",
    ]


if __name__ == "__main__":
    print(render())
