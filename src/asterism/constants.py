"""Physical constants and appendix design points.

Every number here has a source line in docs/ASTER_Appendix_C.pdf or in
data/derived/gamma_estimate.json. Nothing here is tunable; tunable things
live in configs/. If a number needs changing, the source needs citing.
"""

from .units import Q_

# --- Acoustics (C.1) -------------------------------------------------------
C_TISSUE = Q_(1540.0, "m/s")
SKULL_LOSS_EXPONENT = 1.1            # D.3: two-way loss scales as f**1.1
PARAXIAL_FWHM_FACTOR = 0.51          # w_2way ~ 0.51 lam / (2 NA): CROSS-CHECK ONLY

# --- Signal band and clutter (C.1, D.1) ------------------------------------
NEURAL_BAND = (Q_(0.7, "cycle_per_mm"), Q_(2.0, "cycle_per_mm"))
K_CLUTTER = Q_(0.18, "cycle_per_mm")  # clutter band limit k_c
CLUTTER_ABOVE_BAND_FLOOR_DB = -40.0  # invariant 7

# --- Source term (C.6, E.1; Lefebvre 2024, rat) ----------------------------
DISPLACEMENT_MEDIAN = Q_(12.0, "nm")  # median neural displacement, ~mm-scale voxel
CLUTTER_FLOOR = Q_(8.0, "nm")         # physiological clutter floor
BLOCK_DURATION = Q_(20.0, "ms")       # one acquisition block
SINGLE_BLOCK_SNR_DB = 3.5             # 20*log10(12/8)

# Single-neuron displacement per action potential: 0.2-0.4 nm, ~4 pm/mV
# (PMC6141446; cultured rat hippocampal / DRG neurons on glass, optical edge
# detection). In vivo whisker-evoked S1 median 6.7 nm (Sci Rep 2024,
# s41598-024-70876-8; DHI, ~30 um lateral, ~1 mm sensing depth).
SINGLE_NEURON_DISPLACEMENT = (Q_(0.2, "nm"), Q_(0.4, "nm"))
IN_VIVO_EVOKED_MEDIAN = Q_(6.7, "nm")
# The same paper's deposited table behind Fig. 5 gives 8.03 nm for the same 1638 whisker events
# (mean 9.10, quartiles 6.48-11.01); the 12 nm of DISPLACEMENT_MEDIAN is in neither. The three
# heights and the SNRs they imply are in data/derived/displacement_inputs.json.
IN_VIVO_EVOKED_MEDIAN_TABLE = Q_(8.03, "nm")

# Human cortical neuron density implied by the appendix statement that a
# 12 um cube contains 0.06 neurons: 0.06 / (12 um)**3 = 3.5e4 per mm**3.
NEURON_DENSITY = Q_(3.5e4, "1/mm**3")

# --- Biology (C.4, E.6) ----------------------------------------------------
L_INDEP = (Q_(450.0, "um"), Q_(1500.0, "um"))  # independently drivable cortical unit
CORRELATION_LENGTH = Q_(1.9, "mm")             # 95% CI 1.2-2.6 mm

# --- ARFI pilot design point (C.2) -----------------------------------------
ARFI_PUSH = Q_(10.0, "us")
ARFI_RATE = Q_(72.0, "1/s")
ARFI_DISPLACEMENT = Q_(330.0, "nm")
ARFI_RHO_PILOT_DB = 78.8
# The appendix invokes "the time-averaged intensity cap I_SPTA" without a
# number. 720 mW/cm**2 is the FDA diagnostic (track 3) limit; assumed until
# the appendix states a value.
ISPTA_CAP = Q_(720.0, "mW/cm**2")

# --- Recursion (C.3, spec 2.3, 5) ------------------------------------------
P_PRIMITIVE = 1
GAMMA_ASSUMED = 0.5             # appendix assumption; see data/derived/gamma_estimate.json
MIN_SEPARATION_FACTOR = 6       # scenes: >= 6 * w_measured (invariant 2)
CORRECT_PEEL_TOLERANCE = 0.1    # ell_realised: within w/10 of an unclaimed truth position
