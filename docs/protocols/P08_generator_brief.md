# P08 generator brief: the physics of a rehearsal recording

For the author of the generator. You write `src/asterism/rehearsal/` from this brief alone. You
must not read the estimator or the simulators that feed it: nothing under `src/asterism/forward`,
`estimator`, `tissue`, `calibration`, `validate`, `synth`, `fullwave`, `metrics`, nor any
`experiments/` module except none. You may use numpy, scipy, `asterism.units`,
`asterism.geometry.array.Aperture` and `asterism.io.recording` (the output format).

## The instrument

- A linear array of M = 64 elements on the line z = 0, y = 0, facing +z. Nominal x positions:
  64 points drawn uniformly over an aperture of 2 z_f tan(asin 0.30) with z_f = 40 mm, sorted.
  These go into the recording's header. The TRUE positions differ by a hidden jitter.
- Centre frequency f0 = 2 MHz. Nominal sound speed 1540 m/s (header). The true speed differs by
  a hidden relative offset.
- Full-matrix acquisition: every element transmits, every element receives. One BLOCK is one
  such matrix, 20 ms apart. Each entry is the single-frequency response at f0.

## What a block's matrix is

The medium is a set of point scatterers at positions r_s with complex reflectivities chi_s
(single scattering). With d_m = |r_s - x_m|, cos(theta_m) = (z_s - 0) / d_m (zero if negative)
and k = 2 pi f0 / c_true,

    a_m(r) = cos(theta_m) / d_m * exp(-i k d_m)
    Y[m, q] = g_tx[m] g_rx[q] * sum_s chi_s a_m(r_s) a_q(r_s)   + noise[m, q]

with lengths in micrometres. g_tx, g_rx are the skull: one complex gain per element on transmit
and one on receive, independent, log-normal in amplitude (sigma 0.3) and uniform in phase,
fixed for a mount. Noise is white complex Gaussian, independent per entry and block.

In block b every scatterer sits at r_s + [U_b + u_b(x_s)] z: displaced along z only.

- **U_b, the whole medium** (heartbeat and breathing): A_c c(t) + A_r r(t), c and r of unit rms.
  c is periodic near 1.1 Hz with overtones and a rate that wanders by a few percent; r near
  0.25 Hz. A_c in 2-10 um, A_r in 5-20 um. Compute the matrix at the displaced positions
  exactly; do not linearise in U.
- **u_b(x), small fields** (nanometres; linearising in them is acceptable, exact is better):
  - clutter: a smooth random field with no spatial frequency above 0.18 cycles/mm over the
    medium's 60 mm, 8 nm rms, redrawn every hold time (0.2-2 s);
  - patches: each a bump of height h (nm) and full width at half maximum L centred at x_p,
    multiplied by the response course below. Profiles may be Gaussian or flat-topped;
  - optionally one small region (about 200 um) that pulses with c(t) by up to 1 um.

## The stimulus

Commanded in epochs: 0.5 s on, then 0.5 s plus a uniform 0-0.5 s off. `block_state` in the
header is 1 for blocks inside an on-epoch. The tissue's response is the command delayed by a
latency (0-40 ms) and passed through a first-order lag (30-80 ms); patches follow the response.

## A scenario

- Scatterers: about 4 per 50 um of x over [-30, 30] mm, reflectivity complex Gaussian of equal
  variance, at depth 40 mm. In a quarter of the scenarios (hidden which) add an out-of-brief
  surprise of your choice that a real medium could have, and record it in the truth.
- Patches: none (empty), or 1-4 at least 6.5 mm apart with |x_p| <= 24 mm, L in {1084, 542, 271,
  136} um and h = 12 nm * 0.5**level * (0.7 to 1.4), level 0 for 1084 um.
- Artefact scenario: no patch; instead something locked to the stimulus that is not a
  displacement of a patch (for example a receive channel whose gain changes by 1e-4 in on
  blocks, or the whole medium following the response by 20 nm).
- Noise: such that a 12 nm patch one width across would have an aggregate SNR between 45 and
  60 dB after a balanced on/off average of the mapping mount (define it as that patch's matrix
  norm in the ensemble over reflectivity, over the noise of the on-minus-off matrix).
- Hardware: element jitter up to 20 um rms in x and 100 um in z; sound-speed offset within
  +-3e-3; up to two dead receive elements (listed in the header as `dead_rx`).
- Mounts: mount 0 has 6,000 blocks; mounts 1-3 have 1,500 each: the same scatterers and patches
  shifted together along x by a hidden pose in +-300 um, a new screen, new motion, clutter and
  noise.
- Calibration file per mount: g_tx and g_rx multiplied by (1 + eps e), e unit complex Gaussian
  per element, eps hidden in 2e-3 to 2e-2.

## Files

`<out>/<scenario>/mount{0..3}.npz` (`MatrixRecording.save`, complex64, `source` and `unit`
free of hints), `<out>/<scenario>/calibration_mount{0..3}.json` ({"gain_tx": [[re, im], ...],
"gain_rx": [...]}), and ONE truth file for the whole set, written to a path given separately,
holding everything hidden. Scenario names are opaque (s00, s01, ...) in a shuffled order.

The truth file is JSON:

    {"set": "sealed", "seed_hex": "...", "scenarios": {"s00": {
        "kind": "patches" | "empty" | "artefact",
        "patches": [{"x_um": ..., "extent_um": ..., "height_nm": ..., "profile": "...", "level": ...,
                     "snr_db": ...}],        # snr_db: this patch's own on-minus-off matrix norm in mount 0,
                                             # noise-free and at rest, over the noise per entry of that
                                             # difference times sqrt(M * M)
        "noise_sigma_block": ...,            # per entry and block, mount 0
        "pose_um": [0.0, p1, p2, p3],        # each mount's lateral shift of the medium
        "calibration_eps": ..., "sound_speed_m_s": ..., "element_jitter_um": [rms x, rms z],
        "response": {"latency_s": ..., "lag_s": ...}, "bulk_um": [A_c, A_r], "clutter_hold_s": ...,
        "surprise": null | "what was added", "artefact": null | "what it is"}, ...}}

A command line: `python -m asterism.rehearsal.generate --seed-hex <64 hex> --out <dir> --truth
<file> --set sealed|open` (open: 6 scenarios, 3 with patches, 2 empty, 1 artefact). Same seed,
same bytes. Print the SHA-256 of every file written.
