# P11. A driven target in a tissue phantom

## In plain terms

The method depends on reading movements of about 10 nm (a hundred-thousandth of a millimetre)
from ultrasound echoes, and on that reading growing steadily more precise over ten minutes of
averaging. This protocol tests both on a bench where the true motion is known: a small region
inside a block of tissue-like material is moved back and forth by 100 nm, then by half as much
again and again down to about 1 nm, while a laser instrument measures how far it really moved.

It checks that the ultrasound reading matches the laser's, that its noise is no larger than a
paper estimate predicts, that averaging keeps improving it for the full ten minutes, and that
the analysis reports nothing when nothing moves. If the reading does not follow the true motion,
the method fails as an instrument at this bench and nothing downstream means anything. If
everything passes, the noise measured here decides whether the animal experiment (P12) is worth
doing.

A small inclusion inside a [speckle](../GLOSSARY.md#speckle) phantom is moved along the beam by a
piezo actuator, by 100 nm and then by half as much again and again down to about 1 nm, while a
laser vibrometer reads the true motion. Read [`README.md`](README.md) first for the terms
([matrix](../GLOSSARY.md#transmit-receive-matrix), [block](../GLOSSARY.md#frame-and-block),
[lock-in](../GLOSSARY.md#stimulus-blocks-on-and-off-and-the-lock-in),
[gate](../GLOSSARY.md#evidence-map-and-gate),
[validation tests](../GLOSSARY.md#validation-held-out-bootstrap-remount)) and for how
[pass marks](../GLOSSARY.md#gate-g1-g2-and-mark) are fixed. This is the only one of the three
protocols with a known truth, and it decides whether P12 is worth an animal.

---

## 1. The claim it can refute

1. *Nanometres can be read at all.* The method's whole budget (appendix, section E.1) is a
   [displacement](../GLOSSARY.md#displacement) of about 10 nm read against a
   [noise](../GLOSSARY.md#noise-per-block) of 8 nm per 20 ms block and averaged over 30,000
   blocks. In simulation a displaced [scatterer](../GLOSSARY.md#scatterer) changes the echo
   exactly as the [phase](../GLOSSARY.md#phase) says
   ([run](../GLOSSARY.md#run-configuration-and-hash) `bcb8581cb3a5`: 12 nm is read as 12.000 nm
   with the right template). Whether a scanner's echo does the same at 1 to 100 nm has not been
   tested here by anyone.

2. *The noise is thermal and as large as the budget says.* `docs/studies/noise_budget.md`
   predicts the displacement noise from the echo's
   [signal-to-noise ratio](../GLOSSARY.md#signal-to-noise-ratio-snr-and-aggregate-snr-ρ). If the
   measured noise is larger than $`\lambda/(4\pi\rho)`$, something other than thermal noise is in
   the measurement.

3. *Averaging gains the square root of the number of blocks for 600 s.* The appendix's 44.8 dB
   of its 48.3 dB come from this. An instrument that stops averaging at 20 s (as the document
   the appendix corrects had found) loses most of it.

4. *The estimator invents nothing.* In simulation no [feature](../GLOSSARY.md#feature-primitive)
   appears in 200 empty scenes at the 14 dB gate (run `fc8e156f1f58`) and no
   [false feature](../GLOSSARY.md#false-feature) survives the three validation tests (run
   `3abee1cd90ea`). Here the same must hold in recordings where nothing moves.

---

## 2. Apparatus and settings

| item | setting | reason |
| --- | --- | --- |
| Scanner, array, geometry, transmission, sampling | As in [P10](P10_skull_in_path.md), section 2: per-channel traces, 2 MHz, one element firing at a time, [numerical aperture](../GLOSSARY.md#numerical-aperture-na) 0.30 at the depth of the inclusion. | The same instrument, so that P10's findings apply. |
| Phantom | Tissue-mimicking block with diffuse scatterers, at least 60 × 60 × 40 mm, sound speed $`1{,}540 \pm 15`$ m/s, attenuation $`0.5 \pm 0.1`$ dB/cm/MHz. Its backscatter coefficient at 2 MHz measured in absolute units and recorded. | Speckle is what tissue returns; the estimator's behaviour on speckle is the point (on a uniform reflector it differs by 40 dB, run `bcb8581cb3a5`). The backscatter coefficient is what carries the bench's noise figure over to brain. |
| Inclusion | A region of the same scattering material, 1 to 2 mm wide along the array, at least 5 mm long across the scan plane and at least 2 mm deep, at the [focal depth](../GLOSSARY.md#focal-plane), free to move along the beam by $`\pm 1`$ µm, with the material around it moving by less than 5 % of it. | About one [resolution cell](../GLOSSARY.md#two-way-width-w-resolution-cell) wide (1.08 mm at the simulated point), longer than the beam is thick (2.3 mm), so that the cell is filled. A displacement that drags the surroundings is a smooth field, which the estimator is built to discard. |
| Actuator | Piezo stack with its own position sensor, linear within 1 %, settling within 2 ms, rigidly coupled to the inclusion by a link that can be disconnected. | The steps must be known without ultrasound, and each must be complete before the frame starts. The disconnection is a control. |
| Truth | Laser Doppler vibrometer on a reflective point of the moving link, as close to the inclusion as possible, sampled at 10 kHz or more with the block trigger. The ratio between the motion at that point and at the inclusion established without ultrasound (for example by a second vibrometer reading on the far end of the link) and within 2 % of one from 0 to 100 Hz. | The vibrometer, not the drive voltage, is the truth. If its reading were calibrated against ultrasound the test of linearity would be circular. |
| Blocks | 20 ms. The frame's 128 firings are spaced 125 µs apart and start 3 ms after the block begins: 16 ms of acquisition. | 20 ms is the appendix's block. The 3 ms let the actuator settle. 125 µs is longer than the 78 µs an echo needs to return from 60 mm. |
| Stimulus pattern | The inclusion sits at $`+u/2`$ in "on" blocks and $`-u/2`$ in "off" blocks. The sequence of on and off is a fixed pseudo-random binary sequence with equal counts, the same in every run, recorded. | Symmetric about rest: the term quadratic in the displacement cancels (`docs/ASSUMPTIONS.md`, answer 5). Not periodic: drift, mains pickup and anything else periodic do not line up with it. |
| Steps | $`u = 100`$, 50, 25, 12.5, 6.3, 3.1, 1.6 and 0.8 nm, in a random order, 30,000 blocks (600 s) each. | Factors of two from well above to just below the 12 nm of the appendix and the 6.7 to 8 nm of the paper it cites; 600 s is the appendix's integration. |
| Drive of the array | The setting intended for P12, with its exposure indices (mechanical index, $`I_{\mathrm{SPTA.3}}`$, thermal index) recorded. | The noise floor measured here is the go or no-go figure for P12 (mark P12-M10) only at the same setting. |
| Temperature | Phantom and coupling water logged to 0.01 °C every 10 s. | 1 mK along a 40 mm path reads as 45 nm (`docs/studies/noise_budget.md`, section 9). It is slow, and the pseudo-random pattern rejects it, but only if it is slow. |

---

## 3. Schedule

One day.

1. Warm up for an hour with the array transmitting at the intended drive. Start the logs.

2. **Mount 1.** Runs in this order: zero amplitude; the eight steps in random order; zero
   amplitude again; drive on with the link disconnected, at the voltage of the 100 nm step.
   Eleven runs of 600 s.

3. **Mounts 2, 3 and 4.** Lift the array off the phantom and put it back by hand, without
   trying to reproduce its position to better than 0.3 mm. In each mount record the steps 100,
   12.5 and 1.6 nm and zero amplitude.

4. **Optional, with the skull of P10 in the path:** repeat step 2. This gives the floor behind
   bone, which is the one P12 needs if it is to be done through bone.

---

## 4. Controls

| control | what it shows |
| --- | --- |
| Drive on, link disconnected (pickup) | Electrical and acoustic leakage of the drive into the receive channels. The actuator's voltage is the largest stimulus-locked signal in the room. Any feature here is not a displacement. |
| Zero amplitude, at the start and the end | The null: what the lock-in and the estimator return when nothing moves, and the averaging curve of mark P11-M4. Two runs, hours apart, also show whether the floor drifts. |
| A quadrature reference | Each run is analysed a second time against a label sequence orthogonal to the true one (for a periodic drive this would be the reference shifted by a quarter period; for the pseudo-random pattern it is the same sequence circularly shifted by half its length). Whatever appears is in the data but not locked to the drive: the run's own null at full signal. |
| Remount (mounts 2 to 4) | That a feature belongs to the phantom and not to the array's position: after registering the unknown shift between mounts, the inclusion must be found again at its place. In simulation the remount is the test that removes the estimator's ghosts. |
| Cells away from the inclusion | The displacement read at cells 5 and 10 mm to either side, in every run, must be within the noise of zero. It bounds how much of the "inclusion" signal is the whole phantom moving. |
| Vibrometer and temperature logs | The truth for every block, and the evidence that drifts were slow. |

---

## 5. What to record and in what format

Per run, as described in [`README.md`](README.md):

- **Matrices**: one `asterism-matrix-1` file of 30,000 blocks. `block_state` is the on/off
  sequence, `block_s` the block times, `gate_us` the gate used. Gate length: the inclusion's
  depth plus one pulse length; with a skull in the path, not shorter than P10 found necessary
  (mark P10-M12).

- **Sidecar** (`<run>.csv`), one row per block: block index, run label, mount number, nominal
  step in nm, drive voltage in V, vibrometer position in nm averaged over the frame's 16 ms,
  link connected (0 or 1), phantom temperature in °C, time in s.

- **Channel data** for the first and last 10 s of every run, and the vibrometer's raw trace.

- **Sheet**: the phantom's measured sound speed, attenuation and backscatter coefficient; the
  inclusion's dimensions; the measured ratio between vibrometer point and inclusion; the
  scanner's exposure indices at the drive used; the noise-equivalent pressure of a receive
  channel if it was measured (`docs/studies/noise_budget.md`, section 10).

---

## 6. The analysis that will be run

Frozen before the recording exists, at the commit written on the printout of the pass marks.
The analyst receives the matrices and the on/off sequence, but not the sidecar's step sizes,
until the estimates are fixed.

1. *Lock-in.* Mean matrix of the on blocks minus mean of the off blocks, per run; the noise per
   entry from the scatter of the blocks about those means.

2. *Direct reading.* Focus the resting matrix and the difference on each cell of the focal
   line. The displacement of a cell is $`(\lambda/4\pi)`$ times the part of the focused
   difference that is in quadrature with the focused resting echo, over that echo's amplitude.
   This uses no estimator and no [null](../GLOSSARY.md#clutter-null).

3. *Linearity.* The direct reading at the inclusion against the vibrometer's step, for the
   eight steps: slope of a weighted straight line through the origin (mark P11-M1), and the
   intercept of a free line, which must be within its own error of zero.

4. *Noise.* The standard deviation over blocks of the per-block reading at the inclusion and at
   the cells 5 and 10 mm away, in the zero-amplitude runs. Compared with
   $`\lambda/(4\pi\rho)`$, $`\rho`$ being the focused resting echo over the focused noise
   (P11-M2), and with `asterism.metrics.budget` evaluated with the bench's measured inputs
   (P11-M3).

5. *Averaging.* The standard error of the lock-in over $`N`$ blocks, for $`N`$ from 100 to
   30,000 in factors of about three, from the zero-amplitude runs; its ratio to the value at
   $`N = 100`$ scaled by $`\sqrt{N}`$, in dB, at 30,000 blocks (P11-M4).

6. *The estimator.* The [peel](../GLOSSARY.md#peel-greedy-peel) (`asterism.estimator.peel`) with
   the displacement template and a 14 dB gate on every run, with a null learned from the off
   blocks and without one. For each run: the features found, their positions, and the three
   validation tests (`asterism.validate.heldout`, `.bootstrap`, `.remount`). The inclusion's
   position error is taken against its position at 100 nm; its
   [Cramér-Rao bound](../GLOSSARY.md#cramér-rao-bound-crb) is computed from the measured noise
   (P11-M9).

7. *The smallest step found*, against the smallest the measured noise allows, which is five
   times the per-block floor over $`\sqrt{30{,}000}`$ (P11-M10 when its run exists).

---

## 7. Pass marks

Printed by `python -m asterism.report.protocols`; present values for orientation only.

| mark | measured quantity | rule | present value |
| --- | --- | --- | --- |
| P11-M1 | Slope of the direct reading against the vibrometer over the eight steps | 0.9 to 1.1 | simulated 1.000 |
| P11-M2 | Displacement noise per frame over $`\lambda/(4\pi\rho)`$ | at most 1.5 | fixed by rule |
| P11-M3 | Focused echo SNR per frame against the budget recomputed with the bench's inputs | within 6 dB | fixed by rule |
| P11-M4 | Deviation from $`\sqrt{N}`$ at 600 s, zero-amplitude runs | within 1 dB of the simulated value | −0.04 dB |
| P11-M5 | Features per control run at the 14 dB gate (pickup, zero amplitude, quadrature reference) | at most the simulated upper bound: in practice none | 0.018 per run |
| P11-M6 | Share of runs at or above the smallest step found in which the inclusion passes the held-out test | at least 0.9 | simulated 0.975 |
| P11-M7 | Share of remounts in which the inclusion is found again | at least 0.9 | simulated 0.983 |
| P11-M8 | Features away from the inclusion that survive all three tests, per run | none | simulated 0 |
| P11-M9 | RMS position error of the inclusion over its Cramér-Rao bound | at most 1.5 times the simulated worst case | simulated 1.23 |
| P11-M10 | Smallest step found against the tissue-ladder simulation | within a factor of two | pending |
| P11-M11, P11-M12 | Templates for a displaced patch of speckle; hardware tolerances | reported | pending: runs in progress |

---

## 8. Stop and fallback rules

- **Stop before averaging** if the 100 nm step is read outside 90 to 110 nm in the first minute.
  At 100 nm the reading needs seconds, not minutes. Check the vibrometer ratio, the geometry
  and the gate; a long series on a miscalibrated bench is wasted.

- **Stop** if the pickup control shows a feature. Shield or re-route the drive until it does
  not; no step may be interpreted before that.

- **Stop the 600 s series** if in the first zero-amplitude run the averaging curve is more than
  1 dB off $`\sqrt{N}`$ at 60 s. Find what does not average (a coherent source: cross-talk, a
  clock, a temperature cycle of the room, the actuator's own noise) before spending the day.

- **If P11-M2 fails** (noise above 1.5 times the thermal figure), report the excess as a
  function of frequency and of block; it is the floor that matters, and it is not in the
  budget.

- **If the smallest steps are below the measured floor**, do not lengthen the runs beyond
  600 s; report the smallest step found and the floor. The claim concerns 600 s.

- **Fallback if the inclusion cannot be made to move without its surroundings**: drive a thin
  plate or the whole phantom, and report linearity and noise only (marks P11-M1 to P11-M4).
  The estimator marks then cannot be tested, and the report must say so.

---

## 9. What a pass and a fail would mean

- **All marks passed down to a step of a few nanometres.** The instrument reads nanometres in
  speckle, its noise is what the budget's arithmetic says once the bench's inputs are put in,
  and it averages for ten minutes. The measured per-block floor then replaces the budget's
  estimate, and P12-M10 says whether an in vivo recording can see the appendix's displacement.

- **Linearity fails (P11-M1).** The reading is not the displacement. Nothing downstream means
  anything; the method as an instrument is refuted at this bench.

- **Noise above thermal (P11-M2) or averaging fails (P11-M4).** The appendix's central
  arithmetic, 3.5 dB per block plus 44.8 dB of averaging, does not hold for this instrument.
  The aggregate signal-to-noise ratio must then be read off the measured averaging curve, and
  every simulated result be re-read at that ratio.

- **Features in controls (P11-M5, P11-M8).** The estimator's gate and validation do not protect
  against this bench's artefacts, though they did against simulated noise. P12 must not be run
  until they do.

- **The budget is off by more than 6 dB with measured inputs (P11-M3).** A factor is missing
  from, or wrong in, `docs/studies/noise_budget.md`. That document says which inputs are guesses.

- **A floor too high to reach the small steps, with all else passing**, is a statement about
  this scanner and probe, not about the method; report the floor.
