# P10. A skull in the path

## In plain terms

A skull does not let ultrasound through unchanged: it delays and weakens the signal of each
element of the array by its own amount. The method assumes that one fixed correction per element,
measured once, holds for every point in a region about 2 mm across. This protocol tests that on a
bench, without an animal: a thin wire is moved in steps of 0.1 mm behind a piece of skull (or a
plate built to match the simulated skull), and its echoes are recorded at every step, with and
without the bone.

It measures how far the wire can move before one correction no longer describes the bone well
enough, how much of the signal the bone lets through, and how long a time window on each echo
has to be. A simulation in this repository predicts that one correction holds over only about a
third of the smallest spot the ultrasound can resolve. If the bench agrees, the appendix's
calibration scheme does not work as written, and what is needed instead is a correction that
varies continuously across the field.

A wire target is stepped 0.1 mm at a time over $`\pm 5`$ mm behind an ex vivo skull, or behind a
skull phantom, and the full [transmit-receive matrix](../GLOSSARY.md#transmit-receive-matrix) is
recorded at every step. Read [`README.md`](README.md) first for the terms (matrix, rank one,
[screen](../GLOSSARY.md#skull-screen-per-element-gain), [range gate](../GLOSSARY.md#range-gate))
and for how [pass marks](../GLOSSARY.md#gate-g1-g2-and-mark) are fixed. Nothing here needs an
animal, and one specimen takes half a day.

---

## 1. The claim it can refute

The method treats the skull as a **screen**: one fixed complex gain per
[array element](../GLOSSARY.md#ultrasound-array), the same for every target inside a region
called an isoplanatic patch. Three statements of the appendix (`docs/ASTER_Appendix_C.pdf`) rest
on that.

1. *One [calibration](../GLOSSARY.md#calibration-pilots-and-the-calibration-error) serves a
   patch.* The appendix calibrates about 100 patches (its section C.2), which over its 20 × 20 mm
   field is one screen per 2 mm, and asks that the calibrated model be wrong by no more than
   $`1.9\times10^{-3}`$ of the signal (C.3.3). A wave simulation in this repository
   ([run](../GLOSSARY.md#run-configuration-and-hash) `7e980b49c0fd`; two-dimensional, fluid, with
   a synthetic rough skull) predicts that the error of one screen instead **grows by 0.07 to 0.12
   per millimetre** of patch, that it passes the $`2\times10^{-2}`$ a calibration delivers at 0.2
   to 0.3 mm, and that it is above $`1.9\times10^{-3}`$ at the smallest patch computed.

   This protocol measures that growth. The simulated skull's roughness and thickness variation
   are assumptions, so the measurement can contradict the simulation in either direction.

2. *A point target is rank one through a skull* (E.7). True at a single frequency. Inside a
   range gate shorter than the skull's reverberation it is not: a
   [development probe](../GLOSSARY.md#development-run) (`docs/design/fullwave_design.md`,
   section 7.5) found the second singular value above $`1.9\times10^{-3}`$ of the first for every
   gate shorter than about 13 µs. This protocol measures the second singular value against gate
   length.

3. *The skull's [loss](../GLOSSARY.md#aberration-and-insertion-loss).* The appendix takes 24 dB
   two-way through 2.5 mm at 2 MHz. Published measurements I could open span 9.8 to 18.4 dB one
   way at that thickness (`docs/studies/noise_budget.md`, section 6), and the loss is the largest
   uncertainty of the noise budget. This protocol measures it per element.

---

## 2. Apparatus and settings

| item | setting | reason |
| --- | --- | --- |
| Scanner | Research scanner that stores the sampled trace of every receive channel for every firing. | The matrix is built from single firings; a beamformed image is not enough. |
| Array | One-dimensional array, centre frequency 2 MHz (1.5 to 2.5 MHz acceptable), at least 64 elements (128 preferred), pitch at most 0.4 mm. Record the position of every element. | 2 MHz is the appendix's [operating point](../GLOSSARY.md#operating-point). A pitch near half a [wavelength](../GLOSSARY.md#frequency-and-wavelength) ($`\lambda = 0.74`$ mm in water at 2 MHz) keeps grating lobes out. |
| Geometry | Wire at depth $`z`$ such that the active aperture $`D`$ subtends a [numerical aperture](../GLOSSARY.md#numerical-aperture-na) of 0.30: $`z = D/0.63`$ (40 mm for a 25 mm aperture). | The simulations are at NA 0.30. The expected [two-way width](../GLOSSARY.md#two-way-width-w-resolution-cell) is $`0.886\,\lambda z/D`$ (1.08 mm at the simulated point); marks that are lengths scale with $`\lambda z/D`$. |
| Target | Wire of diameter 50 µm or less (tungsten or nylon), perpendicular to the scan plane, in degassed water. | Much thinner than the wavelength: a point target in the scan plane. |
| Stage | Three-axis motorised stage carrying the wire, repeatability 2 µm or better, always approaching a position from the same side. | Steps are 100 µm and the fitted quantities change over tens of micrometres; backlash would look like aberration. |
| Skull | Ex vivo human calvarium, three specimens or three regions whose thickness under the beam is $`2.5 \pm 0.5`$, $`4 \pm 0.5`$ and $`6.5 \pm 1`$ mm (calliper or CT map, recorded). Degassed in water under vacuum for at least 8 hours. Outer surface 5 mm from the array face, inner surface towards the wire, held in a mount that can be removed and re-seated. | The three thicknesses are the appendix's temporal window, squamous temporal and parietal bone. 5 mm is the standoff of the simulation. Trapped gas is the usual cause of spuriously high loss: of the two studies behind the budget's range, one degassed for 8 hours and one for 40 minutes on dried skulls and found two of five windows poor. |
| or a phantom | A plate of known sound speed, density and attenuation with a machined roughness of 50 µm RMS (correlation width 1 mm) on each face and a thickness variation of 5 % RMS over 3 mm. | These are the simulation's assumptions. A phantom built to them tests the simulation; a real skull tests the assumptions. State which was used. |
| Water | Degassed, 20 to 22 °C, temperature logged to 0.01 °C beside the beam. Stable within $`\pm 0.05`$ °C over a session. | Sound in water speeds up by about 3 m/s per °C at 21 °C. 0.05 °C between the reference scan and a skull scan changes the [phase](../GLOSSARY.md#phase) across the aperture by $`3\times10^{-3}`$ rad, comparable to the smallest error the protocol resolves. |
| Transmission | One element fires at a time, every element in turn (full-matrix capture). Two-cycle pulse at the centre frequency. Drive low enough that the mechanical index in water is below 0.3. | The estimator's matrix is in element coordinates. A low drive keeps propagation linear, so that the skull's effect is the only one measured. |
| Sampling | At least 10 million samples per second, the sampled traces themselves (not demodulated), from the firing until 90 µs after it. | The record must hold the skull's own echo (near 7 µs), the wire's echo (near 54 µs in water at 40 mm) and 30 µs of reverberation after it. |
| [Frames](../GLOSSARY.md#frame-and-block) per position | 16, more if needed for the next row. | Averaging, and the frame-to-frame difference gives the noise. |
| Echo SNR per matrix entry | At least 60 dB after averaging, for the wire's echo in a 24 µs gate. If 16 frames do not give it, average more, or fire all elements together with $`\pm 1`$ (Hadamard) codes and decode, which gains $`10\log_{10} M`$ dB. | The relative error of a fitted model has a noise floor of $`1/\mathrm{SNR}`$: $`10^{-3}`$ at 60 dB, half the $`1.9\times10^{-3}`$ bar. The floor of the second-to-first singular value ratio is $`(\sqrt{M} + \sqrt{Q})/\sqrt{MQ}/\mathrm{SNR}`$: $`1.8\times10^{-4}`$ at 60 dB with 128 elements. Both floors are measured from the frame-to-frame differences and reported. |

---

## 3. Schedule

One session per specimen, about four hours.

1. Warm up the scanner and let the water settle for 30 minutes. Start the temperature log.

2. **Scan A, no skull.** Place the wire on the array's axis at depth $`z`$. Step it laterally
   (parallel to the array) from −5 mm to +5 mm in steps of 0.1 mm: 101 positions. Record 16
   frames at each. After every tenth position return to 0 mm and record 16 frames there (11
   returns). Then remove the wire and record 16 frames of the empty tank.

3. **Scan B1, skull in.** Mount the skull. Repeat step 2, including the frames with the wire
   removed (now the skull's own echo and reverberation).

4. **Scans B2 and B3.** Take the skull out of its mount, put it back, repeat step 3. Twice.

5. **Scan A′, no skull.** Remove the skull and repeat step 2.

A scan is 112 positions × 16 frames; at 128 firings per frame and a firing every 150 µs it is
about a minute of acquisition plus the stage's moves.

---

## 4. Controls

| control | what it shows |
| --- | --- |
| No skull, before and after (scans A and A′) | That the bench itself (stage, element positions, sound speed) meets the bar without a skull: width (P10-M1), rank (P10-M2, P10-M3) and gain error at 1 mm under the bar (P10-M3). Without this no number behind the skull means anything. The pair also gives the drift of the whole bench over the session. |
| Skull re-seated (B1, B2, B3) | Whether the screen belongs to the bone: the element gains of two seatings should agree after the specimen's registered shift, and the three error curves should agree within their scatter. The scatter between seatings is the uncertainty quoted for every skull result. |
| Returns to 0 mm | Drift within a scan. The matrices at the 11 returns must agree to the noise floor; if they do not, the scan is discarded. |
| Wire removed | The static echo of tank and skull inside the wire's gate. It is subtracted from every frame of the same scan before any analysis. |
| Temperature | Logged every 10 s. A scan during which it moved by more than 0.05 °C is discarded. |

---

## 5. What to record and in what format

Per scan, as described in [`README.md`](README.md):

- **Matrices**: one `asterism-matrix-1` file, blocks = positions × frames in acquisition order
  (1,792 blocks plus the 16 without wire), made with a 24 µs gate centred on the wire's echo at
  0 mm (`gate_us`), taper 0.25, `f0_mhz` the transmit centre frequency, `c_m_s` the sound speed
  from the temperature log, `block_state` all zero.

- **Sidecar** (`<scan>.csv`), one row per block: block index, scan label (A, B1, B2, B3, A′),
  wire $`x`$, $`y`$, $`z`$ in µm as read back from the stage, frame number at that position, wire
  present (0 or 1), water temperature in °C, time in s, drive voltage in V.

- **Channel data**: the average of the 16 frames at every position, and every single frame at
  0 mm, with sampling rate, time of the first sample after each firing, and the element behind
  each channel.

- **Specimen sheet**: origin, storage (fresh-frozen, fixed, dried), degassing time, thickness
  map under the beam, which face was towards the array; for a phantom its measured properties.

---

## 6. The analysis that will be run

Frozen before the recording exists: the code is this repository at the commit written on the
printout of the pass marks ([`README.md`](README.md)). In order:

1. *Front end.* Subtract the wire-removed average from every frame. Average the frames of each
   position. Estimate the noise per entry from the frame-to-frame differences.

2. *Transfer vectors.* At each wire position $`x`$, take the best rank-one approximation of the
   (symmetrised) matrix, $`Y(x) \approx t(x)\,t(x)^{\mathsf{T}}`$. The vector $`t(x)`$ is each
   element's one-way response to the target. Its overall sign is fixed by continuity along $`x`$.

3. *Width* (scan A): the two-way response of the array focused at 0 mm as the wire moves,
   full width at half maximum.

4. *Gain error* (the quantity of marks P10-M3 to P10-M9). With the skull's vectors as "true"
   and the no-skull vectors of scan A at the same positions as "reference", call
   `asterism.fullwave.screen.fit_screen`, the function the simulation used: for a patch of
   size $`L`$ centred on the axis it fits one complex gain per element by least squares over the
   positions in the patch, and returns for each position the relative two-way error
   $`\lVert t\,t^{\mathsf{T}} - b\,b^{\mathsf{T}} \rVert / \lVert t\,t^{\mathsf{T}} \rVert`$ of
   the reference times that gain, $`b`$, against the truth, $`t`$.

   The **gain error of a patch** is the mean of that over the patch's positions (the
   simulation's `eps_centred`), for $`L = 0.2`$, 0.3, 0.5, 1, 1.5, 2, 3, 4, 5, 7.5 and 10 mm.
   The noise floor of step 1 is subtracted in quadrature and reported. The function also
   returns the error with a free amplitude and with a free position per point; both are
   reported, since a position fit absorbs part of the error as [bias](../GLOSSARY.md#bias).

5. *Rank against gate length.* From the channel data at 0 mm, form the matrix inside a Tukey
   gate (taper 0.25) centred on the wire's echo, of length 2, 3, 4, 6, 8, 12, 16, 20 and 24 µs,
   once with every trace aligned on the no-skull arrival and once with each trace aligned on
   its own arrival, and take the ratio of the second to the first singular value
   (`asterism.fullwave.broadband.singular_ratio`).

6. *Loss and delay per element.* The loss of element $`m`$ is $`20\log_{10}`$ of
   $`\lvert t_m \rvert`$ without the skull over $`\lvert t_m \rvert`$ with it, at 0 mm. Its
   arrival-time error is the phase of the ratio, unwrapped across the array, less its mean and
   its linear trend, divided by $`2\pi f`$.

7. *Seatings.* Steps 4 to 6 for B1, B2 and B3 separately; the mean and the spread over the
   three are what is compared with the marks.

---

## 7. Pass marks

The numbers are printed by `python -m asterism.report.protocols`; the present values are quoted
here only for orientation and the printout governs.

| mark | measured quantity | rule | present simulated value |
| --- | --- | --- | --- |
| P10-M1 | No skull: two-way width at 0 mm | within 5 % of the simulated width scaled by $`\lambda z/D`$ | 1,084 µm at 2 MHz, 40 mm, 25.2 mm |
| P10-M2 | No skull: second over first singular value, 24 µs gate | reported beside the simulation's value; the bench's floor is its noise | $`2\times10^{-16}`$ (round-off) |
| P10-M3 | No skull: second over first singular value at every gate length, and gain error of a 1 mm patch | at most the bar | $`1.9\times10^{-3}`$ |
| P10-M4, P10-M5, P10-M6 | Gain error of a 1 mm patch behind 2.5, 4 and 6.5 mm | within a factor of two of the simulated value | 0.070, 0.082, 0.119 |
| P10-M7 | Patch size at which the gain error reaches $`2\times10^{-2}`$, 2.5 mm | reported beside the simulated value | 0.31 mm |
| P10-M8 | The same patch size | at least one resolution cell: this is what the claim needs | 1.08 mm, scaled by $`\lambda z/D`$ |
| P10-M9 | Gain error of the 0.2 mm patch, 2.5 mm | reported; compare with the bar of P10-M3 | 0.014 |
| P10-M10 | One-way loss per element, mean over elements, 2.5 mm | reported; the budget carries 9.8 to 18.4 dB | 11.6 dB |
| P10-M11 | Arrival-time error per element, RMS, 2.5 mm | within a factor of two of the simulated value | 29 ns |
| P10-M12 | Second over first singular value against gate length behind the skull | within a factor of two of the simulated curve | pending: so far a development probe, 0.0095 to 0.023 at 2 µs falling to 0.0013 to 0.0015 at 16 µs |
| P10-M13, P10-M14 | Order of calibration model the measured skull needs; [depth](../GLOSSARY.md#ladder-level-and-depth) the estimator reaches through it | reported | pending: the runs are another track's |

P10-M1 to P10-M3 are conditions on the bench. P10-M4 to P10-M6 and P10-M11 test the
simulation. P10-M8 tests the claim. They can come apart, and section 9 says what each
combination means.

---

## 8. Stop and fallback rules

- **Stop** if scan A fails P10-M1 or P10-M3. The bench does not reach the bar without a skull.
  Check element positions, the sound speed used, the stage, and the wire's straightness; do not
  mount the skull until scan A passes.

- **Stop** if scans A and A′ differ by more than twice the noise floor in any marked quantity:
  the bench drifted during the session.

- **Discard and repeat** a scan whose returns to 0 mm disagree beyond the noise floor or whose
  temperature moved by more than 0.05 °C.

- **If the SNR behind the skull is below 60 dB** with 256 frames: use coded transmission. If it
  is still below 60 dB behind the 6.5 mm specimen, report 2.5 and 4 mm only, report the SNR
  reached, and say so. Do not report an error that is within twice its noise floor as a
  measurement.

- **If the three seatings disagree** by more than a factor of 1.5 in the gain error at 1 mm: the
  mount is not reproducible, or gas is leaving the bone. Degas again and repeat; report the
  seatings separately if it persists.

- **Fallback when no ex vivo skull is available**: the phantom of section 2. Its result can
  confirm or contradict the simulation's arithmetic but says nothing about real bone; the
  report must carry that sentence.

---

## 9. What a pass and a fail would mean

- **Bench conditions met, simulation confirmed (P10-M4 to P10-M6 within a factor of two), claim
  mark P10-M8 failed.** This is what the simulation predicts. One screen serves about a third
  of a resolution cell; a calibration that assigns one screen per 2 mm patch leaves an error
  tens of times the $`1.9\times10^{-3}`$ the appendix requires. The appendix's calibration
  scheme does not work as written. What is needed instead is a calibration that varies
  continuously across the field, and the order of model it needs is what P10-M13 will say.

- **Gain error well below the simulation (below half of it) and P10-M8 passed.** The simulated
  skull was too rough. The calibration requirement relaxes and the simulation's roughness
  assumption has to be replaced by the measured one.

- **Gain error well above the simulation.** Real bone is worse than the synthetic one (the
  simulation has no shear waves and no trabecular microstructure). The calibration problem is
  harder than any result of this repository assumes.

- **P10-M12**: if the second singular value stays above the bar for gates shorter than about
  13 µs, a short range gate cannot be used with a rank-one model, and a displaced layer thinner
  than the gate is diluted (6 dB for 2.5 mm in 13 µs; `docs/studies/noise_budget.md`, section 8). If it
  is under the bar for short gates, that cost disappears.

- **P10-M10**: the measured loss replaces the widest input of the noise budget. Above 18 dB one
  way at 2.5 mm, the budget's central estimate of the noise is too low; below 10 dB it is too
  high.

- **Not interpretable**: any skull result from a session whose no-skull scans failed.
