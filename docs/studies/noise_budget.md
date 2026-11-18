# A paper noise budget: what displacement noise a real array delivers through a skull

Written for an experimentalist with a research ultrasound scanner who has not read this
repository, and for the owner of the appendix (`docs/ASTER_Appendix_C.pdf`). Nothing in this
document is a measurement. It is arithmetic on published numbers and on stated guesses, and
every number in it is labelled as one or the other. The arithmetic is
`src/asterism/metrics/budget.py`, the inputs with their sources are
`data/derived/budget_inputs.yaml`, and `python -m asterism.metrics.budget` prints every table
below. "Verified" in this document means only that a test holds the arithmetic
(`tests/test_budget.py`); it never means that an instrument was seen to do it.

## 1. The question

The method under test reads a displacement of the brain's tissue, about 10 nm high and locked to
a stimulus, from the change it makes in the ultrasound echo. Every simulation in this repository
takes the signal-to-noise ratio of that reading as an input. The appendix supplies it: it takes
the measurement to be limited by an 8 nm "physiological clutter floor" per 20 ms block, puts
the electronic (thermal) noise 6 to 30 dB below that floor, and averages 30,000 blocks (600 s)
to reach an aggregate ratio of 48.3 dB. Nothing in the repository says whether a real array
behind a real skull delivers an electronic noise that low. This document estimates it, for the
operating point the simulations use: 128 elements, 2 MHz, numerical aperture 0.30 (a 25.2 mm
aperture), a target 40 mm deep, behind a skull 2.5, 4 or 6.5 mm thick (the appendix's temporal
window, squamous temporal bone and parietal bone).

## 2. The answer

Per 20 ms block and resolution cell, in the sense the appendix uses a per-block floor (section
3), at the central estimate of every input, with the range that the uncertain inputs give when
combined as a root sum of squares:

| skull | plain full-matrix capture, each element fired alone with its face at the mechanical-index limit | the most any transmit coding can deliver inside the exposure limits |
| --- | --- | --- |
| 2.5 mm | 1.05 µm (0.19 to 5.8 µm) | 62 nm (12 to 330 nm) |
| 4 mm | 5.3 µm (0.64 to 43 µm) | 310 nm (39 nm to 2.5 µm) |
| 6.5 mm | 78 µm (4.2 µm to 1.5 mm) | 4.6 µm (0.25 to 86 µm) |
| the appendix assumes | 8 nm of clutter, and electronics 6 to 30 dB under it (0.25 to 4 nm) | the same |

- **At the central estimate the electronic noise is above the 8 nm the appendix assumes, not
  below it**: by 18 dB behind the thinnest skull with the best transmit coding the exposure
  limits allow, by 42 dB with plain single-element firing, and by 32 to 80 dB behind the thicker
  skulls. 8 nm per block is reached at 2.5 mm only if every uncertain input sits at its
  favourable end at once (6 nm); it is not reached at 4 or 6.5 mm at any end of any range.
- **The aggregate ratio that follows** for a 12 nm displacement after 600 s, from electronics
  alone, is 30.5 dB at 2.5 mm with the best coding (range 16 to 45 dB), where the appendix has
  48.3 dB; with plain single-element firing it is 5.9 dB (−9 to 21). For the 8.03 nm of the
  paper the appendix cites, subtract 3.5 dB.
- **The range is wide: ±15 dB at 2.5 mm, ±18 dB at 4 mm, ±25 dB at 6.5 mm.** Three inputs carry
  nearly all of it: the skull's insertion loss (17 dB of span at 2.5 mm, 45 dB at 6.5 mm), the
  receive efficiency of the transducer (17 dB, unsourced) and the backscatter of brain tissue
  (16 dB). The skull dominates at every thickness; of the tissue's own properties the
  backscatter is the least known. A bench measurement removes the first two in an afternoon
  (section 10); the third needs living tissue.
- **What the simulations should take from this.** The electronic noise per block is not a
  small correction to an 8 nm clutter floor. Runs that sweep it should cover 10 to 300 nm per
  block at 2.5 mm and should treat 4 mm and thicker bone at 2 MHz as outside what the exposure
  limits can pay for.

These figures leave out several things, nearly all of which make the real number worse (section
8): chiefly the thermal limit on the skull, a displaced layer thinner than the range gate, the
cost of the clutter null, and the cells whose own echo happens to be weak.

## 3. Terms and conventions

**Full-matrix capture.** One element of the array fires a short pulse and every element records
the echo; this is repeated for each element in turn. With M transmitting and Q receiving
elements the result is an M × Q matrix of echo traces. One such matrix is a **frame**. With 128
elements and a pulse repetition rate of 6.4 kHz a frame takes 20 ms.

**Block.** The appendix's unit of time: 20 ms. Here one block holds one frame. The stimulus is
on in half of the blocks and off in the other half.

**Resolution cell.** The volume of tissue whose echo the focused array cannot subdivide. Here it
is 1,084 µm across the array (the two-way full width at half maximum measured by the
repository's run `cda352e0c61c`; the appendix quotes 654 µm from a paraxial formula), 2.27 mm
across the scan plane (set by an assumed element height of 12 mm) and 0.43 mm along the beam
(set by the pulse): 1.05 mm³.

**Signal-to-noise ratio (SNR), in dB.** Always an amplitude ratio, 20 log₁₀: the amplitude of an
echo over the standard deviation of the noise in one of its two quadratures. The appendix uses
the same convention (12 nm over 8 nm is +3.5 dB). Efficiencies, noise figures and intensities
are power ratios, 10 log₁₀, as everywhere else.

**Displacement from an echo.** Tissue that moves by u along the beam delays its echo by 2u / c,
which is a phase of 4πu / λ at wavelength λ (770 µm at 2 MHz and 1,540 m/s). Noise changes the
phase of an echo of SNR ρ by 1 / ρ radians. So one frame reads the position of a cell to

    σ_frame = λ / (4π ρ),        ρ = SNR of the focused echo of that cell in one frame.

A 12 nm displacement is 1.96 × 10⁻⁴ rad: 74 dB under the echo it rides on
(`docs/design/measurement_chain.md`).

**Pair.** The difference of one stimulus-on frame and one stimulus-off frame: √2 σ_frame.

**Per-block floor in the sense of E.1.** The appendix writes the aggregate ratio as
(height / floor) × √(number of blocks). A lock-in over N blocks, half on and half off, has the
standard error 2 σ_frame / √N. For the appendix's formula to be true its "per-block floor" must
therefore be **2 σ_frame**. All floors in this document are in that sense. A test draws the
lock-in and checks the factor.

## 4. What the appendix assumes, restated as an echo

- An 8 nm per-block floor is 4 nm per frame, which needs **83.7 dB** of focused echo SNR per
  frame and resolution cell. (Read as the noise of the quantity itself, 8 nm needs 77.7 dB, the
  "about 78 dB" of the design notes; read as one pair, 80.7 dB per frame. The three differ only
  in which of the definitions above "per block" is taken to mean.)
- Electronics 6 to 30 dB under that floor (appendix C.1) is 89.7 to 113.7 dB.
- In the harness's own terms the same requirement reads: 48.3 dB of aggregate SNR needs
  **57.7 dB of echo SNR per matrix entry per block**. This rests on one number, the size of the
  change that a 12 nm displacement of one resolution cell makes relative to the resting matrix,
  quoted in this track's brief as 3.07 × 10⁻⁵. Re-derived here from the harness's steering
  vectors for scatterers of white reflectivity on the focal line: the change is
  (4πu / λ) × 0.983 × √(extent of the patch / 38.6 mm), where 0.983 is the mean obliquity of the
  aperture and 38.6 mm is the length of line that returns the energy the whole ±30 mm region
  does. That gives 3.23 × 10⁻⁵ for a patch with sharp borders 1,084 µm wide (57.2 dB per entry)
  and 2.80 × 10⁻⁵ for a Gaussian patch of that full width at half maximum (58.5 dB); the quoted
  figure lies between them. The closed form agrees with the sums over the line to 2 % (test).
  The two routes are one requirement: 57.7 dB per entry is 83.7 dB focused, because focusing
  adds √(128 × 128) and one cell holds 16 % of the line's echo amplitude.

## 5. The chain

For one transmitting element, one receiving element and one resolution cell. Values are the
central estimate at 2.5 mm with the element's face at the mechanical-index limit.

| step | formula | value |
| --- | --- | --- |
| pressure at the element's face | transmit sensitivity × drive, capped at MI × √f | 2.69 MPa (the cap: 1.9 × √2) |
| spreading to the cell | element area / (λ × distance) | 2.36 mm² / (0.77 mm × 40 mm) = 0.077 |
| directivity and extra path of an off-axis element | cos²θ × sinc(width × sin θ / λ), RMS over the aperture | −0.30 dB each way |
| brain and scalp | 0.6 dB/cm/MHz × 2 MHz × 37.5 mm | 4.5 dB each way |
| skull | section 6 | 12.0 dB each way |
| pressure at the cell | product of the above | 29.7 kPa |
| scattered back | √(η V) / distance, η the backscatter coefficient, V the cell | √(4.07 × 10⁻³ m⁻¹ sr⁻¹ × 1.05 mm³) / 40 mm = 5.2 × 10⁻⁵ |
| echo at the receiving element | × return losses | 0.22 Pa |
| receive sensitivity | √(4 R A × efficiency / Z): 200 Ω, 2.36 mm², −10 dB, 1.60 MRayl | 10.9 µV/Pa |
| noise density | √(4 k T R) and the amplifier's 0.75 nV/√Hz: noise figure 0.68 dB | 1.97 nV/√Hz, i.e. 0.18 mPa/√Hz |
| gate bandwidth | 1 / ∫env², a gate matched to the pulse | 1.81 MHz |
| SNR of one pair of elements | echo voltage / noise voltage | −0.8 dB |
| focusing | × √(M Q) × coherence | +42.1 dB: **41.3 dB** |
| displacement noise | λ / (4π ρ) per frame, × 2 per block | 525 nm per frame, **1.05 µm per block** |

The echo of one cell on one pair of elements is about as large as the noise. Everything the
array has it gets from adding 16,384 pairs.

**The exposure limits as the cap.** The United States regulator's limits for diagnostic
ultrasound are a mechanical index (MI: peak rarefactional pressure in MPa over the square root
of the frequency in MHz) of at most 1.9, and a spatial-peak temporal-average intensity
(I_SPTA.3) of at most 720 mW/cm², both "derated", that is, computed from a measurement in water
reduced by 0.3 dB per cm per MHz. Three rungs of drive are computed:

1. *Hardware*: each element fired alone at 10 kPa/V × 80 V = 0.8 MPa. Both numbers are
   unsourced. 30.8 dB at 2.5 mm.
2. *MI at the limit*: each element fired alone with 2.69 MPa at its face, where an unfocused
   element's field peaks. A pulser would need 134 to 538 V for it at 20 to 5 kPa/V. The
   time-average intensity is then 6 mW/cm², a hundredth of its limit: single-element firing
   cannot spend the intensity allowance, because only one frame fits in a block.
3. *I_SPTA.3 at the limit*: an upper bound for any way of coding the transmissions (all elements
   firing with orthogonal codes, long coded pulses, plane waves). The argument is about energy
   and does not depend on the scheme: the energy per area that reaches the cell in one block is
   at most 720 mW/cm² × 20 ms, corrected from the derated to the real path; the cell returns
   that × η × V per steradian; the aperture subtends its area over distance²; a matched
   receiver has ρ² = 2 × efficiency × energy / (k T × noise factor). It is 24.6 dB above rung 2
   at every thickness. Coding all 128 elements gains 21 dB of that. Short pulses at 6.4 kHz
   reach it with MI 1.8, so both limits are respected.

## 6. Inputs: what is sourced and what is not

Each input has a central value and a favourable and an unfavourable end, named by what they do
to the SNR. "Sourced" means a document I opened on 2026-11-17 gives the number; where I read
only an abstract, that is said. "Unsourced" means no document was opened that gives it, and the
range is a stated guess. The full citations are in `data/derived/budget_inputs.yaml`.

| input | central | favourable | unfavourable | status and source |
| --- | --- | --- | --- | --- |
| exposure limits | MI 1.9; I_SPTA.3 720 mW/cm²; derating 0.3 dB/cm/MHz | | | **sourced**: FDA guidance of 21 February 2023, sections 5.2.4 and 5.2.8 and glossary |
| skull, one way at 2 MHz | 4.8 dB/mm: 12.0 / 19.2 / 31.2 dB | 3.1 dB + 2.66 dB/mm: 9.8 / 13.7 / 20.4 dB | 3.1 dB + 6.1 dB/mm: 18.4 / 27.5 / 42.8 dB | **sourced at 2.5 mm, extrapolated in thickness beyond 3 mm.** Central: the appendix's own D.3 (the simulated skull of run `7e980b49c0fd` has 11.6 / 15.8 / 23.8). Favourable: 13.3 dB/cm at 1 MHz (Pinton et al. 2012, abstract) carried to 2 MHz in proportion to frequency, plus two bone faces; checked against Pichardo et al. 2011, Table 3. Unfavourable: median of five temporal bones at 2.00 MHz, 1.9 to 3.0 mm thick (Ammi et al. 2008, Tables 2 and 3) |
| backscatter of brain at 5 MHz | 4.02 × 10⁻⁴ cm⁻¹ sr⁻¹ | 5.67 × 10⁻⁴ | 2.37 × 10⁻⁴ | **sourced** (abstract): fresh bovine brain, Hoffmeister et al. 2025; ± one standard deviation |
| its power of frequency, 5 to 2 MHz | 2.5 | 1 | 4 | **unsourced**: 4 is scattering by structures far smaller than the wavelength; soft tissues are usually quoted between 1 and 3 |
| brain attenuation | 0.6 dB/cm/MHz | 0.546 | 0.8 | **sourced** (central: Aubry et al. 2022, Table I; favourable: Hoffmeister et al. 2025); the unfavourable end is assumed |
| brain density | 1,040 kg/m³ | | | **sourced**: Aubry et al. 2022, Table I |
| amplifier noise | 0.75 nV/√Hz | 0.63 | 1.1 | **sourced**: Texas Instruments AFE5818 product page |
| receive efficiency (acoustic power intercepted → electrical power available, cable included) | −10 dB | −3 dB | −20 dB | **unsourced** |
| source resistance seen by the amplifier | 200 Ω | 1,000 Ω | 50 Ω | **unsourced** |
| element height (out of the scan plane) | 12 mm | 14 mm | 8 mm | **unsourced** |
| transmit sensitivity; drive (rung 1 only) | 10 kPa/V; 80 V | 20; 96 | 5; 50 | **unsourced** |
| aberration left uncorrected | none | none | all of 29 / 34 / 60 ns RMS | the delays are from run `7e980b49c0fd`; how much a calibration leaves is **unsourced** |

With the brain's backscatter carried to 2 MHz the central value is 4.07 × 10⁻⁵ cm⁻¹ sr⁻¹ and the
ends are 2.27 × 10⁻⁴ and 6.1 × 10⁻⁶: a factor of 37 in echo energy.

The brief for this document named Fry and Barger (1978), Pichardo (2011), Pinton (2012),
Nicholas (1982), Duck (1990), ICRU Report 61 and IEC 60601-2-37. Of these I opened Pichardo in
full, and the abstracts of Pinton and of Fry and Barger (the latter gives no number I could
use). Nicholas, Duck, ICRU 61 and the IEC standard could not be reached and nothing is taken
from them. No probe data sheet was opened, which is why every transducer property is unsourced.

## 7. Results and what dominates

Focused echo SNR per frame and cell; per-block floor; aggregate SNR of 12 nm over 30,000
blocks. "Favourable" and "unfavourable" put every input at that end at once and are the
outside of the envelope, not a likely range.

| skull | rung | favourable | central | unfavourable | central is short of 83.7 dB by |
| --- | --- | --- | --- | --- | --- |
| 2.5 mm | 1 hardware | 60.1 dB, 121 nm, 24.7 dB | 30.8 dB, 3.5 µm, −4.6 dB | −21.2 dB | 52.9 dB |
| 2.5 mm | 2 MI at the limit | 63.0 dB, 87 nm, 27.6 dB | 41.3 dB, 1.05 µm, 5.9 dB | −0.6 dB | 42.4 dB |
| 2.5 mm | 3 I_SPTA.3 at the limit | 86.3 dB, 6.0 nm, 50.8 dB | 65.9 dB, 62 nm, 30.5 dB | 27.5 dB | 17.8 dB |
| 4 mm | 1 hardware | 52.5 dB, 292 nm, 17.0 dB | 16.8 dB, 17.8 µm, −18.6 dB | −39.4 dB | 66.9 dB |
| 4 mm | 2 MI at the limit | 55.4 dB, 209 nm, 20.0 dB | 27.3 dB, 5.3 µm, −8.1 dB | −18.8 dB | 56.4 dB |
| 4 mm | 3 I_SPTA.3 at the limit | 78.6 dB, 14 nm, 43.2 dB | 51.9 dB, 313 nm, 16.5 dB | 9.3 dB | 31.8 dB |
| 6.5 mm | 1 hardware | 39.7 dB, 1.3 µm, 4.3 dB | −6.6 dB, 263 µm, −42.0 dB | −72.4 dB | 90.3 dB |
| 6.5 mm | 2 MI at the limit | 42.6 dB, 0.9 µm, 7.2 dB | 3.9 dB, 78 µm, −31.5 dB | −51.8 dB | 79.8 dB |
| 6.5 mm | 3 I_SPTA.3 at the limit | 65.9 dB, 63 nm, 30.4 dB | 28.5 dB, 4.6 µm, −6.9 dB | −23.7 dB | 55.2 dB |

The same shortfalls hold against the 57.7 dB per matrix entry per block, because the two
requirements are one (section 4): the central estimate at 2.5 mm is 15.3 dB per entry per block
for rung 2 and 39.9 dB for rung 3.

One input moved at a time between its two ends, the others central (rung 2; rung 3 differs only
in not depending on the element height):

| input | 2.5 mm | 4 mm | 6.5 mm | status |
| --- | --- | --- | --- | --- |
| skull insertion loss | 17.2 dB | 27.5 dB | 44.7 dB | sourced at 2.5 mm, extrapolated beyond |
| receive efficiency | 17.0 dB | 17.0 dB | 17.0 dB | unsourced |
| brain backscatter (value and power of frequency) | 15.7 dB | 15.7 dB | 15.7 dB | sourced at 5 MHz, carried to 2 MHz unsourced |
| element height | 4.9 dB | 4.9 dB | 4.9 dB | unsourced |
| brain attenuation | 3.8 dB | 3.7 dB | 3.4 dB | sourced |
| source resistance | 2.1 dB | 2.1 dB | 2.1 dB | unsourced |
| aberration left uncorrected | 1.2 dB | 1.6 dB | 4.9 dB | unsourced |
| amplifier noise | 0.9 dB | 0.9 dB | 0.9 dB | sourced |
| root sum of squares of the half spans | ±14.8 dB | ±18.3 dB | ±25.5 dB | |

The ranges of section 2 are the central estimate ± that last row. It treats the inputs as
independent and their ranges as symmetric, which they are not exactly (the receive efficiency
is +7 / −10 dB about its centre); read the ranges to one significant figure.

I was asked to carry the backscatter's range through as the least certain input. It is carried,
but it is the third span, not the first. The skull's insertion loss spans more at every
thickness, because the published measurements at 2 MHz themselves disagree by 17 dB at 2 to
3 mm and stop there; and the transducer's receive efficiency spans as much as the backscatter
only because I found no data sheet.

## 8. What the headline leaves out

| left out | effect on the floor | size |
| --- | --- | --- |
| **Heating of the skull.** Rung 3 puts roughly 0.8 W through a 3 cm² aperture for 600 s. The standard the regulator points to adds a thermal index for bone at the surface. I did not open that standard; from memory the index is the acoustic power over 40 mW per cm of equivalent aperture diameter, which would read about ten here, where prolonged use is normally kept near one. If that is right, rung 3 loses about 10 dB. | worse | about 10 dB, **unverified** |
| **A displaced layer thinner than the range gate.** The harness keeps one number per trace and gate. The cell above is 0.43 mm deep. A displaced layer 2.5 mm deep read through a 13 µs gate (the shortest that keeps a point target's matrix rank one behind the simulated skull, run `7e980b49c0fd` and `docs/design/fullwave_design.md` 7.5) loses 6.0 dB against a gate that fits it; through the 40 µs gate of runs E11 and E12, 10.9 dB. A receiver that keeps every range sample does not lose this. | worse | 6 to 11 dB |
| **The clutter null.** The estimator removes a subspace before it looks. In the simulations this costs a point source 3.4 dB on the axis; on speckle a learned null cost 0 to 11 dB depending on the draw (`docs/design/measurement_chain.md` 7.3). | worse | 0 to 11 dB |
| **Speckle.** The echo amplitude of a given cell is random (Rayleigh distributed) about the RMS used here: half of the cells are below 0.83 of it and one in ten below 0.32, which is 9.8 dB. | worse for some cells | up to 10 dB in a tenth of the cells |
| **The shape of the cell.** The cell's volume is taken as the product of its three widths at half maximum. The energy-equivalent width of a focused two-way response is 0.75 of that in each of the two lateral dimensions. | worse | up to 2.5 dB |
| **Elevation.** The array is one line of elements; the 2.27 mm of the cell across the scan plane is a lens's. A displacement narrower than that is diluted in the same way as in depth. | worse | not estimated |
| **Off-axis cells** receive less than the 720 mW/cm² that rung 3 assumes under the aperture. | worse off axis | not estimated |
| **Coherent pick-up, cross-talk, reverberation that moves.** The noise here is thermal and independent between channels and frames, so it averages as √N. | worse if present | protocol P11 measures it |
| **Shear waves in the skull, the angle of incidence, a real transducer face.** | either | not estimated |

## 9. Converter, clock and temperature

None of these enters the tables above; each is a condition for the tables to hold.

**Converter.** A 14-bit converter with a signal-to-noise ratio of 75 dB relative to full scale
at 65 million samples per second (the AFE5818's figures; a 2 V peak-to-peak full scale is
assumed) has a noise of 22 nV/√Hz at its own input. Referred to the amplifier's input this is
0.044 nV/√Hz at the maximum gain of 54 dB, which adds 0.002 dB to the front end's 1.97 nV/√Hz,
and 4.4 nV/√Hz at the minimum gain of 14 dB, which adds 7.8 dB. So the gain at the depth of the
brain must be within about 25 dB of the maximum, which requires a gain that rises with time
after the skull's own echo has passed. An ideal converter's error does not average unless the
signal is dithered by at least half a step of noise (repository run `bcb8581cb3a5`: without
dither a 12 nm shift is recovered on average but with an error that is the same in every frame;
with half a step the error is noise). The front end's own noise is 31 steps at the converter at
maximum gain and 0.31 steps at minimum gain; this converter's own noise is 1.03 steps. Dither is
therefore present, but the bench must confirm it by showing that the noise falls as √N.

**Clock.** A timing error t between transmission and sampling reads as a displacement c t / 2:
**1 ps is 0.77 nm**. An error common to every channel of a frame does not average within the
frame: 5 ps would be 3.9 nm per frame, and the whole 8 nm per-block floor is 5.2 ps per frame.
Such an error moves every cell by the same amount, so it can be removed as a common mode (the
skull's own echo is a reference that the stimulus does not move), but then it must be measured.
An error independent per channel and firing averages over the matrix: 1 ps becomes 0.1 nm per
frame. Neither figure of the scanner was sourced.

**Temperature.** Sound in water at 37 °C speeds up by 1.74 m/s per kelvin (from the formula of
Lubbers and Graaff as reproduced on a web page; brain is assumed water-like, 1 to 2 m/s/K,
unsourced). A change of 1 mK along the 40 mm path reads as 45 nm. A steady drift of 1 mK/s is
0.9 nm between two frames 20 ms apart, with the same sign in every pair; alternating which of
the pair is "on" cancels it, and a stimulus schedule that is not periodic keeps it out of the
lock-in. What does not cancel is a temperature (or blood volume) change that the stimulus
itself causes: 10 mK over 1 mm of active tissue reads as 11 nm of apparent displacement of
everything behind it. It is slow (seconds) where a mechanical response is fast, and it grows
with depth behind the active region where a true displacement does not. Protocol P12 uses the
first of these differences (its late-latency control).

## 10. What a bench measurement must report to replace this estimate

In order of what each removes from the range. Protocols P10 and P11 (`docs/protocols/`)
produce all of them.

1. **The focused echo SNR per frame of a resolution cell of tissue-like speckle at 40 mm, with
   and without the skull in the path**, at a stated drive, pulse, gate and number of elements,
   with the noise taken from frames without transmission. This one number replaces the whole
   chain of section 5 for the conditions of the bench. State the exposure indices (MI,
   I_SPTA.3, the thermal index the scanner displays) at that drive.
2. **The insertion loss of the skull per element at 2 MHz, one way**, with the specimen's
   thickness under each element and whether it was fresh, fixed or dried and re-wetted, and the
   temperature. Report it as loss of energy (hydrophone scan or radiation force), separately
   from the arrival-time error per element, because the first is a loss and the second is
   corrected by calibration.
3. **The noise-equivalent pressure of one receive channel** in Pa/√Hz at 2 MHz, cable and
   scanner included (a calibrated hydrophone and a known field), and the peak pressure at an
   element's face per volt. These replace the unsourced receive efficiency, source resistance
   and transmit sensitivity.
4. **The displacement noise itself**: the standard deviation of the per-cell displacement
   estimate between repeated identical frames of a static phantom, per frame, and how it falls
   with the number of frames averaged, up to 30,000. If it stops falling as √N, the level at
   which it stops is the floor that matters, and it is not thermal.
5. **The backscatter coefficient of the phantom** at 2 MHz in absolute units, so that the
   bench's number can be carried to brain by the ratio of the coefficients. For brain itself at
   2 MHz I found no measurement; one on fresh tissue would remove the third span.
6. **Timing**: the jitter between transmit trigger and sampling clock, common and per channel,
   in picoseconds; and the temperature of the coupling water during the run, to 10 mK.

## 11. Reproduce

    # tests (Linux box; 40 tests, about 2 s)
    PYTHONPATH=src python -m pytest -q tests/test_budget.py -p no:cacheprovider
    # every table of this document
    PYTHONPATH=src python -m asterism.metrics.budget
