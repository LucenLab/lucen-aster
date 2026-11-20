# A paper noise budget: what displacement noise a real array delivers through a skull

Written for an experimentalist with a research ultrasound scanner who has not read this
repository, and for the owner of the appendix (`docs/ASTER_Appendix_C.pdf`). Nothing in this
document is a measurement. It is arithmetic on published numbers, on numbers derived here from
published ones, and on stated guesses, and every number in it is labelled as one of the three.

The arithmetic is `src/asterism/metrics/budget.py`, the inputs with their sources are
`data/derived/budget_inputs.yaml`, and `python -m asterism.metrics.budget` prints every table
below. "Verified" in this document means only that a test holds the arithmetic
(`tests/test_budget.py`); it never means that an instrument was seen to do it.

## In plain terms

Every simulation in this repository has to assume how noisy each reading of the brain's motion
is, and takes the figure from the appendix: 8 nm of background motion from the body in each
20 ms reading, with the noise of the electronics well below that. This document checks the
electronic part on paper, from published numbers for the hardware, the skull and brain tissue
and from stated guesses where no number was found; nothing in it is a measurement.

At the central estimate, for an array at 2 MHz aimed 40 mm deep, the electronics alone come out
well above 8 nm: 66 nm per reading behind 2.5 mm of skull with the best way of firing the array
that the safety limits on ultrasound exposure allow, 330 nm behind 4 mm of bone and 4.9 µm
behind 6.5 mm. The uncertainty is wide (16 to 280 nm at 2.5 mm) and comes mostly from how much sound
the skull absorbs and how strongly brain tissue reflects sound back. How well the transducer
turns sound into voltage, now taken from one published probe, adds less.

In practice this means the simulations should assume 10 to 300 nm of noise per reading through
2.5 mm of bone and should treat 2 MHz through 4 mm or more of bone as beyond what the exposure
limits can pay for; a bench measurement would remove the largest uncertainty, and the
transducer's, in an afternoon.

---

## 1. The question

The method under test reads a [displacement](../GLOSSARY.md#displacement) of the brain's tissue,
about 10 nm high and locked to a
[stimulus](../GLOSSARY.md#stimulus-blocks-on-and-off-and-the-lock-in), from the change it makes
in the ultrasound echo. Every simulation in this repository takes the signal-to-noise ratio of
that reading (how far it stands above the noise) as an input.

The appendix supplies it: it takes the measurement to be limited by an 8 nm "physiological
[clutter](../GLOSSARY.md#clutter) floor" per 20 ms [block](../GLOSSARY.md#frame-and-block), puts
the electronic (thermal) noise 6 to 30 [dB](../GLOSSARY.md#decibels-db) below that floor, and
averages 30,000 blocks (600 s) to reach an aggregate ratio (the ratio after averaging the whole
acquisition) of 48.3 dB.

Nothing in the repository says whether a real array behind a real skull delivers an electronic
noise that low. This document estimates it, for the
[operating point](../GLOSSARY.md#operating-point) the simulations use: 128
[elements](../GLOSSARY.md#ultrasound-array), 2 MHz,
[numerical aperture](../GLOSSARY.md#numerical-aperture-na) 0.30 (a 25.2 mm aperture), a target
40 mm deep, behind a skull 2.5, 4 or 6.5 mm thick (the appendix's temporal window, squamous
temporal bone and parietal bone, three places on the skull).

---

## 2. The answer

The table's columns are defined further on:
[full-matrix capture](../GLOSSARY.md#transmit-receive-matrix) in section 3, and the mechanical
index, the exposure limits and the coding of the transmissions in section 5.

Per 20 ms block and [resolution cell](../GLOSSARY.md#two-way-width-w-resolution-cell), in the
sense the appendix uses a per-block floor (section 3), at the central estimate of every input,
with the range that the uncertain inputs give when combined as a root sum of squares:

| skull | plain full-matrix capture, each element fired alone with its face at the mechanical-index limit | the most any transmit coding can deliver inside the exposure limits |
| --- | --- | --- |
| 2.5 mm | 1.04 µm (0.25 to 4.3 µm) | 66 nm (16 to 280 nm) |
| 4 mm | 5.2 µm (0.79 to 35 µm) | 330 nm (51 nm to 2.2 µm) |
| 6.5 mm | 77 µm (4.8 µm to 1.3 mm) | 4.9 µm (0.31 to 80 µm) |
| the appendix assumes | 8 nm of clutter, and electronics 6 to 30 dB under it (0.25 to 4 nm) | the same |

- **At the central estimate the electronic noise is above the 8 nm the appendix assumes, not
  below it**: by 18 dB behind the thinnest skull with the best transmit coding the exposure
  limits allow, by 42 dB with plain single-element firing, and by 32 to 80 dB behind the thicker
  skulls. 8 nm per block is not reached at any thickness even with every uncertain input at its
  favourable end at once: the nearest is 9.6 nm, at 2.5 mm with the best coding.

- **The aggregate ratio that follows** for a 12 nm displacement after 600 s, from electronics
  alone, is 29.9 dB at 2.5 mm with the best coding (range 17 to 42 dB), where the appendix has
  48.3 dB; with plain single-element firing it is 6.0 dB (−6 to 18). For the 8.03 nm of the
  paper the appendix cites, subtract 3.5 dB.

- **The range is wide: $`\pm 12`$ dB at 2.5 mm, $`\pm 16`$ dB at 4 mm, $`\pm 24`$ dB at
  6.5 mm.** Two inputs carry most of it: the skull's
  [insertion loss](../GLOSSARY.md#aberration-and-insertion-loss) (17 dB of span at 2.5 mm, 45 dB
  at 6.5 mm) and the backscatter of brain tissue (how strongly it scatters sound back to the
  array; 16 dB). The transducer's receive efficiency, derived from one published probe, adds
  7 dB. The skull dominates at every thickness; of the tissue's own properties the backscatter is
  the least known. A bench measurement removes the skull's span and the transducer's in an
  afternoon (section 10); the backscatter's needs living tissue.

- **What the simulations should take from this.** The electronic noise per block is not a
  small correction to an 8 nm clutter floor. Runs that sweep it should cover 10 to 300 nm per
  block at 2.5 mm and should treat 4 mm and thicker bone at 2 MHz as outside what the exposure
  limits can pay for.

These figures leave out several things, nearly all of which make the real number worse (section
8): chiefly the thermal limit on the skull, a displaced layer thinner than the
[range gate](../GLOSSARY.md#range-gate), the cost of the
[clutter null](../GLOSSARY.md#clutter-null), and the cells whose own echo happens to be weak.

---

## 3. Terms and conventions

**Full-matrix capture.** One element of the array fires a short pulse and every element records
the echo; this is repeated for each element in turn. With $`M`$ transmitting and $`Q`$ receiving
elements the result is an $`M \times Q`$ matrix of echo traces. One such matrix is a **frame**.
With 128 elements and a pulse repetition rate of 6.4 kHz a frame takes 20 ms.

**Block.** The appendix's unit of time: 20 ms. Here one block holds one frame. The stimulus is
on in half of the blocks and off in the other half.

**Resolution cell.** The volume of tissue whose echo the focused array cannot subdivide. Here it
is 1,084 µm across the array (the two-way full width at half maximum measured by the
repository's run `cda352e0c61c`; the appendix quotes 654 µm from a
[paraxial formula](../GLOSSARY.md#paraxial-formula)), 2.10 mm across the scan plane (set by an
element height of 13 mm, the elevation aperture of a published 2.8 MHz phased array) and
0.43 mm along the beam (set by the pulse): 0.97 mm³.

**Signal-to-noise ratio (SNR), in dB.** Always an amplitude ratio, $`20\log_{10}`$: the
amplitude of an echo over the standard deviation of the noise in one of its two quadratures (the
in-phase and quadrature components into which the echo is split). The appendix uses the same
convention (12 nm over 8 nm is +3.5 dB). Efficiencies, noise figures and intensities are power
ratios, $`10\log_{10}`$, as everywhere else.

**Displacement from an echo.** Tissue that moves by $`u`$ along the beam delays its echo by
$`2u/c`$, which is a [phase](../GLOSSARY.md#phase) of $`4\pi u/\lambda`$ at
[wavelength](../GLOSSARY.md#frequency-and-wavelength) $`\lambda`$ (770 µm at 2 MHz and
1,540 m/s). Noise changes the phase of an echo of SNR $`\rho`$ by $`1/\rho`$ radians. So one
frame reads the position of a cell to

```math
\sigma_{\mathrm{frame}} = \frac{\lambda}{4\pi\rho}, \qquad \rho = \text{SNR of the focused echo of that cell in one frame.}
```

A 12 nm displacement is $`1.96\times10^{-4}`$ rad: 74 dB under the echo it rides on
(`docs/design/measurement_chain.md`).

**Pair.** The difference of one stimulus-on frame and one stimulus-off frame:
$`\sqrt{2}\,\sigma_{\mathrm{frame}}`$.

**Per-block floor in the sense of E.1.** The appendix writes the aggregate ratio as
$`(\text{height}/\text{floor}) \times \sqrt{\text{number of blocks}}`$. A lock-in (the average
of the stimulus-on blocks minus that of the stimulus-off blocks) over $`N`$ blocks, half on and
half off, has the standard error $`2\sigma_{\mathrm{frame}}/\sqrt{N}`$. For the appendix's
formula to be true its "per-block floor" must therefore be **$`2\sigma_{\mathrm{frame}}`$**. All
floors in this document are in that sense. A test draws the lock-in and checks the factor.

---

## 4. What the appendix assumes, restated as an echo

- An 8 nm per-block floor is 4 nm per frame, which needs **83.7 dB** of focused echo SNR per
  frame and resolution cell. (Read as the noise of the quantity itself, 8 nm needs 77.7 dB, the
  "about 78 dB" of the design notes; read as one pair, 80.7 dB per frame. The three differ only
  in which of the definitions above "per block" is taken to mean.)

- Electronics 6 to 30 dB under that floor (appendix C.1) is 89.7 to 113.7 dB.

- In the harness's own terms (the harness is the simulation code of this repository) the same
  requirement reads: 48.3 dB of aggregate SNR needs **57.7 dB of echo SNR per matrix entry per
  block**. This rests on one number, the size of the change that a 12 nm displacement of one
  resolution cell makes relative to the resting matrix, quoted in this track's brief as
  $`3.07\times10^{-5}`$.

  Re-derived here from the harness's steering vectors (its model of how each element sees a
  point) for [scatterers](../GLOSSARY.md#scatterer) of white reflectivity (random and
  uncorrelated from point to point) on the [focal line](../GLOSSARY.md#focal-plane): the change
  is

  ```math
  \frac{4\pi u}{\lambda} \times 0.983 \times \sqrt{\frac{\text{extent of the patch}}{38.6\ \text{mm}}},
  ```

  where 0.983 is the mean obliquity of the aperture (the average reduction for elements that see
  the cell at an angle) and 38.6 mm is the length of line that returns the energy the whole
  $`\pm 30`$ mm region does. That gives $`3.23\times10^{-5}`$ for a patch with sharp borders
  1,084 µm wide (57.2 dB per entry) and $`2.80\times10^{-5}`$ for a Gaussian patch of that full
  width at half maximum (58.5 dB); the quoted figure lies between them. The closed form agrees
  with the sums over the line to 2 % (test).

  The two routes are one requirement: 57.7 dB per entry is 83.7 dB focused, because focusing
  adds $`\sqrt{128 \times 128}`$ and one cell holds 16 % of the line's echo amplitude.

---

## 5. The chain

For one transmitting element, one receiving element and one resolution cell. Values are the
central estimate at 2.5 mm with the element's face at the mechanical-index limit.

| step | formula | value |
| --- | --- | --- |
| pressure at the element's face | transmit sensitivity × drive, capped at $`\mathrm{MI} \times \sqrt{f}`$ | 2.69 MPa (the cap: $`1.9 \times \sqrt{2}`$) |
| spreading to the cell | element area / ($`\lambda`$ × distance) | 2.56 mm² / (0.77 mm × 40 mm) = 0.083 |
| directivity and extra path of an off-axis element | $`\cos^2\theta \times \operatorname{sinc}(\text{width} \times \sin\theta/\lambda)`$, RMS over the aperture | −0.30 dB each way |
| brain and scalp | 0.6 dB/cm/MHz × 2 MHz × 37.5 mm | 4.5 dB each way |
| skull | section 6 | 12.0 dB each way |
| pressure at the cell | product of the above | 32.2 kPa |
| scattered back | $`\sqrt{\eta V}/\text{distance}`$, $`\eta`$ the backscatter coefficient, $`V`$ the cell | $`\sqrt{4.07\times10^{-3}\ \mathrm{m^{-1}\,sr^{-1}} \times 0.97\ \mathrm{mm^3}}\,/\,40\ \mathrm{mm} = 5.0\times10^{-5}`$ |
| echo at the receiving element | × return losses | 0.23 Pa |
| receive sensitivity | $`\sqrt{4RA \times \text{efficiency}/Z}`$: 100 $`\Omega`$, 2.56 mm², −10 dB, 1.60 MRayl | 8.0 µV/Pa |
| noise density | $`\sqrt{4kTR}`$ and the amplifier's 0.75 $`\mathrm{nV}/\sqrt{\mathrm{Hz}}`$: noise figure 1.27 dB | 1.49 $`\mathrm{nV}/\sqrt{\mathrm{Hz}}`$, i.e. 0.19 $`\mathrm{mPa}/\sqrt{\mathrm{Hz}}`$ |
| gate bandwidth | $`1/\int \mathrm{env}^2`$, a gate matched to the pulse | 1.81 MHz |
| SNR of one pair of elements | echo voltage / noise voltage | −0.7 dB |
| focusing | $`\times \sqrt{MQ} \times \text{coherence}`$ | +42.1 dB: **41.4 dB** |
| displacement noise | $`\lambda/(4\pi\rho)`$ per frame, × 2 per block | 519 nm per frame, **1.04 µm per block** |

The echo of one cell on one pair of elements is about as large as the noise. Everything the
array has it gets from adding 16,384 pairs.

**The exposure limits as the cap.** The United States regulator's limits for diagnostic
ultrasound are a mechanical index (MI: peak rarefactional pressure, the largest drop below the
ambient pressure, in MPa over the square root of the frequency in MHz) of at most 1.9, and a
spatial-peak temporal-average intensity ($`I_{\mathrm{SPTA.3}}`$, the time-averaged intensity
where it is highest) of at most 720 mW/cm², both "derated", that is, computed from a measurement
in water reduced by 0.3 dB per cm per MHz. Three rungs of drive are computed:

1. *Hardware*: each element fired alone at 10 kPa/V × 75 V = 0.75 MPa: the face pressure per
   volt derived from one published 3 MHz probe, and the drive that probe was run at
   (section 6). 30.4 dB at 2.5 mm.

2. *MI at the limit*: each element fired alone with 2.69 MPa at its face, where an unfocused
   element's field peaks. A pulser (the circuit that drives an element) would need 122 to 358 V
   for it at 22 to 7.5 kPa/V, more than the $`\pm 96`$ V a research scanner's pulser gives. The
   time-average intensity is then 6 mW/cm², a hundredth of its limit: single-element firing
   cannot spend the intensity allowance, because only one frame fits in a block.

3. *$`I_{\mathrm{SPTA.3}}`$ at the limit*: an upper bound for any way of coding the
   transmissions (all elements firing with orthogonal codes, long coded pulses, plane waves).
   The argument is about energy and does not depend on the scheme: the energy per area that
   reaches the cell in one block is at most 720 mW/cm² × 20 ms, corrected from the derated to
   the real path; the cell returns that $`\times\, \eta \times V`$ per steradian; the aperture
   subtends its area over $`\text{distance}^2`$; a matched receiver has
   $`\rho^2 = 2 \times \text{efficiency} \times \text{energy}/(kT \times \text{noise factor})`$.

   It is 23.9 dB above rung 2 at every thickness. Coding all 128 elements gains 21 dB of that.
   Short pulses at 6.4 kHz reach it with MI 1.8, so both limits are respected.

---

## 6. Inputs: what is sourced and what is not

Each input has a central value and a favourable and an unfavourable end, named by what they do
to the SNR. "Sourced" means a document I opened on 2026-11-17 (2026-11-20 for the transducer,
the scanner and the thicker skull) gives the number; where I read only an abstract, that is
said. "Derived" means the number is computed here from published ones, with each assumed step
named. "Unsourced" means no document was opened that gives it, and the range is a stated guess.
The full citations and derivations are in `data/derived/budget_inputs.yaml`.

| input | central | favourable | unfavourable | status and source |
| --- | --- | --- | --- | --- |
| exposure limits | MI 1.9; $`I_{\mathrm{SPTA.3}}`$ 720 mW/cm²; derating 0.3 dB/cm/MHz | | | **sourced**: FDA guidance of 21 February 2023, sections 5.2.4 and 5.2.8 and glossary |
| skull, one way at 2 MHz | 4.8 dB/mm: 12.0 / 19.2 / 31.2 dB | 3.1 dB + 2.66 dB/mm: 9.8 / 13.7 / 20.4 dB | 3.1 dB + 6.1 dB/mm: 18.4 / 27.5 / 42.8 dB | **sourced at 2.5 mm, extrapolated in thickness beyond 3 mm.** Central: the appendix's own D.3 (the simulated skull of run `7e980b49c0fd` has 11.6 / 15.8 / 23.8). Favourable: 13.3 dB/cm at 1 MHz (Pinton et al. 2012, abstract) carried to 2 MHz in proportion to frequency, plus two bone faces; checked against Pichardo et al. 2011, Table 3. Unfavourable: median of five temporal bones at 2.00 MHz, 1.9 to 3.0 mm thick (Ammi et al. 2008, Tables 2 and 3). Beyond 3 mm, a layer-by-layer cross-check from Webb et al. 2021 (attenuation of single layers of dried skull at 2.25 MHz) gives 16 to 23 dB for 4 mm of compact bone, around the central value, but 35 to 40 dB for a 6.5 mm parietal bone with a diploë: the central extrapolation is optimistic there |
| backscatter of brain at 5 MHz | $`4.02\times10^{-4}`$ $`\mathrm{cm}^{-1}\,\mathrm{sr}^{-1}`$ | $`5.67\times10^{-4}`$ | $`2.37\times10^{-4}`$ | **sourced** (abstract): fresh bovine brain, Hoffmeister et al. 2025; $`\pm`$ one standard deviation |
| its power of frequency, 5 to 2 MHz | 2.5 | 1 | 4 | **unsourced**: 4 is scattering by structures far smaller than the wavelength; soft tissues are usually quoted between 1 and 3 |
| brain attenuation | 0.6 dB/cm/MHz | 0.546 | 0.8 | **sourced** (central: Aubry et al. 2022, Table I; favourable: Hoffmeister et al. 2025); the unfavourable end is assumed |
| brain density | 1,040 kg/m³ | | | **sourced**: Aubry et al. 2022, Table I |
| amplifier noise | 0.75 $`\mathrm{nV}/\sqrt{\mathrm{Hz}}`$ | 0.63 | 1.3 | **sourced**: Texas Instruments AFE5818 product page; the unfavourable end is a research scanner's own noise figure (Verasonics Vantage brochure: 1.5 to 3.0 dB for a 100 $`\Omega`$ probe) |
| receive efficiency (acoustic power intercepted $`\to`$ electrical power available, cable included) | −10 dB | −7 dB | −14 dB | **derived** from one published 3 MHz probe (Engholm et al. 2018: receive sensitivity 14.4 µV/Pa, insertion loss −15.9 dB, element capacitance 301.7 pF): −7.4 to −10.9 dB for the element, less about 1 dB for a lens and a cable (assumed) |
| source resistance seen by the amplifier | 100 $`\Omega`$ | 500 $`\Omega`$ | 50 $`\Omega`$ | **derived**: the central value is the probe impedance the Vantage's noise figure is specified for; the range scales Engholm et al.'s element to this one, with and without a cable |
| element height (out of the scan plane) | 13 mm | 14 mm | 11.5 mm | **sourced**: elevation aperture of the GE M5Sc-D (2.8 MHz) and C1-6-D (3.4 MHz), Verasonics data sheet; 14 mm for the P4-2v (MUST toolbox, a secondary source) |
| transmit sensitivity; drive (rung 1 only) | 10 kPa/V; 75 V | 22; 96 | 7.5; 50 | transmit sensitivity **derived** from Engholm et al. 2018 (1.68 MPa at the face at $`\pm 75`$ V, 3 MHz: 11.2 or 22.4 kPa/V as the pressure is read peak to peak or peak, carried to 2 MHz); drive **sourced** (the 75 V that probe was run at; 96 V the Vantage pulser's maximum, 192 V peak to peak); 50 V assumed |
| aberration (distortion of the wave by the bone) left uncorrected | none | none | all of 29 / 34 / 60 ns RMS | the delays are from run `7e980b49c0fd`; how much a [calibration](../GLOSSARY.md#calibration-pilots-and-the-calibration-error) leaves is **unsourced** |

With the brain's backscatter carried to 2 MHz the central value is $`4.07\times10^{-5}`$
$`\mathrm{cm}^{-1}\,\mathrm{sr}^{-1}`$ and the ends are $`2.27\times10^{-4}`$ and $`6.1\times10^{-6}`$: a factor of 37 in
echo energy.

The brief for this document named Fry and Barger (1978), Pichardo (2011), Pinton (2012),
Nicholas (1982), Duck (1990), ICRU Report 61 and IEC 60601-2-37. Of these I opened Pichardo in
full, and the abstracts of Pinton and of Fry and Barger (the latter gives no number I could
use). Nicholas, Duck, ICRU 61 and the IEC standard could not be reached and nothing is taken
from them. On 2026-11-20 a probe data sheet (Verasonics' sheet of GE probes), a research
scanner's brochure (the Verasonics Vantage) and one probe paper that gives both the electrical
and the acoustic measurements (Engholm et al. 2018) were opened, and the transducer's properties
come from them; those that need a step of arithmetic or an assumption are marked derived. No
2 MHz probe's data sheet that gives a sensitivity or an impedance was found, and the power of
frequency of brain backscatter is still unsourced.

---

## 7. Results and what dominates

Focused echo SNR per frame and cell; per-block floor; aggregate SNR of 12 nm over 30,000
blocks. "Favourable" and "unfavourable" put every input at that end at once and are the
outside of the envelope, not a likely range.

| skull | rung | favourable | central | unfavourable | central is short of 83.7 dB by |
| --- | --- | --- | --- | --- | --- |
| 2.5 mm | 1 hardware | 56.8 dB, 176 nm, 21.4 dB | 30.4 dB, 3.7 µm, −5.0 dB | −9.4 dB | 53.3 dB |
| 2.5 mm | 2 MI at the limit | 58.9 dB, 139 nm, 23.5 dB | 41.4 dB, 1.04 µm, 6.0 dB | 7.7 dB | 42.3 dB |
| 2.5 mm | 3 $`I_{\mathrm{SPTA.3}}`$ at the limit | 82.2 dB, 9.6 nm, 46.7 dB | 65.3 dB, 66 nm, 29.9 dB | 32.6 dB | 18.4 dB |
| 4 mm | 1 hardware | 49.2 dB, 426 nm, 13.8 dB | 16.3 dB, 18.7 µm, −19.1 dB | −27.7 dB | 67.4 dB |
| 4 mm | 2 MI at the limit | 51.3 dB, 335 nm, 15.9 dB | 27.4 dB, 5.2 µm, −8.0 dB | −10.5 dB | 56.3 dB |
| 4 mm | 3 $`I_{\mathrm{SPTA.3}}`$ at the limit | 74.5 dB, 23 nm, 39.1 dB | 51.3 dB, 334 nm, 15.9 dB | 14.4 dB | 32.4 dB |
| 6.5 mm | 1 hardware | 36.4 dB, 1.8 µm, 1.0 dB | −7.1 dB, 277 µm, −42.5 dB | −60.7 dB | 90.8 dB |
| 6.5 mm | 2 MI at the limit | 38.5 dB, 1.5 µm, 3.1 dB | 4.0 dB, 77 µm, −31.4 dB | −43.6 dB | 79.7 dB |
| 6.5 mm | 3 $`I_{\mathrm{SPTA.3}}`$ at the limit | 61.8 dB, 100 nm, 26.3 dB | 27.9 dB, 4.9 µm, −7.5 dB | −18.6 dB | 55.8 dB |

The same shortfalls hold against the 57.7 dB per matrix entry per block, because the two
requirements are one (section 4): the central estimate at 2.5 mm is 15.4 dB per entry per block
for rung 2 and 39.3 dB for rung 3.

In practice this means that no entry of the table reaches the 83.7 dB the appendix needs, not
even the best transmit coding behind 2.5 mm of skull with every input at its favourable end at
once (82.2 dB).

One input moved at a time between its two ends, the others central (rung 2; rung 3 differs only
in not depending on the element height):

| input | 2.5 mm | 4 mm | 6.5 mm | status |
| --- | --- | --- | --- | --- |
| skull insertion loss | 17.2 dB | 27.5 dB | 44.7 dB | sourced at 2.5 mm, extrapolated beyond |
| brain backscatter (value and power of frequency) | 15.7 dB | 15.7 dB | 15.7 dB | sourced at 5 MHz, carried to 2 MHz unsourced |
| receive efficiency | 7.0 dB | 7.0 dB | 7.0 dB | derived |
| brain attenuation | 3.8 dB | 3.7 dB | 3.4 dB | sourced |
| amplifier noise | 2.1 dB | 2.1 dB | 2.1 dB | sourced |
| source resistance | 2.0 dB | 2.0 dB | 2.0 dB | derived |
| element height | 1.7 dB | 1.7 dB | 1.7 dB | sourced |
| aberration left uncorrected | 1.2 dB | 1.6 dB | 4.9 dB | unsourced |
| root sum of squares of the half spans | $`\pm 12.4`$ dB | $`\pm 16.4`$ dB | $`\pm 24.2`$ dB | |

The ranges of section 2 are the central estimate $`\pm`$ that last row. It treats the inputs as
independent and their ranges as symmetric, which they are not exactly (the receive efficiency
is +3 / −4 dB about its centre); read the ranges to one significant figure.

I was asked to carry the backscatter's range through as the least certain input. It is carried,
and it is the second span, not the first. The skull's insertion loss spans more at every
thickness, because the published measurements at 2 MHz themselves disagree by 17 dB at 2 to
3 mm and stop there; a layer-by-layer estimate from Webb et al. 2021 suggests that the central
extrapolation is 4 to 9 dB too optimistic one way through a 6.5 mm bone with a diploë. The
transducer's receive efficiency spanned as much as the backscatter until one probe's published
measurements replaced the guess; it now spans 7 dB.

---

## 8. What the headline leaves out

| left out | effect on the floor | size |
| --- | --- | --- |
| **Heating of the skull.** Rung 3 puts roughly 0.8 W through a 3 cm² aperture for 600 s. The standard the regulator points to adds a thermal index for bone at the surface. I did not open that standard; from memory the index is the acoustic power over 40 mW per cm of equivalent aperture diameter, which would read about ten here, where prolonged use is normally kept near one. If that is right, rung 3 loses about 10 dB. | worse | about 10 dB, **unverified** |
| **A displaced layer thinner than the range gate.** The harness keeps one number per trace and gate. The cell above is 0.43 mm deep. A displaced layer 2.5 mm deep read through a 13 µs gate (the shortest that keeps a point target's matrix rank one behind the simulated skull, run `7e980b49c0fd` and `docs/design/fullwave_design.md` 7.5) loses 6.0 dB against a gate that fits it; through the 40 µs gate of runs E11 and E12, 10.9 dB. A receiver that keeps every range sample does not lose this. | worse | 6 to 11 dB |
| **The clutter null.** The [estimator](../GLOSSARY.md#the-estimator) removes a subspace (the patterns the clutter can take) before it looks. In the simulations this costs a point source 3.4 dB on the axis; on [speckle](../GLOSSARY.md#speckle) a learned null cost 0 to 11 dB depending on the draw (`docs/design/measurement_chain.md` 7.3). | worse | 0 to 11 dB |
| **Speckle.** The echo amplitude of a given cell is random (Rayleigh distributed) about the RMS used here: half of the cells are below 0.83 of it and one in ten below 0.32, which is 9.8 dB. | worse for some cells | up to 10 dB in a tenth of the cells |
| **The shape of the cell.** The cell's volume is taken as the product of its three widths at half maximum. The energy-equivalent width of a focused two-way response is 0.75 of that in each of the two lateral dimensions. | worse | up to 2.5 dB |
| **Elevation.** The array is one line of elements; the 2.10 mm of the cell across the scan plane is a lens's. A displacement narrower than that is diluted in the same way as in depth. | worse | not estimated |
| **Off-axis cells** receive less than the 720 mW/cm² that rung 3 assumes under the aperture. | worse off axis | not estimated |
| **Coherent pick-up, cross-talk, reverberation that moves.** The noise here is thermal and independent between channels and frames, so it averages as $`\sqrt{N}`$. | worse if present | protocol P11 measures it |
| **Shear waves in the skull, the angle of incidence, a real transducer face.** | either | not estimated |

---

## 9. Converter, clock and temperature

None of these enters the tables above; each is a condition for the tables to hold.

**Converter.** A 14-bit converter (the analogue-to-digital converter that digitises each channel)
with a signal-to-noise ratio of 75 dB relative to full scale at 65 million samples per second
(the AFE5818's figures; a 2 V peak-to-peak full scale is assumed) has a noise of 22 $`\mathrm{nV}/\sqrt{\mathrm{Hz}}`$ at its
own input. Referred to the amplifier's input this is 0.044 $`\mathrm{nV}/\sqrt{\mathrm{Hz}}`$ at the maximum gain of 54 dB,
which adds 0.004 dB to the front end's 1.49 $`\mathrm{nV}/\sqrt{\mathrm{Hz}}`$, and 4.4 $`\mathrm{nV}/\sqrt{\mathrm{Hz}}`$ at the minimum gain of 14 dB,
which adds 9.9 dB. So the gain at the depth of the brain must be within about 25 dB of the
maximum, which requires a gain that rises with time after the skull's own echo has passed.

An ideal converter's error does not average unless the signal is dithered by at least half a
step of noise (a step is the smallest change the converter records; repository run
`bcb8581cb3a5`: without dither a 12 nm shift is recovered on average but with an error that is
the same in every frame; with half a step the error is noise). The front end's own noise is 24
steps at the converter at maximum gain and 0.24 steps at minimum gain; this converter's own
noise is 1.03 steps. Dither is therefore present, but the bench must confirm it by showing that
the noise falls as $`\sqrt{N}`$.

**Clock.** A timing error $`t`$ between transmission and sampling reads as a displacement
$`ct/2`$: **1 ps is 0.77 nm**. An error common to every channel of a frame does not average
within the frame: 4 ps, the bound one research scanner quotes for its clock (Verasonics
Vantage brochure: "less than 4ps RMS"), would be 3.1 nm per frame, and the whole 8 nm per-block
floor is 5.2 ps per frame. Such an error moves every cell by the same amount, so it can be removed as a common
mode (the skull's own echo is a reference that the stimulus does not move), but then it must be
measured.

An error independent per channel and firing averages over the matrix: 1 ps becomes 0.1 nm per
frame. Only the common figure is sourced, and only as one scanner's bound.

**Temperature.** Sound in water at 37 °C speeds up by 1.74 m/s per kelvin (from the formula of
Lubbers and Graaff as reproduced on a web page; brain is assumed water-like, 1 to 2 m/s/K,
unsourced). A change of 1 mK along the 40 mm path reads as 45 nm. A steady drift of 1 mK/s is
0.9 nm between two frames 20 ms apart, with the same sign in every pair; alternating which of
the pair is "on" cancels it, and a stimulus schedule that is not periodic keeps it out of the
lock-in.

What does not cancel is a temperature (or blood volume) change that the stimulus itself causes:
10 mK over 1 mm of active tissue reads as 11 nm of apparent displacement of everything behind
it. It is slow (seconds) where a mechanical response is fast, and it grows with depth behind the
active region where a true displacement does not. Protocol P12 uses the first of these
differences (its late-latency control).

---

## 10. What a bench measurement must report to replace this estimate

In order of what each removes from the range. Protocols P10 and P11 (`docs/protocols/`)
produce all of them.

1. **The focused echo SNR per frame of a resolution cell of tissue-like speckle at 40 mm, with
   and without the skull in the path**, at a stated drive, pulse, gate and number of elements,
   with the noise taken from frames without transmission. This one number replaces the whole
   chain of section 5 for the conditions of the bench. State the exposure indices (MI,
   $`I_{\mathrm{SPTA.3}}`$, the thermal index the scanner displays) at that drive.

2. **The insertion loss of the skull per element at 2 MHz, one way**, with the specimen's
   thickness under each element and whether it was fresh, fixed or dried and re-wetted, and the
   temperature. Report it as loss of energy (hydrophone scan or radiation force), separately
   from the arrival-time error per element, because the first is a loss and the second is
   corrected by calibration.

3. **The noise-equivalent pressure of one receive channel** in $`\mathrm{Pa}/\sqrt{\mathrm{Hz}}`$ at 2 MHz, cable and
   scanner included (a calibrated hydrophone and a known field), and the peak pressure at an
   element's face per volt. These replace the receive efficiency, source resistance and
   transmit sensitivity, which here are derived from one 3 MHz probe of another design.

4. **The displacement noise itself**: the standard deviation of the per-cell displacement
   estimate between repeated identical frames of a static phantom (a tissue-like test object),
   per frame, and how it falls with the number of frames averaged, up to 30,000. If it stops
   falling as $`\sqrt{N}`$, the level at which it stops is the floor that matters, and it is not
   thermal.

5. **The backscatter coefficient of the phantom** at 2 MHz in absolute units, so that the
   bench's number can be carried to brain by the ratio of the coefficients. For brain itself at
   2 MHz I found no measurement; one on fresh tissue would remove the third span.

6. **Timing**: the jitter between transmit trigger and sampling clock, common and per channel,
   in picoseconds; and the temperature of the coupling water during the run, to 10 mK.

---

## 11. Reproduce

```sh
# tests (Linux box; 40 tests, about 2 s)
PYTHONPATH=src python -m pytest -q tests/test_budget.py -p no:cacheprovider
# every table of this document
PYTHONPATH=src python -m asterism.metrics.budget
```
