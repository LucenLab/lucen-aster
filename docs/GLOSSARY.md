# Glossary

Plain-language definitions of the terms these documents use, grouped by topic. Where a number
helps, it is the value at the patch operating point (2 MHz, 128 elements, focus 40 mm deep)
unless stated.

## The idea in one paragraph

When part of the brain becomes active, the tissue there moves by a few nanometres, a few
millionths of a millimetre. Aster proposes to detect that movement with ultrasound, through the
skull, and to map where it happens in finer detail than the width of the ultrasound beam itself.
The claims are set out in Appendix C. The Lucen ASTER repo is a simulation harness that tests those claims
under controlled conditions in which the truth is known.

---

## The instrument

### Ultrasound array

A row (or a shell) of small transducers, called elements, each of which can send a pulse of sound
and record the echoes. The patch uses 128 elements over 25 mm; a helmet spreads its elements over
a much wider arc around the head.

### Operating point

A set of frequency, aperture and depth for which the appendix makes its claims: the **patch**
(2 MHz, numerical aperture 0.30, focus 40 mm deep) and three **helmets** (2 MHz and 3 MHz at
numerical aperture 0.85, and 1 MHz at 0.90, focused deeper).

### Numerical aperture (NA)

How wide the array looks from the point it focuses on. A wider aperture gives a narrower beam and
therefore finer resolution.

### Frequency and wavelength

At 2 MHz the wavelength $`\lambda`$ in soft tissue is about 0.77 mm. A higher frequency gives finer
resolution but loses more signal in bone.

### Transmit-receive matrix

One element fires and every element records the echo; this is repeated for every element
("full-matrix capture"). Each recorded echo is reduced to one complex number, its amplitude and
phase at the transmit frequency, giving a matrix with one row per transmitting element and one
column per receiving element. Everything the estimator does works on this matrix.

### Frame and block

A frame is one transmit-receive matrix. Frames are grouped into blocks of 20 ms; a ten-minute
acquisition has 30,000 blocks.

### Range gate

A window in time on each echo, which selects the depth range the matrix describes.

### Focal plane

The depth the estimator models: 40 mm at the patch. A source that sits off this plane is described
less well (FINDINGS §9.1).

### Two-way width w (resolution cell)

The width of the smallest spot the ultrasound can separate at the focus: the full width at half
maximum of the combined transmit and receive response. It is 1.08 mm at the patch and 0.29-0.85 mm
at the helmets. Two sources closer than about $`w`$ blur into one. Aster's claims concern detail
much finer than $`w`$, found by modelling rather than by seeing it directly.

### Point-spread function and sidelobes

How a single point source appears in the data: a central peak $`w`$ wide, with weaker side peaks
(sidelobes). The sidelobe level (−30.5 dB at the patch) says how far a strong source can mask
weak ones nearby.

### Paraxial formula

A textbook approximation of the beam width that holds for narrow beams. The appendix used it; it
gives a width 1.7-1.9 times narrower than the measured one.

---

## The signal

### Displacement

How far tissue moves, here in nanometres (nm). A published rat study measured a median of 6.7 nm
(in its text) or 8.03 nm (in its table) when the whiskers were stimulated; the appendix assumes
12 nm.

### Phase

Tissue that moves by $`u`$ along the beam changes the phase of its echo by $`4\pi u/\lambda`$. At 2 MHz,
12 nm is a phase change of $`2\times10^{-4}`$ radians: this is the quantity the instrument actually
measures.

### Stimulus, blocks on and off, and the lock-in

A stimulus (for example, deflecting a whisker) is switched on in some blocks and off in others. The
analysis subtracts the average of the off blocks from the average of the on blocks. Anything not in
step with the stimulus cancels, and random noise shrinks with the square root of the number of
blocks.

### Decibels (dB)

All ratios here are amplitude ratios in decibels, $`20\log_{10}(\text{ratio})`$: +6 dB is twice the
amplitude, +20 dB ten times, +48.3 dB about 260 times. Using $`10\log_{10}`$ by mistake would halve
every count of levels.

### Signal-to-noise ratio (SNR) and aggregate SNR ρ

How far a signal stands above the noise. The **aggregate SNR** is that of the coarsest feature
(level 0) after averaging the whole acquisition. The appendix's 48.3 dB is 12 nm against an 8 nm
noise floor per block, over 30,000 blocks.

### Noise per block

The random error of one block's reading of the displacement. The appendix assumes 8 nm; a paper
budget from published hardware numbers estimates the electronic noise alone at about 62 nm through
2.5 mm of skull (studies/noise_budget.md).

---

## Tissue, skull and motion

### Scatterer

A small irregularity in tissue that reflects a little sound. Tissue contains many of them per
resolution cell.

### Speckle

The grainy, random-looking echo pattern that many scatterers produce together. Real tissue gives
speckle; the harness first modelled tissue as a **uniform sheet** that reflects evenly, which turns
out to matter a great deal (FINDINGS §5.2).

### Clutter

Every motion of the tissue that is not the signal: pulsation, breathing, slow drift. The appendix
puts it at 8 nm per block; in the raw matrix it is about 2,500 times stronger than the faintest
signal the method must find. Removing it is the estimator's hardest job.

### Coherence time

How long the clutter keeps the same shape before it changes. Clutter that is new every block
averages away; clutter that persists for seconds does not.

### Physiological motion

The movement of the brain with the heartbeat and with breathing: micrometres, a thousand times the
signal. The sizes used here (5 µm with the heart, 10 µm with breathing) are assumptions.

### Skull screen (per-element gain)

The simplest model of what the skull does: each element's signal is delayed and weakened by its own
fixed amount, one complex number per element. It holds for a uniform plate of bone; it fails when
the bone's effect changes across the region being mapped (FINDINGS §7.3).

### Aberration and insertion loss

Aberration is the distortion of the wave by the bone's uneven thickness and speed of sound;
insertion loss is the signal the bone absorbs and reflects. Both grow with the skull's thickness.

---

## The estimator

### Feature (primitive)

Something the estimator reports at a position: a **centroid** (a point-like source), an **edge** (a
boundary), a **blob** (a small region), or, under the tissue reading, a **patch** of tissue displaced
by a height.

### Ladder, level and depth

The appendix pictures activity as a hierarchy. Level 0 is the coarsest feature, about one resolution
cell; level $`\ell`$ is finer, $`w/2^{\ell}`$ across, and weaker by a factor $`\gamma`$ per level. A test
scene with one feature per level is a **ladder**; the **depth** is how many levels the estimator
finds. Six levels at the patch reach $`1084/2^{6} \approx 17`$ µm.

### Contrast decay per level γ

How much weaker each finer level is. The appendix assumes $`\gamma = 0.5`$. Nobody has measured it,
and every quoted floor depends on it.

### Octave rate (dB per level)

How much more SNR each extra level of depth costs. The appendix's formula gives 12.04 dB at
$`\gamma = 0.5`$; the harness measures 6.02 dB for point-like features and 8.6 dB for patches of tissue.

### Discovery floor

The finest scale the recursion reaches: $`w/2^{\text{depth}}`$. The appendix quotes 41 µm at the patch
and 4.1-11.7 µm at the helmets.

### Evidence map and gate

The evidence map scores, at every position, how strongly the data look like a feature there. The
**gate** is the threshold a feature must clear to be accepted: 14 dB, five times the noise.

### Peel (greedy peel)

The estimator's basic loop: find the strongest feature, fit its position and strength, subtract it,
repeat until nothing clears the gate. "Greedy" because each feature is fitted once and never revised.

### Joint refit

After each peel, refit all the features found so far together. It removes the errors one feature's
leftovers cause in the next, and with them most false features.

### Clutter null

A filter that removes every pattern the clutter can take, before features are sought. How the null
is built decides most outcomes:

- **modelled**: from a mathematical description of smooth clutter (21 patterns in one dimension);
  what the appendix describes;
- **learned**: from the recording itself, using the blocks with the stimulus off;
- **carrier**: from the tissue's own echo at rest;
- **known scatterers**: built with knowledge of the true tissue, impossible in practice; the upper
  bound.

### Leak and leak projection

The **leak** is the clutter that slips through the null because the estimator's picture of the
array is slightly wrong. The **leak projection** adds the leak's own directions, found in the data,
to the null.

### Calibration, pilots and the calibration error

Calibration estimates each element's gain through the skull. A **pilot** is a known displacement
made on purpose, by pushing the tissue with focused ultrasound (acoustic radiation force, ARFI),
whose echo calibrates the array. $`\varepsilon_{\mathrm{cal}}`$ is the relative error left in the
gains; the appendix requires $`1.9\times10^{-3}`$ (0.19 %).

### Self-calibration

Solving the gain errors from the clutter itself, which is thousands of times stronger than the
signal and therefore a good calibration source.

### Validation: held-out, bootstrap, remount

Three tests a feature must pass to be kept: it predicts receive channels left out of the fit
(**held-out**); it reappears when the noise is redrawn (**bootstrap**); and it is found again after the
array is taken off and put back (**remount**).

### False feature

A feature the estimator reports that is not in the scene: further than a tenth of a resolution cell
from every true feature.

### Cramér-Rao bound (CRB)

The best precision any unbiased estimate can reach given the noise. An estimator that "attains its
bound" is as precise as the data allow.

### Bias

A systematic error: the average of many estimates sits away from the truth.

---

## The harness

### Run, configuration and hash

An experiment is a configuration file (`configs/experiments/*.yaml`). Running it writes a folder
`results/<hash>/`, where the hash is computed from the configuration. A folder is never overwritten,
so every number can be traced to the exact settings that produced it.

### Seed and cell

A seed fixes the random draws of one simulated recording. A cell is one combination of the swept
settings; it is usually run over 16-24 seeds.

### Reading: as written and the tissue reading

Two interpretations of the appendix. _As written_: a feature's 12 nm is a source strength and the
clutter a smooth field, which is what the harness first modelled. _The tissue reading_
(ASSUMPTIONS.md): a feature is a patch of tissue displaced by a height, the clutter rides on the
tissue's speckle, and the null is learned from the recording.

### Gate (G1, G2) and mark

Pass conditions written into an experiment before it runs. A gate decides how a line of work goes
on (G1 for the learned null, G2 for the tissue template); a mark is a pass condition for a protocol
or the blind rehearsal. A failed gate or mark is a result, not a reason to retune.

### Claim ledger and verdicts

The table that resolves every quantitative claim of the appendix to the run that judges it:
**supported**, **refuted**, or **unsupported** (no run, or a claim that depends on $`\gamma`$, which is
unmeasured).

### Scorecard (S0)

A fixed bundle of fifteen cases rerun after every change to the estimator, to show that nothing
moved unintentionally.

### Superseded run

A run that a later run replaces, for a stated reason. It stays on disk and is listed in
`results/SUPERSEDED.yaml`; nothing quotes it.

### Development run

A run made while a piece of work was being built, outside the registry. Its numbers are reported as
such until an official run repeats them.

### Blind rehearsal (P08)

A test of the whole pipeline on simulated recordings written by code the estimator's authors never
saw, with the answers sealed before the analysis ran (FINDINGS §11).
