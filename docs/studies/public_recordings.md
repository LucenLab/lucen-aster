# Public recordings: what the files hold, and what is asked of them

Track `recordings`. No real recording had been read by this code. There is no scanner and no
private data: only public sets, none of which holds the nanometre-scale,
[stimulus-locked](../GLOSSARY.md#stimulus-blocks-on-and-off-and-the-lock-in) motion the
[estimator](../GLOSSARY.md#the-estimator) is for. They cannot confirm detection.

They can refute what the simulations assume about real [arrays](../GLOSSARY.md#ultrasound-array):
that a point target's [matrix](../GLOSSARY.md#transmit-receive-matrix) is rank one (a single
pattern, as one point should give), that the measured width is the model's, that entry noise is
white (uncorrelated between entries) and Gaussian, how many directions (independent patterns) a
[speckle](../GLOSSARY.md#speckle) matrix has.

The files were opened in two steps. **Step one** (this section and the plan below, committed
before step two): names, shapes and types only (`python -I data/external/fetch_recordings.py
--inspect`), plus the deposits' own descriptions and loader scripts, which are text. **Step
two**: header values, then samples. Anything decided after step two began is marked
*[after data]* where it appears.

## In plain terms

Until this track, the code in this repository had never read a real recording; this document
reads public recordings made with real ultrasound scanners, of test objects that mimic tissue,
of pork and of the liver of living rats, and makes five checks of what the simulations assume
about real arrays. None of the recordings contains the tiny, stimulus-driven tissue motion the
method is meant to detect, so they cannot show that detection works, only where the
simulations' assumptions are wrong.

The noise behaved as the simulations assume, and a point-like target gave the single clean
pattern a point should, as far as the grainy echo around it let one tell. But the smallest spot
the real arrays could separate was 10-42 % wider than the model of the array predicts, and the
grainy echo of tissue-like material held fewer independent patterns than a simulated volume of
scatterers gives, though four to six times more than the simplified line model the harness
uses. A filter learned from five snapshots of a living rat's liver removed nothing from five
others, because the snapshots were nearly unrelated to one another; the case that matters, a
filter learned from thousands of resting snapshots taken in quick succession, remains untested.

In practice this means the simulations' model of the noise holds up on real arrays, at least
between consecutive snapshots, but the width they give an array is too narrow, so they credit it
with a sharper focus than it has.

---

## The deposits

Three public deposits (published data sets) were used:

| key | deposit | licence | what was fetched |
| --- | --- | --- | --- |
| `stanford_phantoms` | Ali et al., Figshare+ doi:10.25452/figshare.plus.28291988.v1 (440 files, 253 GB) | Apache 2.0 | 9 files, 3.49 GB, and 8 loader scripts |
| `stanford_rats` | Telichko et al., Figshare+ doi:10.25452/figshare.plus.28291985.v1 (366 files, 239 GB) | Apache 2.0 | 2 files, 1.36 GB |
| `espci` | Bureau et al., Zenodo doi:10.5281/zenodo.8159177 (6 files, 35 GB) | CC BY 4.0 | 1 file, 7.00 GB, and a note |

Sizes, MD5 sums (checksums of the files) and URLs are in `data/external/fetch_recordings.py`;
every file fetched matched its published MD5 (the ESPCI file was still arriving when this was
first committed). Nothing is committed but derived numbers.

---

## Step one: what the files hold (names, shapes, types)

**Stanford (Verasonics Vantage 256, MATLAB 7.3 = HDF5).** Each file holds `P`, `RcvData`,
`Receive`, `Resource`, `TW`, `TX`, `Trans`. `RcvData` is a $`1\times1`$ cell of int16, rows ×
128 channels × frames; a firing is a block of rows.

`Receive` is a struct array with one entry per firing and frame (`startSample`, `endSample`,
`framenum`, `acqNum`, `startDepth`, `endDepth`, `samplesPerWave`, `ADCRate`, `decimFactor`,
`demodFrequency`, `sampleMode` of 7 characters, `Apod` of 128, and `aperture` for the two linear
probes). `TX` has one entry per firing of a frame (`Apod` and `Delay` of 128, `waveform`,
`aperture` for the linear probes). `Trans` has `ElementPos` (elements × 5), `frequency`,
`lensCorrection`, `units` (11 characters: "wavelengths"), `name`, and for the curved probe
`radius`. `TW` is one waveform, or two for the linear-probe Hadamard files.

In the keys below, `fsa` marks files fired element by element (one element per firing) and `had`
files with Hadamard-encoded transmits, in which each firing drives many elements at once
according to a code and the element-by-element matrix is recovered by decoding.

| key | probe | `RcvData` (frames, channels, rows) | firings per frame | frames |
| --- | --- | --- | --- | --- |
| `c52v_point_fsa`, `c52v_nolayer_fsa`, `c52v_pork_fsa` | C5-2v, 128 el. | (10, 128, 524288) | 128, 4096 rows each | 10 |
| `c52v_point_had`, `c52v_nolayer_had` | C5-2v | (10, 128, 524288) | 128; `P.txEncodingMatrix` $`128\times128`$ | 10 |
| `l123v_point_fsa` | L12-3v, 192 el. | (10, 128, 3145728) | 384, 8192 rows each | 10 |
| `l123v_point_had` | L12-3v | (2, 128, 3145728) | 768; two waveforms; encoding matrix $`96\times96`$ | 2 |
| `l125_point_fsa` | L12-5 50 mm, 256 el. | (2, 128, 4194304) | 512, 8192 rows each | 2 |
| `l125_point_had` | L12-5 50 mm | (2, 128, 4194304) | 1024; two waveforms; encoding matrix $`128\times128`$ | 2 |
| `rat1_fsa` | L12-3v | (10, 128, 3145728) | 384, 8192 rows each | 10 |
| `rat14_invivo_fsa_fast` | L12-3v | (10, 128, 2359296) | 576, 4096 rows each | 10 |

What this settles, against the list of unknowns in the brief this track started from:

- **Every file holds repeats**: 10 [frames](../GLOSSARY.md#frame-and-block), or 2 for the L12-5
  and the L12-3v Hadamard file. The brief expected single frames. A frame-to-frame difference on
  a still phantom (a test object that mimics tissue) is therefore available as a noise sample
  (E32), and E34 can run on both rat files.

- **"x 2" and "x 3" are receive half-apertures, not repeats**: the linear probes have more
  elements than the 128 channels kept per firing, `TX` and `Receive` carry an `aperture`, and
  the firing count is $`2\times192`$, $`2\times256`$ or $`3\times192`$. The deposit's
  description says the two receive apertures (the groups of elements that receive a firing) sit
  at the two ends of the array; for 192 elements they must overlap by 64. The rat file's
  description says "128 x 3"; its `TX` has $`576 = 192\times3`$ entries.

- The curved probe's Hadamard file has one waveform and 128 firings: no inverted pulse.

From the deposit's scripts (`ProcessDataFSA_*.m`, `ProcessDataHadamard_*.m`), which the loader
(this repository's reader for these files) follows and E31 tests: lengths are in wavelengths of
`Trans.frequency`; the first sample is at `2 startDepth - (TW.peak + 2 lensCorrection)` periods;
firing $`k`$ of a frame is `TX(k)`; an element sits in the channel with its own index modulo
128; the scripts average the overlap of the two receive apertures and, for the curved probe,
average all frames. Still unknown after step one: the sampling mode and rate, the transmit
frequencies as recorded, which targets there are and where.

**ESPCI (Zenodo 8159177).** `Data_information.txt` says each raw file holds `rfr` (the raw
data) and `p` (the acquisition parameters).

*ESPCI, step one* (added when the 7 GB file had arrived with its published MD5, the Stanford
headers already read, and before any ESPCI value was read). `1_PorkChop_on_Phantom.mat` holds:

- `rfr`: single-precision complex, MATLAB shape (832, 1, 1024, 1, 1024): 832 samples, and two
  axes of 1,024 with nothing in the file's names to say which is transmit and which receive.
  The brief expected 834 samples. One frame.

- `p`: a scalar struct of 55 fields, all scalars but `TGC` (11), `RxCenterPiezo_per_ebox`,
  `firstChannel` and `txOrigin` (2 each), among them `tx_freq`, `demodFreq`, `bandwidth`,
  `speedOfSound`, `nbPiezos`, `piezoPitch`, `nbFrames`, `NbEmission`, `sampleSize`,
  `skipSample`, `timeOrigin`, `peakDelay`, `refDelay`, `zOrigin`, `zDepth`, `nb_half_cycles`,
  and six MATLAB enumeration objects (gains, filters) that are not decoded.

- **No element positions, no dead-element list, no transmit list.** The geometry has to be
  built from `nbPiezos` and `piezoPitch` as a square grid; whether the rows are evenly spaced
  cannot be read from the file.

What this fixes for the plan, before its values are read:

- The reader takes the last-but-one MATLAB axis of 1,024 as receive and the last as transmit.
  The two readings are transposes of each other; every number E33 takes from this file (the
  singular values of a matrix on the same elements both ways) is the same for both.

- Geometry: a $`32\times32`$ grid of pitch `piezoPitch`, centred, normals along $`z`$.
  Unverified: the set has no point target to hold it against.

- Time zero (the instant from which echo times are counted): read from `timeOrigin`,
  `peakDelay` and `skipSample` if their values say how; otherwise the first sample is taken at
  the transmit, and that is said. E33 needs it only to place a gate in depth.

- Dead elements: an element whose row and column of the gated matrix both carry under 1 % of
  the median row or column energy.

- E33 on this file uses the sub-array of every fourth element in both directions
  ($`8\times8 = 64`$ elements over the whole aperture, dead ones dropped), under
  [range gates](../GLOSSARY.md#range-gate) centred at 15 mm (expected in the pork) and 45 mm
  (expected in the phantom below it); which medium each gate is in is checked against the image
  afterwards and said. One frame: no noise estimate, so the simulation is noise-free for this
  file. The bandwidth is that of the gated echo.

- E32 and E34 do not use this file (one frame, no encoded transmits).

---

## The plan, with its pass marks, fixed before step two

Each analysis compares a real recording with what the simulation predicts for the same array.
Each judges no claim of the appendix. A failed [mark](../GLOSSARY.md#gate-g1-g2-and-mark) is a
result.

Common definitions. $`f_0`$ is the transmit centre frequency in the file. A **gate about a
point** is `frontend.demodulate_about`: 8 periods of $`f_0`$ long, taper 0.25, centred pair by
pair on the two-way delay to the point. A **range gate** is `frontend.demodulate`: 16 periods
long, taper 0.25, centred on the two-way time of a depth.

Frame 0 unless said otherwise. Where two firings of a frame hold the same pair, the first is
used (every entry then carries one firing's noise).

Singular values $`s_1 \ge s_2 \ge \dots`$; participation ratio
$`\mathrm{PR} = \left(\sum s^2\right)^2 / \sum s^4`$; $`R_{90}`$ = the smallest $`r`$ with
90 % of $`\sum s^2`$ in the first $`r`$. (The singular values measure how strongly a matrix
extends along each of its independent directions; PR counts roughly how many directions share
its energy, and $`R_{90}`$ how many hold 90 % of it.)

### E31: a point target, and the loader's acceptance gate

Files `c52v_point_fsa`, `l123v_point_fsa`, `l125_point_fsa`.

1. *Target.* A coarse delay-and-sum image (each pixel the sum of the echoes, each delayed by its
   travel time to that pixel; 16 transmits, 0.25 mm pixels, the scanner's sound speed) over the
   array's lateral extent and the middle half of the recorded depth range. The target is its
   brightest pixel. If that is not a point (its -6 [dB](../GLOSSARY.md#decibels-db) footprint
   exceeds 2 mm either way), the next local maximum that is; any other choice is marked.

2. *Fit* (`experiments/real_data.py::fit_point`). The group delay of every pair's echo (its
   arrival time, read from the phase step across 7 frequencies over $`f_0(1 \pm 0.2)`$, gate
   about the current model), fitted with position, one time-zero offset and the sound speed;
   pairs under 10 % of the strongest are left out; three passes. The offset is measured against
   the deposit's own convention above.

3. **Mark (delay).** RMS over elements of the residual delay averaged over the other side
   (transmit profile and receive profile together), times $`f_0`$, at most $`1/20`$: a path
   error of $`\lambda/20`$. *Why per element:* a wire (the phantom's point-like target) sits in
   speckle, which moves each pair's group delay at random; the average over the other side is
   what a per-element delay would have to absorb, and is what the model can be wrong by.

   Stated beside it, without a mark: the RMS over pairs, the RMS phase residual at $`f_0`$, the
   same fit with the sound speed held at the scanner's value, the offset and the sound speed
   themselves.

4. **Mark (rank one).** With the fitted position, sound speed and offset: the matrix about the
   target has $`s_2`$ at most 1.5 times the $`s_1`$ of an off-target gate of the same length at
   the same depth. "The" off-target $`s_1`$ is the median over four gates displaced laterally by
   -10, -5, +5 and +10 mm.

5. **Mark (width).** $`p(x) = \lvert \langle E(r_0 + x\,e_x), Y \rangle \rvert`$, $`E`$ the
   model [point response](../GLOSSARY.md#point-spread-function-and-sidelobes)
   (`forward.steering`, recorded positions and normals, $`\lambda = c/f_0`$ with the fitted
   $`c`$) and $`Y`$ the target's matrix; its
   [full width at half maximum](../GLOSSARY.md#two-way-width-w-resolution-cell)
   (`forward.psf._fwhm`, step $`w/200`$) within 10 % of `forward.psf.measure_psf(...).w_2way`
   for the same aperture, focus and wavelength.

6. *The simulation's prediction:* a [scatterer](../GLOSSARY.md#scatterer) at the fitted
   position through `synth.fmc` for the recorded array gives $`s_2/s_1`$ at round-off, no
   residual delay and the model's width. If time zero cannot be reconciled (the offset is not
   one number), the deposit's convention stands and that is said.

Touches: rank one of a point target (E.7), the width (E1), the delay model with one time zero.
Cannot touch: a [displacement](../GLOSSARY.md#displacement); a target behind a skull; anything
at 2 MHz and 40 mm.

### E32: noise

Three noise samples, each a set of matrices under range gates at 40 depths spread evenly over
the middle 80 % of the record (non-overlapping gates):

- **A, frames** *(added at step one: the brief expected single frames)*. `c52v_nolayer_fsa`,
  a still phantom: $`N = (Y_f - Y_g)/\sqrt{2}`$ for the frame pairs (0,1), (2,3), (4,5), (6,7),
  (8,9): 200 matrices.

- **B, reciprocity** (the echo from element $`m`$ to element $`q`$ should equal that from $`q`$
  to $`m`$, up to one factor per element), frame 0 of the same file: the per-element ratio $`r`$
  that minimises
  $`\sum \lvert r_q Y_{mq} - r_m Y_{qm} \rvert^2`$ (smallest eigenvector of a Hermitian
  matrix), then
  $`N_{mq} = (r_q Y_{mq} - r_m Y_{qm}) / \sqrt{\lvert r_q \rvert^2 + \lvert r_m \rvert^2}`$.
  $`N`$ is antisymmetric by construction.

- **C, Hadamard against element by element**: `c52v_nolayer_had` decoded, against
  `c52v_nolayer_fsa` (the same view 25 s later), frames $`(i, i)`$ for $`i = 0, \dots, 4`$:
  $`N = Y_H - a Y_F`$ with one complex $`a`$ per matrix by least squares: 200 matrices.

**Marks**, applied to each sample and reported per sample:

1. **Median receive-to-receive correlation under 0.05**:
   $`\lvert \sum_m N_{mq} \overline{N_{mq'}} \rvert`$ over the root of the two energies, over
   transmits and all matrices of the sample, median over pairs $`q < q'`$. The value
   independence gives ($`\sqrt{\ln 2/n}`$ for $`n`$ pooled rows) is stated beside it.

2. **Excess kurtosis within 0.2** of zero (kurtosis measures how heavy the tails of a
   distribution are; its excess is zero for a Gaussian): real and imaginary parts of the
   entries, each receive channel scaled to unit variance within each gate, pooled.

3. **At most 3 features in 200 matrices at the 14 dB gate**: `estimator.peel` as configured in
   `configs/base.yaml` (the E6 estimator: [gate](../GLOSSARY.md#evidence-map-and-gate) 14 dB,
   the three kinds of [feature](../GLOSSARY.md#feature-primitive), no
   [refit](../GLOSSARY.md#joint-refit)), on the harness `Operator` of the recorded array
   (`operator_from_recording`, a line through 40 mm depth, ROI (region of interest)
   $`\pm 20`$ mm, the modelled [null](../GLOSSARY.md#clutter-null) at 0.18 cycles/mm),
   $`\sigma`$ = RMS modulus of the matrix.

   Not applicable to B: an antisymmetric matrix is orthogonal to every template of a common
   transmit and receive aperture, so the count is zero whatever the noise.

*The simulation's prediction:* 200 white Gaussian matrices through the same operator and
estimator (run beside it); correlation at the independence value; kurtosis 0.

A is the cleanest sample (what a lock-in between blocks would see on a still target). B and C
are the two the brief names; both also hold whatever is not noise (a transmit that is not the
receive transposed; an encoded transmit that is not the sum of its elements; 25 s of drift),
and a failed mark there says which.

Touches: whiteness across receive channels, Gaussianity, the
[false-feature](../GLOSSARY.md#false-feature) rate on real noise. Cannot touch: noise at the
estimator's integration time (30,000 blocks); $`1/f`$ drift beyond a second; noise correlated
between blocks.

### E33: speckle

Real: `c52v_nolayer_fsa` under a range gate at 40 mm depth; `espci_pork` on a sub-array (see
"ESPCI, step one") under range gates in the pork and in the phantom below it.

Simulated, 24 draws: scatterers filling the volume the gate admits
(`experiments/real_data.py::gate_volume`: uniformly over every point with some pair's two-way
delay in the gate widened by $`4\sigma`$ of the pulse; the imaging plane for a line array, the
volume for a two-dimensional one; 50,000 scatterers, 100,000 in a volume), traces by `synth.fmc`
for the recorded element positions and normals, a Gaussian pulse at $`f_0`$ with the -6 dB
bandwidth of the recording's own gated echo, the same gate through `frontend.demodulate`, and
white noise at the entry SNR (signal-to-noise ratio of a matrix entry) of sample A of E32 where
the recording has frames (none otherwise, and that is said).

**Mark.** PR and $`R_{90}`$ of the real matrix each within 20 % of the mean over the 24 draws.
Stated beside it: the range of the draws; the same without the noise; the harness's line model
(scatterers on the focal line only); the gate about a point at the same depth.

Touches: how many directions a speckle matrix has, and so how many a
[clutter](../GLOSSARY.md#clutter) carried by speckle can have; the element directivity the
simulation assumes ($`\cos\theta`$). Cannot touch: whether clutter displacement is smooth;
anything through bone.

### E34: a null learned from repeated resting frames

Files `rat1_fsa`, `rat14_invivo_fsa_fast` (10 frames each, animals alive; repeats exist).
Matrix per frame under a range gate at 12 mm depth (8 and 16 mm reported). Learn on frames
0, 2, 4, 6, 8: the deviations from their mean, as vectors, span at most four directions; the
null is all four. Test on frames 1, 3, 5, 7, 9: rejection $`R`$ = $`20\log_{10}`$ of the norm
of their deviations from the training mean over the norm after the null, pooled.

The frame SNR limit:

```math
L = 20\log_{10}\frac{\lVert D_{\mathrm{test}} \rVert}{\sigma\sqrt{5MQ\,(1 + 1/5)}},
```

the rejection of a null that leaves only the noise of the test frame and of the training mean;
$`\sigma`$ from the pairs a frame measured twice (the overlap of the receive apertures), as mean
$`\lvert Y_a - Y_b \rvert^2/2`$; if there is no overlap, from second differences across frames,
as an upper bound.

**Mark.** $`L - R`$ at most 6 dB.

Stated beside it: $`R`$ for 1 to 4 directions; first five against last five frames; the
correlation of each frame's matrix with the first. *The simulation's prediction:* clutter of
a few directions on scatterers that stay put is removed to the limit (E12: 87 dB from 42
fields).

Touches: assumption 6 of `docs/ASSUMPTIONS.md` (a null learned from resting blocks) and what
it presupposes (assumption 2: clutter that changes on scatterers that do not). Cannot touch:
a null learned from thousands of blocks; stimulus-locked clutter; brain.

### E35: how fast one per-element screen fails across the field (descriptive, no mark)

`c52v_pork_fsa` (ATS 549 phantom under 10-15 mm of pork), and a head-phantom file only if
fetched. Targets: local maxima of the coarse image within 12 dB of the brightest. The
[screen](../GLOSSARY.md#skull-screen-per-element-gain) is fitted at the brightest (leading
singular vectors of its matrix over the model's steering vectors) and applied at every other;
$`\varepsilon`$ = the relative misfit of the screened point model, free amplitude and position,
against the distance from the reference; beside it $`\varepsilon`$ with no screen and with the
target's own.

Targets 1 cm apart cannot resolve the 0.26 mm the wave simulation found (E13); they bound
$`\varepsilon`$ at 1 cm from below. First to be cut.

---

## Step two: what the files hold, what was run, and what came out

Everything in this section was read after the plan above was committed. Numbers are from
[development runs](../GLOSSARY.md#development-run) on the Linux box
(`--root ~/work/recordings/out`, the hashes in each table) with the code of commit `9f87c43`;
the official runs are the lead's, with the commands at the end. A mark that is not met is a
result; no mark of the plan was moved.

### Values in the headers

| key | probe | $`f_0`$ (MHz, `TW`) | $`f_s`$ (MHz) | elements | firings / frame | frames | samples, first at | record ends |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `c52v_*` (5 files) | C5-2v, convex, radius 49.6 mm, 60 mm wide | 4.032 | 15.625 | 128 | 128 | 10 | 2432, 0.58 µs | 156 µs |
| `l123v_point_fsa` | L12-3v, 38.2 mm | 5.952 | 25.0 | 192 | 384 (receive 1-128, 65-192) | 10 | 2560, -1.17 µs | 101 µs |
| `l125_point_fsa` | L12-5 50 mm, 49.8 mm | 7.353 | 31.25 | 256 | 512 (receive 1-128, 129-256) | 2 | 2944, -2.82 µs | 91 µs |
| `rat1_fsa` | L12-3v | 7.812 | 31.25 | 192 | 384, each transmit twice in a row | 10 | 2560, -1.25 µs | 81 µs |
| `rat14_invivo_fsa_fast` | L12-3v | 7.812 | 31.25 | 192 | 576: all 192 transmits, three times over | 10 | 2176, -1.25 µs | 68 µs |
| `espci_pork` | $`32\times32`$, pitch 0.5 mm | 3.0 | 6.0 complex | 1024 | 1024 | 1 | 832, 5.67 µs | 144 µs |

- Every header gives the scanner's 1540 m/s. The ATS 549 phantom's 1450 m/s is the deposit's
  description, not a header value.

- $`f_s`$, the sampling rate, is `ADCRate / decimFactor` and agrees with
  `samplesPerWave x Trans.frequency`. The time of the first sample is the deposit's convention
  (step one) and has not been changed.

- **The two rat files measure the overlap of their receive apertures differently.** `rat1_fsa`
  fires each transmit twice, back to back, so a pair measured twice is measured one pulse
  interval apart. `rat14_invivo_fsa_fast` fires all 192 transmits on one receive aperture, then
  all 192 on the next and again on the third, so its pairs measured twice are 192 firings
  apart, in a breathing animal. This matters for E34.

- *ESPCI [after data].* The reader assumes, and says so: complex samples at 2 × `demodFreq` =
  6.0 MHz, mixed down by `demodFreq`; the first sample `skipSample` sampling periods after the
  transmit; the last-but-one axis of 1,024 is receive.

  Its geometry puts an unconnected row after every eighth (four panels of $`8\times32`$). This
  came from the data: the coherence of speckle between neighbouring rows is 0.09, 0.07 and 0.05
  on either side of rows 8, 16 and 24. Across those rows it falls to 0.04, 0.03 and 0.02, which
  is the value for rows two apart; between columns there is no such step. No element of the
  $`8\times8`$ sub-array of E33 was dead by the plan's 1 % rule.

### Choices made after data (each is also marked where it is made)

- E31: the image and the fits start from 1450 m/s, the deposit's speed for the phantom. At the
  scanner's 1540 m/s the wires are out of focus and the brightest maxima are not wires.

- E31: the delays are read from sums over the aperture (`experiments/point_fit.py`), not pair by
  pair. Trace by trace, a wire is no brighter than the speckle that arrives with it, so a fit
  to each pair's delay is a fit to noise; `tests/test_recording.py` holds the new fit to that
  regime.

- E31: one sound speed and one offset come from up to six wires at several depths
  (`point_target.reconcile`), since a single wire cannot tell an offset from a speed. The speed
  is left as started when fewer than three wires are found, when they span under a fifth of
  their two-way time, or when a step puts a wire out of focus. The last two guards were added
  after the L12-5 wires (26-33 µs) pulled the speed to 1415 and then 1544 m/s while their
  coherence fell tenfold.

- E32: gates of 12 periods, not 16, because 40 gates of 16 periods do not fit side by side in
  the middle 80 % of a 156 µs record (decided when the headers were read, before any sample).

- E33: the C5-2v simulation uses E31's speed for the same phantom, 1448 m/s. The ESPCI file has
  one frame, so its noise is read from a gate at 100 mm, where the record is flat with depth. A
  10 mm gate was added because the planned 15 mm gate holds the brightest layer of the record
  and the 45 mm gate lies on that floor. The simulated volume stops at the probe's face (a
  convex probe's end elements would otherwise be given scatterers beside the probe).

- E35: an image maximum whose fit has coherence under 0.1 is not taken as a wire.

### E31: a point target (run `daf666944792`; marks met 4 of 9)

The brightest point-like maximum of each probe's image is a wire 33-37 dB over the image's
median (24 dB on the L12-5). Six wires per probe answer the time-zero question.

| probe | the wire ($`x, z`$ mm) | coherence | delay, periods (mark $`\le 0.05`$) | rank one, $`s_2`$ / off-target $`s_1`$ ($`\le 1.5`$) | $`\text{width}/\text{model} - 1`$ (within 0.10) |
| --- | --- | --- | --- | --- | --- |
| C5-2v | 6.6, 67.0 | 0.35 | **0.084, not met** (speckle floor 0.072) | 0.67, met | **+0.42, not met** (leading term alone +0.47) |
| L12-3v | -12.4, 20.3 | 0.56 | 0.020, met (floor 0.029) | 0.53, met | **+0.104, not met** (+0.086) |
| L12-5 | -17.1, 19.4 | 0.09 | **0.180, not met** (floor 0.109) | 0.99, met | **+0.34, not met** (+0.23) |
| simulated, each probe | the fitted position | 1.0 | $`\le 2.4\times10^{-7}`$ | $`s_2/s_1 \le 2\times10^{-8}`$ | $`\le 2\times10^{-6}`$ |

- **Rank one is met on all three probes, but only down to the speckle.** The matrix gated about
  a wire is far from rank one: $`s_2/s_1`$ is 0.58, 0.23 and 0.84. What the mark asked, and
  what was met, is that $`s_2`$ is no larger than what an off-target gate's speckle gives.

- **The delay mark is ill-posed on the C5-2v and the L12-5, and the number is reported
  anyway.** The speckle floor is what the statistic reads with an exact delay model: the
  speckle of four off-target gates put on each element's summed echo. It is already above
  $`1/20`$ of a period on those two probes, so no model could meet the mark on those wires.

  The excess over the floor, $`\sqrt{0.084^2 - 0.072^2} = 0.043`$ and
  $`\sqrt{0.180^2 - 0.109^2} = 0.14`$ periods, is a derived bound on model error, not a
  measurement. Over the elements that carry half of the echo or more, the RMS is 0.038, 0.015
  and 0.057 periods. On the L12-3v the delay model with one time zero holds to 0.020 periods
  ($`\lambda/50`$).

- **The width mark fails on all three probes.** The measured two-way width is 10-42 % wider
  than `measure_psf` gives for the recorded aperture (689 against 485 µm on the C5-2v at
  [NA](../GLOSSARY.md#numerical-aperture-na) 0.41). It is still 9-47 % wider when only the
  matrix's leading term is used, so the speckle is not the cause.

  Only 94 and 95 of the C5-2v's 128 elements carry a tenth of the strongest summed echo. The
  real aperture is used less than the model's point elements with their $`\cos\theta`$
  obliquity say (directivity, attenuation of the oblique paths). The analysis shows the effect;
  it does not say which cause it is.

- **Time zero and speed.** Six wires give 1448.1 m/s on the C5-2v (two-way times 82-119 µs)
  and 1448.2 m/s on the L12-3v (28-41 µs); the deposit gives 1450. The L12-5's wires span only
  26-33 µs; the first step (to 1421 m/s) put a wire out of focus, so its speed stays at 1450.
  Offsets against the deposit's convention:

  - C5-2v: +0.57 µs (2.3 periods), scatter over wires 0.24 µs (0.96 periods);
  - L12-3v: -0.64 µs (-3.8 periods), scatter 0.03 µs (0.18 periods);
  - L12-5: +0.30 µs, scatter 0.17 µs (1.2 periods).

  Only the L12-3v's offset is one number at that level. On the other two, by the plan's rule,
  the deposit's convention stands, with the fitted offset reported beside it. No mark depends
  on the offset, because each element's phase is taken against the whole sum.

Touched: rank one of a point target, down to the speckle (holds); the delay model with one
time zero and one speed (holds to $`\lambda/50`$ on the L12-3v; beyond the speckle's reach to
test on the C5-2v and the L12-5); the width the harness gives an aperture (10-42 % too
narrow on real arrays). Could not touch: a displacement; a target behind bone; 2 MHz at
40 mm (the probes run at 4.0-7.4 MHz and the wires lie at 19-87 mm); whether the offset is
one number on a probe whose wires are dimmer than its speckle.

### E32: noise (run `7013fa2203cb`; marks met 6 of 8)

C5-2v on the phantom with no layer, 40 gates of 12 periods over 16-140 µs. The entry SNR,
signal over frame-difference noise, is 4.5 dB at the median gate (-15 to +25 dB).

| sample | matrices | correlation (mark $`< 0.05`$; independence value) | excess kurtosis (within 0.2) | features at 14 dB (at most 3) |
| --- | --- | --- | --- | --- |
| A, frame differences | 200 | 0.0054, met (0.0052) | 0.120, met | 0 in 200, met (largest noise peak 12.4 dB) |
| B, reciprocity residual | 40 | 0.0117, met (0.0116) | 0.114, met | not asked (antisymmetric) |
| C, Hadamard against element by element | 200 | 0.0074, met (0.0052) | **1.61, not met** | **100 in 48 of 200, not met** (peaks to 16.9 dB) |
| simulated white Gaussian | 200 | 0.0052 (0.0052) | -0.004 | 0 in 200 (largest 10.5 dB) |

- **The noise of a real array is white across receive channels and close to Gaussian** (A: the
  correlation at the value independence gives, kurtosis 0.12, no feature in 200 matrices).
  The estimator's noise peaks run about 2 dB higher than white noise's: a 99th percentile (p99)
  of 11.8 against 9.9 dB.

- **The medium and the array are reciprocal to within the noise.** After one complex ratio per
  element, $`Y`$ minus its transpose has the power of the frame-difference noise (-0.1 dB at
  the median gate, -2.3 to +1.4 dB).

- **C is not a noise sample, and its two failed marks say what it holds.** The decoded
  Hadamard matrix is the element-by-element one times 0.61 on average (0.03 to 0.87 by gate),
  correlated at a median of 0.85 (0.16 to 0.99). Its own frame-to-frame noise is 5.5 dB over
  what a linear code of 128 firings gives (-15.6 against -21.1 dB re one firing). Either an
  encoded transmit is not the sum of its elements' transmits, or the view changed in the 25 s
  between the two files; this run cannot say which. The estimator finds that difference as
  features.

Touched: whiteness across receive channels, Gaussianity, and the estimator's false-feature
rate, on real noise one frame interval apart (all three hold); reciprocity (holds); whether a
Hadamard-encoded acquisition decodes to the element-by-element one (it does not, to 0.61 in
amplitude and 0.85 in correlation). Could not touch: noise at the estimator's integration time
(30,000 blocks); drift over seconds; noise correlated between blocks.

In practice this means that the white Gaussian noise the simulations draw matches a real
array's noise between consecutive frames; whether it still does over a whole acquisition is
untested.

### E33: speckle (run `fac5eac7e81e`; marks met 6 of 8)

| case | gate | entry SNR | PR real / simulated mean (range), ratio | $`R_{90}`$ real / simulated, ratio | line model PR, $`R_{90}`$ |
| --- | --- | --- | --- | --- | --- |
| C5-2v, no layer, 40 mm | 50.0-53.9 µs | 6.3 dB | **47.0 / 61.8 (60.6-63.1), 0.76, not met** | 62 / 64.8, 0.96, met | 12.2, 15.6 |
| ESPCI $`8\times8`$, 15 mm (pork) | 16.8-22.2 µs | 28.2 dB | **20.5 / 31.8 (30.6-32.7), 0.64, not met** | 28 / 33.1, 0.85, met | 4.8, 5.7 |
| ESPCI $`8\times8`$, 45 mm | 55.8-61.1 µs | **-8.3 dB** | 30.8 / 31.9, 0.96, met | 33 / 33.0, 1.00, met | 4.2, 4.9 |
| ESPCI $`8\times8`$, 10 mm *[after data]* | 10.3-15.7 µs | 21.7 dB | 26.8 / 31.4, 0.86, met | 30 / 33.0, 0.91, met | 4.8, 5.9 |

- **Real speckle fills fewer directions than a volume of point scatterers, and many more than
  the harness's line model.** The participation ratio falls short of the simulation by 24 %
  on the C5-2v and by 36 % and 14 % in the pork. The 90 %-energy rank is within 4-15 %. The
  line model (scatterers on the focal line only) gives 4-6 times fewer directions than the
  real matrices. Frames 1-3 of the C5-2v give PR 47.1-48.3, so the number is stable.

- **The 45 mm ESPCI gate does not test speckle.** At -8.3 dB SNR it is mostly noise, real and
  simulated alike. A $`64\times64`$ noise matrix has a PR near 32, and both sides sit there: the
  marks are met, but not by speckle.

- *A likely cause, derived and not tested.* The C5-2v's gated echo is centred at 3.03 MHz, not
  at the transmit's 4.03 MHz. The plan's simulation puts its pulse at $`f_0`$. The number of
  directions across a line array scales with frequency, and $`3.03/4.03 = 0.75`$ is close to
  the measured ratio, 0.76.

  In the pork the echo sits at 2.9 MHz of 3.0, so frequency does not explain the 0.64 there. A
  run with the pulse at the echo's measured centre would test this; it was not made, because
  the plan fixed the pulse at $`f_0`$.

Touched: how many directions a real speckle matrix has against the harness's model, and so how
many a clutter carried by speckle can have (fewer than a volume model gives, by up to a third;
4-6 times more than the line model); the $`\cos\theta`$ obliquity element model, only through
that count. Could not touch: whether clutter displacement is smooth; anything through bone; the
2 MHz [operating point](../GLOSSARY.md#operating-point).

### E34: a null learned from resting frames (run `a204a1f06a7d`; marks met 1 of 2, and that one vacuously)

Rat liver in vivo on the L12-3v, range gate at 12 mm (8 and 16 mm beside it). The null is
learned on frames 0, 2, 4, 6, 8 (four directions) and tested on 1, 3, 5, 7, 9.

| file | rejection $`R`$ | frame SNR limit $`L`$ | $`L - R`$ (mark $`\le 6`$ dB) | correlation of frames 1-9 with frame 0 |
| --- | --- | --- | --- | --- |
| `rat1_fsa` | 0.17 dB | 9.7 dB | **9.5 dB, not met** | 0.03-0.22 |
| `rat14_invivo_fsa_fast` | 0.13 dB | -0.55 dB | -0.7 dB, met, **but the mark is ill-posed here** | 0.01-0.23 |

- **A null learned on five frames removes nothing from the other five.** The rejection is 0.06,
  0.11, 0.16 and 0.17 dB for one to four learned directions on `rat1_fsa`. At every depth and
  in both files it is 0.0-0.25 dB for interleaved frames and 0.4-0.7 dB for the first five
  against the last five. Across frames the matrices are nearly uncorrelated.

  A test frame's deviation from the training mean is as large as the matrix itself (+0.8 dB),
  and the training deviations' singular values are flat (1, 0.81, 0.72, 0.63). There are no
  few directions of variation to learn. The frame interval is not read from these files, but
  frames that decorrelate this far apart are not resting blocks in the sense of assumption 6.

- **Why `rat14_invivo_fsa_fast` passes, and why the pass means nothing.** Its pairs measured
  twice are 192 firings apart in a breathing animal (see the headers above), not one pulse
  interval. Their difference, which the plan takes for one firing's noise, is as large as the
  matrix: the entry SNR it implies is undefined, and $`L`$ comes out at -0.55 dB, under 0. A
  "limit" under 0 dB is met by any null.

  The plan's fallback, second differences across frames, is an upper bound that is as large
  again (17.6 against 19.7 for the twice-measured pairs, in the file's units). On `rat1_fsa`,
  whose pairs are measured back to back, the noise is 9.0 dB under the signal at 12 mm, and the
  limit stands.

Touched: assumption 6 of `docs/ASSUMPTIONS.md` on real tissue, as far as ten frames allow.
Learned on frames that decorrelate between acquisitions, it removes nothing, which the
assumption does not claim to survive. Could not touch: a null learned from thousands of blocks
at the block rate, the case the assumption is about; assumption 2 (clutter that changes on
scatterers that stay put), since these scatterers do not stay put between frames;
stimulus-locked clutter; brain.

In practice this means these files can neither support nor refute a null learned from resting
blocks: the case the assumption is about, thousands of blocks at the block rate, is still
untested.

### E35: one screen across the field (run `8ca211698811`; descriptive, no mark)

- **Under the pork layer (`c52v_pork_fsa`) the image offers no wire.** The eight brightest
  point-like maxima at 31-40 mm all fit with coherence 0.003-0.081. That is speckle: the
  no-layer wires fit at 0.13-0.38. Not one screen was measured under the layer, so nothing
  was compared there. That a 10-15 mm pork layer leaves no wire in focus at 1450 m/s is the
  only finding under the layer.

- **With no layer (`c52v_point_fsa`), the floor of the measurement.** There are eight wires at
  52-86 mm and 26 pairs with at least 40 elements in common. The per-element phase each wire
  sees, with its own position and time zero taken out, has an RMS of 0.20-0.45 rad (one wire:
  1.05 rad, at coherence 0.13). Two wires' phases differ by a median of 0.23 rad over the pairs
  (0.04 periods), 3.8 to 41.5 mm apart, with no trend with separation.

  The pairs with differences over 1 rad all hold the incoherent wire. This is what speckle and
  the model's misfit leave when there is no screen to find. A screen under a layer would have
  to differ between wires by more than this before E35 could see it.

Touched: nothing under the layer; the floor of the method with no layer (0.23 rad between
wires a centimetre or more apart). Could not touch: the 0.26 mm scale over which E13 found one
screen to hold; a skull.

### The official runs

The configs name the data folder through `recordings.data_dir`, set to the box's
`/home/ubuntu/work/recordings/data` (the files sit under its `external/recordings/`). On
another machine, set it to the folder `fetch_recordings.py --dest` wrote to. From the lead's
checkout on the box, one process each except E33 (24 draws per case through the sweep driver):

```sh
cd ~/lucen-aster
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
.venv/bin/python experiments/run.py configs/experiments/E31_point_target.yaml
.venv/bin/python experiments/run.py configs/experiments/E32_noise.yaml
.venv/bin/python experiments/run.py configs/experiments/E33_speckle.yaml --workers 6
.venv/bin/python experiments/run.py configs/experiments/E34_learned_null.yaml
.venv/bin/python experiments/run.py configs/experiments/E35_screen_field.yaml
```

The development runs took 5.9 min (E31), 21 s (E32), 17 min with 5 workers (E33), 9 s (E34)
and 52 s (E35) on the shared box. With the final code the full test suite there gives 537
passed, 10 skipped, 3 xfailed.
