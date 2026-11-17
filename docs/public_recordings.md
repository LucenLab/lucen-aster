# Public recordings: what the files hold, and what is asked of them

Track `recordings`. No real recording had been read by this code. There is no scanner and no
private data: only public sets, none of which holds the nanometre-scale, stimulus-locked
motion the estimator is for. They cannot confirm detection. They can refute what the
simulations assume about real arrays: that a point target's matrix is rank one, that the
measured width is the model's, that entry noise is white and Gaussian, how many directions a
speckle matrix has.

The files were opened in two steps. **Step one** (this section and the plan below, committed
before step two): names, shapes and types only (`python -I data/external/fetch_recordings.py
--inspect`), plus the deposits' own descriptions and loader scripts, which are text. **Step
two**: header values, then samples. Anything decided after step two began is marked
*[after data]* where it appears.

## The deposits

| key | deposit | licence | what was fetched |
| --- | --- | --- | --- |
| `stanford_phantoms` | Ali et al., Figshare+ doi:10.25452/figshare.plus.28291988.v1 (440 files, 253 GB) | Apache 2.0 | 9 files, 3.49 GB, and 8 loader scripts |
| `stanford_rats` | Telichko et al., Figshare+ doi:10.25452/figshare.plus.28291985.v1 (366 files, 239 GB) | Apache 2.0 | 2 files, 1.36 GB |
| `espci` | Bureau et al., Zenodo doi:10.5281/zenodo.8159177 (6 files, 35 GB) | CC BY 4.0 | 1 file, 7.00 GB, and a note |

Sizes, MD5 sums and URLs are in `data/external/fetch_recordings.py`; every file fetched matched
its published MD5 (the ESPCI file was still arriving when this was first committed). Nothing is committed but derived numbers.

## Step one: what the files hold (names, shapes, types)

**Stanford (Verasonics Vantage 256, MATLAB 7.3 = HDF5).** Each file holds `P`, `RcvData`,
`Receive`, `Resource`, `TW`, `TX`, `Trans`. `RcvData` is a 1 x 1 cell of int16, rows x 128
channels x frames; a firing is a block of rows. `Receive` is a struct array with one entry per
firing and frame (`startSample`, `endSample`, `framenum`, `acqNum`, `startDepth`, `endDepth`,
`samplesPerWave`, `ADCRate`, `decimFactor`, `demodFrequency`, `sampleMode` of 7 characters,
`Apod` of 128, and `aperture` for the two linear probes). `TX` has one entry per firing of a
frame (`Apod` and `Delay` of 128, `waveform`, `aperture` for the linear probes). `Trans` has
`ElementPos` (elements x 5), `frequency`, `lensCorrection`, `units` (11 characters:
"wavelengths"), `name`, and for the curved probe `radius`. `TW` is one waveform, or two for the
linear-probe Hadamard files.

| key | probe | `RcvData` (frames, channels, rows) | firings per frame | frames |
| --- | --- | --- | --- | --- |
| `c52v_point_fsa`, `c52v_nolayer_fsa`, `c52v_pork_fsa` | C5-2v, 128 el. | (10, 128, 524288) | 128, 4096 rows each | 10 |
| `c52v_point_had`, `c52v_nolayer_had` | C5-2v | (10, 128, 524288) | 128; `P.txEncodingMatrix` 128 x 128 | 10 |
| `l123v_point_fsa` | L12-3v, 192 el. | (10, 128, 3145728) | 384, 8192 rows each | 10 |
| `l123v_point_had` | L12-3v | (2, 128, 3145728) | 768; two waveforms; encoding matrix 96 x 96 | 2 |
| `l125_point_fsa` | L12-5 50 mm, 256 el. | (2, 128, 4194304) | 512, 8192 rows each | 2 |
| `l125_point_had` | L12-5 50 mm | (2, 128, 4194304) | 1024; two waveforms; encoding matrix 128 x 128 | 2 |
| `rat1_fsa` | L12-3v | (10, 128, 3145728) | 384, 8192 rows each | 10 |
| `rat14_invivo_fsa_fast` | L12-3v | (10, 128, 2359296) | 576, 4096 rows each | 10 |

What this settles, against the brief's list of unknowns:

- **Every file holds repeats**: 10 frames, or 2 for the L12-5 and the L12-3v Hadamard file. The
  brief expected single frames. A frame-to-frame difference on a still phantom is therefore
  available as a noise sample (E32), and E34 can run on both rat files.
- **"x 2" and "x 3" are receive half-apertures, not repeats**: the linear probes have more
  elements than the 128 channels kept per firing, `TX` and `Receive` carry an `aperture`, and
  the firing count is 2 x 192, 2 x 256 or 3 x 192. The deposit's description says the two
  receive apertures sit at the two ends of the array; for 192 elements they must overlap by 64.
  The rat file's description says "128 x 3"; its `TX` has 576 = 192 x 3 entries.
- The curved probe's Hadamard file has one waveform and 128 firings: no inverted pulse.

From the deposit's scripts (`ProcessDataFSA_*.m`, `ProcessDataHadamard_*.m`), which the loader
follows and E31 tests: lengths are in wavelengths of `Trans.frequency`; the first sample is at
`2 startDepth - (TW.peak + 2 lensCorrection)` periods; firing k of a frame is `TX(k)`; an
element sits in the channel with its own index modulo 128; the scripts average the overlap of
the two receive apertures and, for the curved probe, average all frames. Still unknown after
step one: the sampling mode and rate, the transmit frequencies as recorded, which targets
there are and where.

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
- Geometry: a 32 x 32 grid of pitch `piezoPitch`, centred, normals along z. Unverified: the
  set has no point target to hold it against.
- Time zero: read from `timeOrigin`, `peakDelay` and `skipSample` if their values say how;
  otherwise the first sample is taken at the transmit, and that is said. E33 needs it only to
  place a gate in depth.
- Dead elements: an element whose row and column of the gated matrix both carry under 1 % of
  the median row or column energy.
- E33 on this file uses the sub-array of every fourth element in both directions (8 x 8 = 64
  elements over the whole aperture, dead ones dropped), under range gates centred at 15 mm
  (expected in the pork) and 45 mm (expected in the phantom below it); which medium each gate
  is in is checked against the image afterwards and said. One frame: no noise estimate, so
  the simulation is noise-free for this file. The bandwidth is that of the gated echo.
- E32 and E34 do not use this file (one frame, no encoded transmits).

## The plan, with its pass marks, fixed before step two

Each analysis compares a real recording with what the simulation predicts for the same array.
Each judges no claim of the appendix. A failed mark is a result.

Common definitions. f0 is the transmit centre frequency in the file. A **gate about a point**
is `frontend.demodulate_about`: 8 periods of f0 long, taper 0.25, centred pair by pair on the
two-way delay to the point. A **range gate** is `frontend.demodulate`: 16 periods long, taper
0.25, centred on the two-way time of a depth. Frame 0 unless said otherwise. Where two firings
of a frame hold the same pair, the first is used (every entry then carries one firing's
noise). Singular values s1 >= s2 >= ...; participation ratio PR = (sum s^2)^2 / sum s^4;
R90 = the smallest r with 90 % of sum s^2 in the first r.

### E31: a point target, and the loader's acceptance gate

Files `c52v_point_fsa`, `l123v_point_fsa`, `l125_point_fsa`.

1. *Target.* A coarse delay-and-sum image (16 transmits, 0.25 mm pixels, the scanner's sound
   speed) over the array's lateral extent and the middle half of the recorded depth range. The
   target is its brightest pixel. If that is not a point (its -6 dB footprint exceeds 2 mm
   either way), the next local maximum that is; any other choice is marked.
2. *Fit* (`experiments/real_data.py::fit_point`). The group delay of every pair's echo (phase
   step across 7 frequencies over f0 (1 +- 0.2), gate about the current model), fitted with
   position, one time-zero offset and the sound speed; pairs under 10 % of the strongest are
   left out; three passes. The offset is measured against the deposit's own convention above.
3. **Mark (delay).** RMS over elements of the residual delay averaged over the other side
   (transmit profile and receive profile together), times f0, at most 1/20: a path error of
   lambda / 20. *Why per element:* a wire sits in speckle, which moves each pair's group delay
   at random; the average over the other side is what a per-element delay would have to
   absorb, and is what the model can be wrong by. Stated beside it, without a mark: the RMS
   over pairs, the RMS phase residual at f0, the same fit with the sound speed held at the
   scanner's value, the offset and the sound speed themselves.
4. **Mark (rank one).** With the fitted position, sound speed and offset: the matrix about the
   target has s2 at most 1.5 times the s1 of an off-target gate of the same length at the same
   depth. "The" off-target s1 is the median over four gates displaced laterally by -10, -5,
   +5 and +10 mm.
5. **Mark (width).** p(x) = |<E(r0 + x e_x), Y>|, E the model point response
   (`forward.steering`, recorded positions and normals, lambda = fitted c / f0) and Y the
   target's matrix; its full width at half maximum (`forward.psf._fwhm`, step w / 200) within
   10 % of `forward.psf.measure_psf(...).w_2way` for the same aperture, focus and wavelength.
6. *The simulation's prediction:* a scatterer at the fitted position through `synth.fmc` for
   the recorded array gives s2 / s1 at round-off, no residual delay and the model's width.
   If time zero cannot be reconciled (the offset is not one number), the deposit's convention
   stands and that is said.

Touches: rank one of a point target (E.7), the width (E1), the delay model with one time
zero. Cannot touch: a displacement; a target behind a skull; anything at 2 MHz and 40 mm.

### E32: noise

Three noise samples, each a set of matrices under range gates at 40 depths spread evenly over
the middle 80 % of the record (non-overlapping gates):

- **A, frames** *(added at step one: the brief expected single frames)*. `c52v_nolayer_fsa`,
  a still phantom: N = (Y_f - Y_g) / sqrt 2 for the frame pairs (0,1), (2,3), (4,5), (6,7),
  (8,9): 200 matrices.
- **B, reciprocity**, frame 0 of the same file: the per-element ratio r that minimises
  sum |r_q Y_mq - r_m Y_qm|^2 (smallest eigenvector of a Hermitian matrix), then
  N_mq = (r_q Y_mq - r_m Y_qm) / sqrt(|r_q|^2 + |r_m|^2). N is antisymmetric by construction.
- **C, Hadamard against element by element**: `c52v_nolayer_had` decoded, against
  `c52v_nolayer_fsa` (the same view 25 s later), frames (i, i) for i = 0..4:
  N = Y_H - a Y_F with one complex a per matrix by least squares: 200 matrices.

**Marks**, applied to each sample and reported per sample:

1. **Median receive-to-receive correlation under 0.05**: |sum_m N_mq conj(N_mq')| over the
   root of the two energies, over transmits and all matrices of the sample, median over pairs
   q < q'. The value independence gives (sqrt(ln 2 / n) for n pooled rows) is stated beside it.
2. **Excess kurtosis within 0.2** of zero: real and imaginary parts of the entries, each
   receive channel scaled to unit variance within each gate, pooled.
3. **At most 3 features in 200 matrices at the 14 dB gate**: `estimator.peel` as configured in
   `configs/base.yaml` (the E6 estimator: gate 14 dB, the three kinds, no refit), on the
   harness `Operator` of the recorded array (`operator_from_recording`, a line through 40 mm
   depth, ROI +-20 mm, the modelled null at 0.18 cycles/mm), sigma = RMS modulus of the
   matrix. Not applicable to B: an antisymmetric matrix is orthogonal to every template of a
   common transmit and receive aperture, so the count is zero whatever the noise.

*The simulation's prediction:* 200 white Gaussian matrices through the same operator and
estimator (run beside it); correlation at the independence value; kurtosis 0.

A is the cleanest sample (what a lock-in between blocks would see on a still target). B and C
are the two the brief names; both also hold whatever is not noise (a transmit that is not the
receive transposed; an encoded transmit that is not the sum of its elements; 25 s of drift),
and a failed mark there says which.

Touches: whiteness across receive channels, Gaussianity, the false-feature rate on real
noise. Cannot touch: noise at the estimator's integration time (30,000 blocks); 1/f drift
beyond a second; noise correlated between blocks.

### E33: speckle

Real: `c52v_nolayer_fsa` under a range gate at 40 mm depth; `espci_pork` on a sub-array (see
"ESPCI, step one") under range gates in the pork and in the phantom below it.
Simulated, 24 draws: scatterers filling the volume the gate admits
(`experiments/real_data.py::gate_volume`: uniformly over every point with some pair's two-way
delay in the gate widened by 4 pulse sigmas; the imaging plane for a line array, the volume
for a two-dimensional one; 50,000 scatterers, 100,000 in a volume), traces by `synth.fmc` for
the recorded element positions and normals, a Gaussian pulse at f0 with the -6 dB bandwidth
of the recording's own gated echo, the same gate through `frontend.demodulate`, and white
noise at the entry SNR of sample A of E32 where the recording has frames (none otherwise, and
that is said).

**Mark.** PR and R90 of the real matrix each within 20 % of the mean over the 24 draws.
Stated beside it: the range of the draws; the same without the noise; the harness's line
model (scatterers on the focal line only); the gate about a point at the same depth.

Touches: how many directions a speckle matrix has, and so how many a clutter carried by
speckle can have; the element directivity the simulation assumes (cos theta). Cannot touch:
whether clutter displacement is smooth; anything through bone.

### E34: a null learned from repeated resting frames

Files `rat1_fsa`, `rat14_invivo_fsa_fast` (10 frames each, animals alive; repeats exist).
Matrix per frame under a range gate at 12 mm depth (8 and 16 mm reported). Learn on frames
0, 2, 4, 6, 8: the deviations from their mean, as vectors, span at most four directions; the
null is all four. Test on frames 1, 3, 5, 7, 9: rejection R = 20 log10 of the norm of their
deviations from the training mean over the norm after the null, pooled.

The frame SNR limit: L = 20 log10(||D_test|| / (sigma sqrt(5 M Q (1 + 1/5)))), the rejection of
a null that leaves only the noise of the test frame and of the training mean; sigma from the
pairs a frame measured twice (the overlap of the receive apertures), as mean |Y_a - Y_b|^2 / 2;
if there is no overlap, from second differences across frames, as an upper bound.

**Mark.** L - R at most 6 dB.

Stated beside it: R for 1 to 4 directions; first five against last five frames; the
correlation of each frame's matrix with the first. *The simulation's prediction:* clutter of
a few directions on scatterers that stay put is removed to the limit (E12: 87 dB from 42
fields).

Touches: assumption 6 of `docs/ASSUMPTIONS.md` (a null learned from resting blocks) and what
it presupposes (assumption 2: clutter that changes on scatterers that do not). Cannot touch:
a null learned from thousands of blocks; stimulus-locked clutter; brain.

### E35: how fast one per-element screen fails across the field (descriptive, no mark)

`c52v_pork_fsa` (ATS 549 under 10-15 mm of pork), and a head-phantom file only if fetched.
Targets: local maxima of the coarse image within 12 dB of the brightest. The screen is fitted
at the brightest (leading singular vectors of its matrix over the model's steering vectors)
and applied at every other; eps = the relative misfit of the screened point model, free
amplitude and position, against the distance from the reference; beside it eps with no screen
and with the target's own. Targets 1 cm apart cannot resolve the 0.26 mm the wave simulation
found (E13); they bound eps at 1 cm from below. First to be cut.
