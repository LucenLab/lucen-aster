# The measurement chain: from a displacement to a change in the raw Tx–Rx matrix

Sections 1–6 were written before any code of this track existed: they are derivation and
reading of the existing code, and every number in them is a prediction unless it says
"read in the code". Section 7 holds what was then measured (development runs). The earlier
design review's probe numbers (32–96 elements, in memory) are quoted as predictions.

## 1. What the harness assumes today (read in the code)

- `forward/operator.py::Operator.K(Centroid)` returns `amplitude * a_tx(x) a_rx(x)^T` (with
  per-element screen gains). The amplitude, "12 nm" at level 0, multiplies the point response
  directly: a displacement in nm is a directly observable source strength. No echo, no
  reflectivity and no length factor enter.
- `forward/steering.py`: `a_m(r) = exp(-i k d_m) cos(theta_m) / d_m`, `d_m = |r - x_m|` in µm,
  exact path, one frequency.
- `Operator.response(field)` returns `sum_j field_j * dx * E_j`, `E_j = a_tx(x_j) a_rx(x_j)^T`
  on the fixed quadrature grid, with `dx = spacing` **in µm** (50). Clutter is a band-limited
  field in nm pushed through `response` (`forward_data.assemble`), and the null is the same 21
  modes pushed through the same `response` (`whiten.clutter_basis`): exact by construction.
- Blobs and edges go through `response` too, but `Operator.scale` renormalises them to the
  energy of a centroid, so the `dx` cancels. Only the clutter keeps it.
- Sources and clutter sit on one line at the focal depth (40 mm). One draw of the clutter is
  shared by every block (`sample_field(..., coherence_time=None)`).

So data and estimator share one forward model, and that model contains no scatterer.

## 2. The physical chain

### 2.1 Acquisition and scatterer model

Full-matrix capture: element m fires a pulse, every element q records a trace. The medium is
homogeneous (c = 1540 m/s) with weak point scatterers (single scattering, Born): scatterer s
sits at `r_s` with a real reflectivity strength `chi_s`. With `d_m = |r_s - x_m|`,
`A_m = cos(theta_m) / d_m` (the same spreading and obliquity law as `steering.py`) and the
screen as a frequency-independent complex gain per element (`g_m` on transmit, `g'_q` on
receive),

    y_mq(t) = Re sum_s chi_s g_m g'_q A_m(r_s) A_q(r_s) e(t - tau_mq(r_s)),
    e(t) = env(t) exp(i w0 t),      tau_mq(r) = (d_m(r) + d_q(r)) / c.

`env` is a Gaussian with fractional bandwidth 0.6 (-6 dB): `sigma_f = 0.6 f0 / (2 sqrt(2 ln 2))`
= 0.51 MHz, `sigma_t = 1 / (2 pi sigma_f)` = 0.31 µs at 2 MHz. On the patch (aperture 25.2 mm,
line at 40 mm, ROI ±30 mm) the echoes arrive between 51.9 and 75.9 µs.

Not modelled: multiple scattering, attenuation, element directivity beyond cos(theta), a
screen that is a delay rather than a phase (they agree at f0 only), scatterers off the focal
line, shear waves, the skull's own echo.

### 2.2 Front end

One number per trace: demodulation at f0 inside a range gate w(t) (flat, raised-cosine ends),

    Y_mq = (1 / P) * integral w(t) y_mq(t) exp(-i w0 t) dt,      P = (1/2) * integral env(t) dt.

For an echo that lies inside the flat part of the gate the negative-frequency image
contributes exp(-(2 f0)^2 / (2 sigma_f^2)) = 4e-14 and

    Y_mq = sum_s chi_s g_m g'_q A_m A_q exp(-i k (d_m + d_q)) = sum_s chi_s [a_tx(r_s) a_rx(r_s)^T]_mq.

**The harness's operator is therefore the rest-frame echo of static scatterers**: `K(Centroid(x, A))`
is what the front end returns for a scatterer of reflectivity A at (x, 40 mm), and
`response(f)` is a thin sheet of reflectivity density f(x) per µm. This is question (a) and is
testable to round-off (must pass: 1e-9 without a gate, 1e-6 with one).

Sample noise of standard deviation `s` per sample gives each entry a complex noise of

    sigma_entry = s * dt * sqrt(sum_n w_n^2) / |P|          (must pass within 2 %).

A lock-in over on/off frames is the least-squares slope of the per-frame matrices against the
0/1 reference; for F balanced frames its entry noise is `2 sigma_entry / sqrt(F)`.

### 2.3 What a displacement does

Move scatterer s by `u` (|u| << lambda). With `E(r) = a_tx(r) a_rx(r)^T`,

    dY = chi [E(r + u) - E(r)] = chi (u . grad) E + (chi / 2) (u . grad)^2 E + ...
    grad [a_m a_q] = a_m a_q (grad ln a_m + grad ln a_q),
    d/dz ln a_m = (-i k - 1/d_m) cos(theta_m) + (1/z - cos(theta_m)/d_m)      (planar array).

To leading order in 1/(k d) (1e-3 here):

    axial    dY_mq = -i k u_z chi (cos theta_m + cos theta_q) a_m a_q
    lateral  dY_mq = -i k u_x chi (sin theta_m + sin theta_q) a_m a_q

Three consequences.

1. **Size.** |dY| / |Y| = 2 k u = 4 pi u / lambda: 12 nm at 2 MHz is 1.96e-4 rad, 74 dB under
   the rest echo. The observable is a phase modulation of the echo the scatterer already
   returns, not a source of its own.
2. **Rank 2.** `(c_m + c_q) a_m a_q = diag(c) E + E diag(c)`: a transmit term plus a receive
   term. The harness template `A * a a^T` is rank 1. Its best fit absorbs the mean of
   `cos theta_m + cos theta_q` and leaves the spread: for a uniform aperture of half-width X at
   depth z, std(cos theta) = 0.149 (X/z)^2, so on axis at NA 0.30 the relative residue is
   0.149 * 0.0989 / sqrt(2) = **1.0 %** (prediction; the review's probe: 1.1 % on axis, 2.8–4.6 %
   at 10–20 mm, 10–13 % at NA 0.85). At 48.3 dB (rho = 260) that is 3–12 sigma of residue norm
   against a 5 sigma gate. Whether the *evidence map* of that residue crosses the gate is a
   separate number and is measured.
3. **Direction.** A lateral displacement gives the position derivative of the point response,
   which is orthogonal to the point template to first order and weaker by about
   2 cos / (sqrt(2) * rms sin theta) = 7.7 (review: 7.5 times, 99 % outside the template). The
   harness has no direction parameter.

Second order: the next term is `k u` times the first (1e-4 at 12 nm) and is quadratic in the
displacement field, so it carries twice the bandwidth. It cancels in a symmetric lock-in
(±u/2 about rest) and not in a one-sided one (rest against displaced).

### 2.4 Extended media

    dY = sum_s chi_s (u(r_s) . grad) E(r_s).

- **Uniform sheet** (chi constant along the focal line): `dY = chi0 sum_j u(x_j) dx dE_j/dz`. A
  band-limited u gives a 21-dimensional subspace, but through the *derivative* kernel, which
  differs from the harness's `E_j` by the factor (cos theta_m + cos theta_q)/2 inside the sum.
- **Diffuse scatterers** (chi_s random): the effective source is the product chi(x) u(x). Its
  spectrum is that of chi shifted by up to ±k_c: not band-limited. A 21-dimensional clutter
  subspace still exists, but only *given* the scatterers: span{ sum_s chi_s phi_n(x_s) dE(x_s)/dz },
  n = 1..21. It can be built from the measured rest-frame matrix `Y0 = sum_s chi_s E(x_s)` as a
  carrier, up to the part of chi that the aperture does not resolve. A far-field estimate: each
  entry (m, q) is one Fourier sample of chi(x) exp(-i k x^2 / z) at kappa = (x_m + x_q) / (lambda z),
  |kappa| <= K = 2X / (lambda z) = 0.82 cycles/mm, with a triangular density of entries; a mode of
  the displacement at spatial frequency kappa_n needs chi at kappa ± kappa_n, which is outside
  the measured band for the fraction kappa_n^2 / (2 K^2) of the entries. Averaged over the 21
  modes (mean-square frequency 9.7e-3 cycles^2/mm^2) that is 7e-3 of the energy: a ceiling near
  21 dB for any carrier built from Y0 (review's probe: 25 dB, range 19–32, with a least-squares
  carrier; 10 dB with delay-and-sum). The existing 21-mode null should remove about 21 of the
  74–98 degrees of freedom of such a matrix: 1.0–1.5 dB (review's probe: 1.4 dB).

## 3. Units, and what the harness's conventions correspond to

| harness object | code | physical reading |
| --- | --- | --- |
| centroid, amplitude A "nm" | `A * E(x)` | a static scatterer of reflectivity A; or, paraxially, a scatterer of reflectivity chi displaced axially by u with `A = -2 i k chi u` |
| clutter field c(x) "nm" | `sum_j c_j dx E_j`, dx = 50 (µm) | a sheet of unit reflectivity per µm displaced by c(x), with the derivative kernel replaced by the point kernel |
| blob / edge | `response(profile)`, renormalised | a profile on the same sheet; the dx is normalised away |

A centroid is a *strength* (nm) and the clutter is a *density times a length* (nm µm). Their
ratio therefore depends on the internal length unit: with µm the 8 nm clutter is three
orders of magnitude above the 12 nm level-0 centroid in the raw matrix (review: 2,737 times;
the second session's PLAN.md said 2,400); with mm it would be about 2.7. The harness's operating point
therefore corresponds to an active region 1 µm wide on a sheet whose whole ±30 mm moves by
8 nm. The noise is not affected (sigma is solved from rho_agg), and neither is any result in
which the clutter is nulled exactly; everything that leaks through a null scales with this
ratio (the eps_cal results, and question (c) below).

The appendix compares the two as displacements in one observable: 12 nm / 8 nm = +3.5 dB per
block (E.1), and treats the 8 nm as noise that averages over 30,000 blocks. The harness draws
the clutter once for all blocks (coherent) and adds the noise of rho_agg on top.

In `DisplacementOperator` (this track) a centroid's amplitude is reflectivity times
displacement in nm, and the kernel is per nm: `K_D = (K(z + h) - K(z - h)) / 2h`. With
h = 6 nm, `K_D(Centroid(x, 12))` is exactly the on-minus-off matrix of a unit scatterer moved
by 12 nm about the plane z.

## 4. Where could the 8 nm clutter be a smooth band-limited field?

- **A. In the raw echo-difference matrix** (what the harness does). True only if the
  reflectivity under the clutter is uniform or known: a specular interface, not tissue.
- **B. In the same matrix, with the measured rest-frame echo as carrier.** Matrix-native: the
  null is built from Y0. Depth limited by the unresolved part of the reflectivity (predicted
  21–25 dB); the calibration enters twice (focusing Y0, and re-projecting).
- **C. In a displacement map formed after focusing** (phase difference of focused on/off
  images, per pixel). This is what a budget in nm implies: speckle divides out, 12 nm and 8 nm
  are comparable numbers. It gives up the raw-coordinate property of E.7.

## 5. What this track simulates, and the tolerances fixed in advance

Independent path: `asterism.synth` (time-domain traces; imports nothing from
`asterism.forward`) -> `asterism.acquisition.frontend` -> matrix -> the existing estimator.

Must pass (plumbing; a failure is traced to this code or to the harness's operator):

| check | tolerance |
| --- | --- |
| static scatterer, no gate, against `Operator.K` (same geometry, gains) | 1e-9 relative |
| the same with a gate whose flat part holds the echo centre by 6 sigma_t | 1e-6 relative |
| 12 nm axial shift, on minus off, against `DisplacementOperator` (h = 6 nm, mid-plane) | 1e-6 of the matrix change |
| entry sigma from sample noise | within 2 % |
| `asterism.synth` imports nothing from `asterism.forward` | exact |
| E11: two-way width through the channel path against E1's 1084 µm | within 0.5 % |
| E11: centroid-only 6-level ladder, matrix noise shared: peel sequence and positions | same sequence; within 0.1 CRB |

Findings (E12, no pass bar; 128 elements, 24 draws, 95 % intervals):

1. A point scatterer moved axially by 12 nm, fitted with the point template and with the
   displacement template, on axis and at 10 and 20 mm: residue norm and peak evidence in sigma
   at 48.3 dB (sigma from the scatterer's own nulled change), against the 14 dB gate.
2. An 8 nm band-limited displacement field carried by a uniform sheet and by diffuse random
   scatterers: rejection `20 log10(|dY| / |P dY|)` by the existing null, by the same null built
   on the displacement kernel, and by nulls built from the rest-frame matrix (least-squares
   and delay-and-sum carriers). Cross-checks: the channel-path matrices against an independent
   single-frequency computation with `forward.steering`; the Monte-Carlo mean against the
   closed-form ensemble expectation; a known-carrier null as the ceiling.
3. A 12-bit ADC on the traces, with and without dither.

## 6. Open questions for the owner

1. **In which data is the 8 nm clutter a smooth band-limited field: A, B or C (section 4)?**
   The clutter-null premise, D.1's null cost and E.7's raw coordinates cannot all hold in
   tissue; which one gives?
2. **Is "12 nm at level l" a strength, or a height over an extent that halves per level?** As a
   strength (the harness) the cost per level is 20 log10(1/gamma) = 6.02 dB, which is what E3
   measured. As a height over a halving extent on a uniformly reflecting sheet it is
   20 log10(2/gamma) = 12.04 dB in 1-D, the appendix's figure (the review's inference;
   untested).
3. **Is the clutter coherent across blocks** (one draw for 600 s, as in the harness) **or
   per-block noise** (E.1's +3.5 dB per block)? In the first case it must be nulled by about
   117 dB to fall under the noise at the harness's level ratio (69 dB of level ratio plus
   48.3 dB of SNR); in the second D.1 asks for about 15 dB (8 -> 1.5 nm) and only at the helmet.
4. **Is the displacement axial or a vector?** An unknown direction is a missing nuisance
   (section 2.3, item 3).
5. **What sets the level ratio?** The extent of the active region, in µm, against the clutter's
   sheet (section 3). Without it "8 nm against 12 nm" has no meaning in the raw matrix.
6. **One-sided or symmetric lock-in?** It decides whether the quadratic term of the clutter
   (84 dB under it, twice the bandwidth) reaches the data.

## 7. Findings (development runs)

Everything below was measured after sections 1–6 were written. The runs are **development
runs**, on the Linux box in `~/work/channel` (not a git checkout: their `env.txt` says "git
unavailable"), asterism 0.3.0, numpy 2.5.3, scipy 1.18.1, one BLAS thread, 128 elements, 24
seeds (1000–1023). They are not in `results/`; the official runs are the lead's.

- E11_channel_plumbing: `out/dabcae4bcb6b`, code of commit `738e188`.
- E12_speckle: `out_c/652ddd8476d9`, code of commit `53f097a`. Two earlier runs of the same
  seeds (`out/a5d9203fbdb6`, `out/652ddd8476d9`) lack the later fields and agree bitwise on
  every field they share, except the ensemble figure in its last digit.
- Both again on a scratch copy of `main` at 0.4.0 (`1760c5b`) with this branch laid over it
  (`merged_out/c15d5bc6289e`, `merged_out/dba08893b447`): E11 passes with the same numbers and
  the 24 E12 records are bitwise identical to those of 0.3.0.

Intervals are mean ± 1.96 sd / sqrt(24) over the seeds (the repository's convention); ranges
in round brackets are the smallest and largest seed.

### 7.1 Question (a), plumbing: verified

| check | tolerance | tests (24 elements) | E11 (128 elements) | |
| --- | --- | --- | --- | --- |
| traces against the direct sum of delayed pulses | 1e-10 of the peak | 7.7e-14 | | pass |
| static scatterer, no gate, against `Operator.K` | 1e-9 | 8.1e-14 to 9.9e-14 | 1.03e-13 | pass |
| the same through the gate | 1e-6 | 1.1e-13 to 1.4e-12 | 1.09e-13 | pass |
| static sheet against `Operator.response` | 1e-9 / 1e-6 | 8.5e-14 / 8.9e-14 | | pass |
| 12 nm axial shift against the displacement kernel | 1e-6 of the change | 7.0e-10 to 9.6e-10 | 8.8e-10 | pass |
| entry sigma from sample noise | 2 % | +0.44 % | | pass |
| `asterism.synth` imports nothing from `asterism.forward` | exact | by source and at run time | | pass |
| two-way width through the channel path | 0.5 % of 1084 µm | | 1083.817 µm: −0.017 % (−7e-8 against the direct path recomputed) | pass |
| 6-level centroid ladder, matrix noise shared | same sequence; 0.1 CRB | | 24 of 24 seeds the same sequence and stop reason; largest position difference 5.3e-7 CRB | pass |

In the ladder the whole forward data of each seed went through the channel path as static
reflectivity: six point scatterers and the clutter as a sheet of 1,200 scatterers. The matrix
agrees with the direct path to 9.3e-14 (7.8e-9 sigma in the worst entry), where the clutter
is 1,500–5,700 times the six sources together. The gate tolerance is not vacuous: with the
flat part 1 / 2 / 3 / 4 / 5 / 6 sigma_t around the echo the error is 8.7e-3 / 5.0e-4 / 1.2e-5 /
1.4e-7 / 6.2e-10 / 1.4e-12.

So `Operator` is what a front end returns for static scatterers, to round-off. Nothing was
traced to the harness's operator.

### 7.2 Question (b), the displaced scatterer

A unit scatterer moved axially by 12 nm, through the channel path, on minus off. The change is
1.93e-4 of the rest echo on axis (4 pi u / lambda = 1.96e-4). sigma is the scatterer's own nulled
change over rho = 260 (48.3 dB); both fits are `fit.profile_likelihood` inside the existing null.

| | 0 mm | 10 mm | 20 mm |
| --- | --- | --- | --- |
| part of the change outside `A * E(x)` at the true x | 1.06 % [1.06, 1.07] | 2.78 % [2.75, 2.81] | 4.63 % [4.59, 4.68] |
| second / first singular value of the change | 5.7e-5 | 3.9e-4 | 1.07e-3 |
| **point template**: residue norm, sigma | 3.80 [3.78, 3.82] | 6.61 [6.54, 6.68] | 11.87 [11.76, 11.98] |
| point template: peak of the residue's evidence map | 1.88 dB [1.78, 1.98] = 1.24 sigma | 11.95 dB [11.84, 12.07] = 3.96 sigma | 17.76 dB [17.67, 17.85] = 7.73 sigma |
| point template: above the 14 dB gate | 0 of 24 | 0 of 24 | 24 of 24 |
| point template: position error / CRB | 0.016 | 0.074 | 0.050 |
| **displacement template**: residue norm, sigma | 4e-4 | 2e-4 | 2e-4 |
| displacement template: fitted displacement | 12.000 nm | 12.000 nm | 12.000 nm |
| lateral 12 nm: norm over the axial one | 0.132 | 0.227 | 0.427 |
| lateral 12 nm: part outside the point template | 98.6 % | 53.5 % | 24.1 % |

- The prediction of 1.0 % on axis holds (1.06 %), and the review's 1.1 / 2.8–4.6 % are
  reproduced. The residue *norm* is 3.8–11.9 sigma, as the review said.
- What the peel's gate reads is the evidence peak, and that is lower: 1.2 / 4.0 / 7.7 sigma. At
  48.3 dB the point template's residue is under the gate on axis and at 10 mm (by 2 dB there)
  and over it at 20 mm in every draw. The residue scales with the source, so it crosses the
  gate from 60.4 / 50.4 / 44.5 dB upward. Relative to the source it sits at −46 / −36 / −31 dB:
  the depth of ladder levels 7.7 / 6.0 / 5.1 at gamma 0.5.
- The change is rank 2 (third singular value 1e-11 of the first or less), but its second singular
  value is second order in the spread of cos(theta). The first-order mismatch is an
  apodisation: the best rank-1 matrix is not the point response. It does not move the fitted
  position (under 0.08 CRB).
- With the displacement template nothing is left (2e-4 to 4e-4 sigma; the remainder is the
  quadratic term of a one-sided pair).
- Direction: on axis a lateral displacement is 7.6 times weaker and 98.6 % of its norm is
  outside the template, as predicted. Off axis it is not: at 20 mm it is 0.43 of the axial one
  and only 24 % of its norm (6 % of its energy) is outside the point template. What the matrix
  senses is the displacement along the line of sight to the aperture, not the axial component.

Not measured: NA 0.85 (the review predicts 10–13 %), and a ladder of displaced scatterers.

### 7.3 Question (c), clutter on a sheet and on speckle

An 8 nm band-limited field (the harness's `sample_field`) moves a uniform sheet (1,200
scatterers on the quadrature nodes) and a diffuse medium (4,800 scatterers at random positions
on the focal line, real Gaussian reflectivity), axially, rest against displaced. Rejection is
`20 log10(|dY| / |P dY|)`; every null has 21 dimensions.

| null | uniform sheet | diffuse scatterers |
| --- | --- | --- |
| existing (`build_whitener` on `Operator`) | 41.8 dB [41.1, 42.6] (38.8–45.5) | **1.24 dB [0.97, 1.50] (0.34–3.04)** |
| the same on the displacement kernel | 99.8 dB [97.6, 101.9] (91.0–113.6) | 1.24 dB [0.98, 1.51] |
| carrier from the rest-frame matrix, delay-and-sum | 16.7 dB [15.5, 17.9] (9.1–22.3) | 9.65 dB [9.11, 10.20] (7.0–12.3) |
| carrier from the rest-frame matrix, least squares | 34.8 dB [33.9, 35.6] (31.6–39.5) | 23.5 dB [22.1, 24.9] (17.5–29.3) |
| carrier known (the true scatterers) | = the displacement kernel | 90.9 dB [89.8, 92.0] (84.8–96.0) |
| learned from 42 other clutter fields on the same scatterers | 99.9 dB [98.3, 101.4] | 87.3 dB [86.4, 88.2] (82.1–91.5) |

For comparison, the harness's own clutter through the harness's own null: 295.7 dB.

**The existing null removes 1.24 dB of clutter that rides on speckle.** The review's probe
(1.4 dB; 25 dB, range 19–32, least squares; 10 dB delay-and-sum) is reproduced at full size.
Cross-checks of that number:

1. *Two data paths.* Every matrix was made twice: synthesiser plus front end, and
   `forward.steering` at one frequency (no pulse, no samples, no gate). Rest matrices agree to
   1.0e-13, changes to 5e-10 (worst seed 7.2e-10), and every rejection below 80 dB agrees to
   8e-9 dB.
2. *Closed form.* For a white reflectivity the expected energies follow from the kernel and
   the null alone, with no scatterer drawn. Measured over expected: total 1.000 [0.882, 1.117],
   left by the null 1.043 [0.925, 1.161], removed 0.909 [0.674, 1.143]. In dB the closed form
   gives 1.44 [1.28, 1.61] against the measured 1.24: a mean of ratios against a ratio of means,
   difference −0.21 [−0.47, +0.06].
3. *Counting.* The point map has 89 singular directions above 1e-5 of the largest (84 above
   1e-3, 91 above 1e-6). 21 of 89 is 1.17 dB.
4. *The tools see a deep null where there is one*: 295.7 dB on the harness's model, 222 dB on
   the linear part of the sheet's change with the right kernel, 224 dB on the linear part of
   the diffuse change with the true carrier.
5. One-off checks, not in the repository: the least-squares carrier solved by an SVD of the
   16384 x 1200 map gives the same rejection to four decimals; with 1, 4 and 16 scatterers per
   node the means over four seeds are 1.2–1.8 / 8.6–9.6 / 21.7–24.5 / 90.0–90.9 dB (existing /
   delay-and-sum / least squares / known), with no trend; with complex reflectivity on four
   seeds they are 1.5 / 9.6 / 23.6 / 90.5 dB, against 1.7 / 9.4 / 24.5 / 90.9 dB with the real
   one on the same seeds.

What else the table says:

- **Kernel.** Even on the uniform sheet the harness's null stops at 41.8 dB, because it is
  built on the point kernel. Built on the displacement kernel it reaches 99.8 dB.
- **Quadratic term.** That 99.8 dB, and the 90.9 dB of the known carrier, are the quadratic
  term of a one-sided pair (9.4e-5 of the change: the predicted k u). As a symmetric pair
  (±u/2 about rest) the same displacement is nulled to 187.6 dB [186.5, 188.7] on the sheet
  and 180.9 dB [180.2, 181.5] with the known carrier.
- **The subspace is still 21-dimensional.** Over 42 clutter fields on fixed scatterers the
  22nd singular value is 8.7e-6 (sheet) and 2.7e-5 (diffuse) of the first. It is a different
  subspace for every set of scatterers, so it has to be measured or learned.
- **Measured from the rest frame (B)**: 23.5 dB, close to the far-field ceiling of 21 dB from
  the unresolved part of the reflectivity. The cut-off of the least-squares solve was fixed in
  advance (1e-10); at 1e-6 / 1e-8 / 1e-12 it gives 21.1 / 21.5 / 24.3 dB. The rest frame was
  noise-free and the gains exact: this is the best case.
- **Learned from the data**: 87.3 dB, with no model of reflectivity, kernel or band limit, only
  the mode count. It needs clutter that differs from block to block on scatterers that do not.
- **Cost.** On speckle the carrier and learned nulls cost an on-axis displaced scatterer 2.2 dB
  on average but between 0.0 and 11.1 dB depending on the draw (existing null: 3.46 dB, 3.3 to
  3.6 dB over the draws).

Where the clutter that a null leaves stands depends on what the source is (section 3). Two
references, both through the same null:

| clutter left, relative to | unit scatterer moved 12 nm (the harness's reading) | 1084 µm of the same medium moved 12 nm |
| --- | --- | --- |
| sheet, no null | +67.9 dB | +8.7 dB |
| sheet, existing null | +29.5 dB [28.5, 30.6] | −27.6 dB |
| sheet, displacement kernel | −28.4 dB [−30.8, −26.0] | −85.6 dB |
| diffuse, no null | +41.3 dB | +13.8 dB [11.6, 16.0] |
| diffuse, existing null | +43.5 dB | +16.7 dB [14.5, 18.9] |
| diffuse, least-squares carrier | +20.0 dB | −6.7 dB [−9.2, −4.1] |
| diffuse, learned | −43.9 dB | −70.5 dB [−72.7, −68.3] |

The harness's own level ratio, measured: its 8 nm clutter is 2,542 times [2,282, 2,802] its
12 nm level-0 centroid in the raw matrix (67.8 dB; the review said 2,737, the second session's PLAN.md 2,400).

At the output of the source's own matched filter (the per-block quantity that E.1's +3.5 dB
is about), for the 1084 µm piece of speckle against the 8 nm clutter on the same speckle,
clutter power over source power is −1.9 dB with no null (10 log10 of the mean over the 24
draws; median −6.1 dB), +0.9 dB after the existing null, −9.1 dB with the delay-and-sum
carrier, −21.4 dB with the least-squares carrier and −81.8 dB with the learned null.

### 7.4 The 12-bit ADC

On-axis scatterer, 12 nm shift, full scale set `backoff` above the echo peak. "Recovered" is the
complex gain of the lock-in output on the true change (1 = recovered); "error" is the norm of
the difference over the norm of the true change.

| backoff | echo peak, steps | shift, steps | undithered: recovered | undithered: error | dithered, many frames: recovered | dithered, 8 pairs: error / predicted |
| --- | --- | --- | --- | --- | --- | --- |
| 0 dB | 2048 | 0.40 | 1.000 [0.994, 1.005] (0.97–1.04) | 1.85 | 1.0000 | 0.989 |
| 24 dB | 129 | 0.025 | 0.984 [0.959, 1.010] (0.87–1.09) | 7.5 | 1.0000 | 0.990 |
| 48 dB | 8.2 | 0.0016 | 1.02 [0.94, 1.10] (0.62–1.46) | 30 | 0.9993 | 0.990 |
| 72 dB | 0.51 | 0.0001 | 0 in every draw | 1 | 0.987 | 0.989 |

- The review's "undithered it loses a 12 nm shift entirely" holds once the echo is under half a
  step (72 dB). Above that the shift is recovered on average, but with an error of 1.9 to 30
  times the change that is the same in every frame and so does not average: as a white error
  it caps the matched-filter SNR near 37 / 25 / 13 dB at 0 / 24 / 48 dB, under the 48.3 dB
  operating point in every case. The spread of the recovered gain over the draws says the same
  (37 / 24 / 14 dB).
- With half a step of Gaussian dither the mean transfer curve is a line plus a ripple of
  2.3e-3 steps: the average over many frames recovers the shift to 5e-3 of itself (1.3 % at
  72 dB), and the noise of eight drawn pairs is 0.989 [0.988, 0.991] of what
  `frontend.entry_sigma` predicts from dither plus quantisation. Dither turns the ADC's floor
  into noise that averages.

### 7.5 What breaks, and what does not

- **(a) Nothing breaks.** The operator is the rest-frame echo of static scatterers.
- **(b) The point template is 1–5 % off a displaced scatterer** at NA 0.30. At 48.3 dB that is
  under the gate out to 10 mm and over it at 20 mm; from 60.4 dB it is over the gate at all
  three positions. The displacement template removes it. Neither template has a direction:
  what is fitted is the component of the displacement along the line of sight to the aperture,
  and on axis a lateral 12 nm (13 % of what an axial 12 nm gives) is 98.6 % outside the
  template.
- **(c) The clutter null as the harness builds it does not survive scatterers.** A null fixed
  by the band limit alone removes 1.24 dB of clutter that rides on speckle, and 41.8 dB of
  clutter on a uniform sheet (wrong kernel). What survives is weaker: for fixed scatterers the
  clutter still fills only 21 dimensions (to −87 dB), but which 21 has to come from the data:
  23.5 dB from the rest-frame matrix, 87 dB if it can be learned from block-to-block clutter.
- Against the open questions of section 6. Question 3: if the clutter is one coherent field at
  the harness's level, no null here comes near the 117 dB it would need on speckle (the best
  matrix-native one leaves it 20 dB above the level-0 source). If it is per-block noise, D.1's
  15 dB is met by the least-squares carrier on average (23.5 dB, worst draw 17.5 dB), not by
  delay-and-sum (9.7 dB), and exceeded by a learned null. Question 6: at the harness's level
  ratio the quadratic term of a one-sided pair alone leaves sheet clutter 28 dB under level 0,
  a residue norm 20 dB over sigma at 48.3 dB (the gate is 14 dB; the evidence peak of that
  residue was not measured); a symmetric pair removes it.
- Two questions the findings add. **7. Is the null a model or learned?** D.1 says "adaptive
  nulling"; the harness builds its null from the band limit. Of the nulls a receiver could
  build, only a learned one is deep on speckle, and it presupposes clutter that varies between
  blocks on scatterers that do not. **8. What is a p = 1
  primitive in a medium with speckle?** A displaced region of tissue is itself speckle times a
  displacement: its matrix is a random combination of the scatterers inside it, not `A * E(x)`
  with a deterministic amplitude. Not simulated here.

### 7.6 Limits of these runs

- One lateral line of scatterers at the focal depth, as in the harness. A range gate of 40 µs
  admits 30 mm of depth; scatterers off the focal line are outside the operator altogether.
- Noise-free rest frames and blocks, the true screen (eps_cal = 0), real reflectivity, axial
  clutter, one frequency in the front end, a screen that is a phase and not a delay.
- The reference source of the level tables (1084 µm of the same medium) is a choice.
- NA 0.30 only. No ladder was peeled on displaced scatterers or on speckle.
- `fit.Fit.converged` is false in 2 of 24 displacement-template fits at 10 mm: with a residual
  of 1e-6 of the data the normalised score is a ratio of two round-off numbers. The positions
  are right (error under 0.003 µm).

### 7.7 Reproducing

From the worktree root, after the sync of the house rules:

    ssh lucen-aster 'cd ~/work/channel && PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
      ~/lucen-aster/.venv/bin/python -m pytest -q tests/test_synth.py tests/test_frontend.py \
      tests/test_displacement.py tests/test_channel_experiments.py -p no:cacheprovider'
    ssh lucen-aster 'cd ~/work/channel && PYTHONPATH=src ~/lucen-aster/.venv/bin/python \
      experiments/run.py configs/experiments/E11_channel_plumbing.yaml --root out --workers 24'
    ssh lucen-aster 'cd ~/work/channel && PYTHONPATH=src ~/lucen-aster/.venv/bin/python \
      experiments/run.py configs/experiments/E12_speckle.yaml --root out_c --workers 24'

Every number of 7.2–7.4 is in `metrics.json` under `summary` (means, intervals, ranges), per
seed in `cells/*/metrics.json`. The matched-filter figures are 10 log10 of the summary means of
`patch_mf_clutter_power`.
