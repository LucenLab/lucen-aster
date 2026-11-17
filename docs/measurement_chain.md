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
`docs/PLAN.md` says 2,400); with mm it would be about 2.7. The harness's operating point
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

## 7. Findings

To be filled from development runs once the code exists.
