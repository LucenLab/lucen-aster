# Two lateral dimensions — design, stage 1 (centroids)

Status of every statement in this file is one of **verified** (a test or a run in this
repository asserts or measured it; the test or run is named), **expected** (derived here, not
measured) or **open**. Sections 1–6 were written before any 2-D number was measured; section 7
holds the measurements and says where an expectation failed.

## In plain terms

The harness normally works along a line: the array's elements, the sources and the
[clutter](../GLOSSARY.md#clutter) (tissue motion that is not the signal) all lie on one lateral
axis. Two claims of the appendix need a surface instead: that the filter removing the clutter,
the [clutter null](../GLOSSARY.md#clutter-null), costs only 0.238 dB of signal on a 20 × 20 mm
patch (`D1-null-cost-patch`), and how precisely an edge of finite length can be placed
(`C4-boundary-precision`). This note extends the estimator to two lateral dimensions, for point
sources only, and reports the first measurements (experiment E14).

The null costs 0.376 dB averaged over the patch (8.3 % of a point source's power instead of
5.3 %), outside the claim's tolerance, so the claim is refuted; the cost is highest at the centre
and changes with the patch's size, which the appendix's formula says it should not. In practice
the appendix's count of clutter modes does not predict what the null costs a point source, while
the depth reached on a test [ladder](../GLOSSARY.md#ladder-level-and-depth) follows the
one-dimensional rate (6.40 dB per level measured) and excludes the appendix's 12.04 dB.

Every two-dimensional experiment with a calibration error waits on the method's owner: in the raw
data the clutter comes out 140 dB above the source, 72 dB more than in one dimension because of
the harness's convention, not physics, and the owner has to say how the two are to be compared on
a patch.

---

## Scope

The 1-D harness puts the [elements](../GLOSSARY.md#ultrasound-array) on a line, the sources on a
line at the [focal depth](../GLOSSARY.md#focal-plane) and the clutter in the 21 Fourier modes
(spatial frequencies) below the cut-off $`k_c`$ along that line. Two claims of the appendix need
two lateral dimensions: `D1-null-cost-patch` (the clutter null costs 0.238 dB on a
20 × 20 mm patch) and `C4-boundary-precision` (an edge of finite length). Stage 1 is point
sources only. Nothing in the 1-D arithmetic is edited: every 2-D module is a sibling with the
same call surface, and the one-row case of the 2-D modules is the 1-D harness (section 5,
test a).

---

## 1. Geometry

- **Aperture.** `array.shape: disc` — `n_elements` positions drawn uniformly over a disc in
  the $`z = 0`$ plane, normals $`+z`$, diameter $`2z\tan(\arcsin \mathrm{NA}) = 25.16`$ mm at
  [NA](../GLOSSARY.md#numerical-aperture-na) 0.30 and 40 mm
  (`geometry/array2d.py::random_sparse_disc`). A disc is what the appendix's count
  $`N = A \cdot \pi \cdot k^2`$ assumes: the two-way transfer support of a circular aperture (the
  spatial frequencies it passes, transmit and receive together) is the disc
  $`\lvert k \rvert \le k_{\max} = 2\,\mathrm{NA}/\lambda`$, with $`\lambda`$ the
  [wavelength](../GLOSSARY.md#frequency-and-wavelength). `array.shape: square` (side = the same
  diameter) is kept as an arm (a variant run alongside the reference); its support is the square
  $`\lvert k_x \rvert, \lvert k_y \rvert \le k_{\max}`$. With 128 elements the mean spacing is
  2.0 mm $`= 2.6\,\lambda`$: sparse, unlike the 1-D line ($`\lambda/4`$).

- **Patch.** Sources on a `scene.roi_mm` × `scene.roi_mm` square (20 × 20 mm) centred on the
  axis in the plane $`z`$ = focal depth (40 mm). Quadrature nodes (the grid of points on which the
  operator, the clutter and the evidence map are evaluated) are cell-centred at
  `operator.quadrature_um` = 100 µm: $`200 \times 200 = N = 4\cdot10^{4}`$ nodes, flattened
  row-major ($`y`$ is the slow index). A zero-width axis is one row; then the operator, the
  clutter modes, the [evidence map](../GLOSSARY.md#evidence-map-and-gate) and the fit are the
  1-D ones.

- **Steering** (each element's response to a point source) is unchanged (`forward/steering.py`:
  exact path, $`1/r`$, obliquity). A point source is still an outer product, so E.7 (rank 1
  through any [per-element screen](../GLOSSARY.md#skull-screen-per-element-gain)) holds.

- **[Primitive](../GLOSSARY.md#feature-primitive).** `Centroid2D(x, y, amplitude, level)`;
  `Operator2D.K`, `dK_dx`, `dK_dy` are analytic,
  $`d \ln a_m/dx_c = (-ik - 2/d_m)(d_c/d_m) + n_c/(d \cdot n)`$. Gains are a constant
  per-element screen (the smooth spatially varying screen of step 4 is not carried to 2-D yet).

- **Width.** The two-way FWHM (full width at half maximum) is measured along four lateral
  directions through a point and the largest is "the local $`w`$"
  ([two-way width](../GLOSSARY.md#two-way-width-w-resolution-cell); `forward/psf2d.py`).
  Expected on axis for a filled disc: $`1.029\,\lambda z/D = 1.26`$ mm (line aperture, measured
  in 1-D: $`0.886\,\lambda z/D = 1.084`$ mm).

---

## 2. Clutter in two dimensions and what the mode count predicts

The clutter field is synthesised, as in 1-D, from the real Fourier modes of the operator's
*periodic* quadrature grid with $`\lvert k \rvert \le k_c`$, $`k = (i/L_x, j/L_y)`$
(`forward/clutter2d.py`). On the 20 mm patch that is the lattice points with
$`i^2 + j^2 \le (0.18 \cdot 20)^2 = 12.96`$: **37 modes** (1 constant + 18 cos/sin pairs),
against the continuum count $`A \cdot \pi \cdot k_c^2 = 40.7`$ the appendix rounds to 41. The
whitener (the step that applies the null) is the existing `Whitener` built by
`from_clutter_basis` from the 37 responses (`estimator/whiten2d.py`); the null is exact by
construction, as in 1-D.

The appendix's argument (D.1): the signal occupies $`N_s = A \cdot \pi \cdot k_{\max}^2 = 763`$
modes (765 with $`k_{\max}`$ rounded to 0.78), the clutter $`N_c = 41`$ of them, so the null
removes the fraction $`N_c/N_s = (k_c/k_{\max})^2`$ = 5.3 % of the signal subspace:
$`-10\log_{10}(1 - N_c/N_s)`$ = **0.238 dB**, for any patch area. With the 37 modes the harness
actually has: **0.216 dB**. In 1-D the same ratio is $`k_c/k_{\max}`$ = 23 %, 1.14 dB, and the
measured on-axis loss is 3.4 dB.

That argument is exact for a signal spread evenly over the signal subspace. A point source is
not, in two ways (both **expected**, section 7 measures them):

1. *The transfer function is peaked at $`k = 0`$.* For a filled disc the two-way transfer
   function is the autocorrelation of a disc, 4× its mean at $`k = 0`$. The share of a point
   response inside $`\lvert k \rvert \le k_c`$ is then 17.2 % on axis, **0.82 dB**, not 5.3 %
   (square aperture: 13.6 %, 0.64 dB).

2. *Off axis the band empties.* In the
   [raw matrix](../GLOSSARY.md#transmit-receive-matrix) the clutter sheet is a specular
   (mirror-like) reflector: entry $`(m, q)`$ of a band-limited sheet response comes from the
   neighbourhood of the midpoint of elements $`m`$ and $`q`$, and a point source at $`r_0`$ lies
   in the clutter span (the set of patterns the clutter can take) only through the pairs whose
   midpoint is within $`\rho_F = k_c \cdot \lambda \cdot z/2 = 2.77`$ mm of $`r_0`$.
   ($`k_c`$ is $`1/\sqrt{\lambda z}`$ at this [operating point](../GLOSSARY.md#operating-point),
   so $`\rho_F`$ is also the Fresnel-zone radius: about 2.5 clutter modes matter to any one
   source.)

   For elements uniform on a disc of radius $`R = 12.6`$ mm the density of midpoints falls with
   $`\lvert r_0 \rvert`$ as the same disc autocorrelation and is zero beyond $`R`$. So the loss
   map is a cone: 0.82 dB at the centre, about 0.40 dB 5 mm out, 0 at the corners
   (14.1 mm $`> R`$).

Averaged over the 20 × 20 mm patch the cone gives a lost power fraction of 5–6 %,
**0.22–0.26 dB**: the quoted figure, but by a different route. The mean is
$`\pi \cdot \rho_F^2/A_{\mathrm{patch}}`$ times the share of midpoints the patch covers, so it is
**not** independent of the patch size, as $`(k_c/k_{\max})^2`$ is: expected 0.5 dB at 10 mm,
0.10 dB at 30 mm, 0.06 dB at 40 mm, and roughly $`\propto k_c^2`$ at fixed size.

A sparse aperture adds a floor everywhere of about $`N_c`$ over the number of distinct Tx–Rx
pairs, $`-10\log_{10}(1 - 37/(M(M+1)/2))`$ for $`M`$ elements: 0.31 dB at 32 elements, 0.08 at
64, 0.02 at 128. The independent review's reduced probe (32–96 elements) gave 0.38–0.42 dB
patch-averaged and 0.83–0.90 dB on axis; those are predictions too.

Limits of this clutter model, carried over from 1-D and more visible here: the field is
periodic on the patch (a band-limited field that is not periodic needs more modes: the patch
is only 3.6 cycles wide), and there is no clutter outside the patch.

---

## 3. Detection cost and the matrix-free scheme

At $`N = 4\cdot10^{4}`$ and 128 × 128 elements a dense node Gram (the matrix of overlaps between
every pair of node responses) is 25.6 GB and is never formed.

- **Steering tables.** $`A_{\mathrm{tx}}`$, $`A_{\mathrm{rx}}`$: $`(M, N)`$ complex, 82 MB each
  (one table when Tx and Rx share an aperture and no gains), built in node chunks.

- **Numerator.** The residual $`r`$ is already nulled, so, with $`\Pi`$ the projector that applies
  the null and $`E_j`$ the point response at node $`j`$,
  $`\langle \Pi E_j, r \rangle = \langle E_j, r \rangle = a_j^{H} r\, \overline{b_j}`$: one
  $`(M \times Q) \cdot (Q \times N)`$ product and a column-wise sum — $`6.5\cdot10^{8}`$ complex
  multiply-adds.

- **Denominator.**
  $`\lVert \Pi E_j \rVert^2 = \lvert a_j \rvert^2 \lvert b_j \rvert^2 - \sum_k \lvert C_{jk} \rvert^2`$,
  $`C_{jk} = \langle B_k, E_j \rangle`$ the clutter coefficients, an $`(N \times 37)`$ table
  built once per (operator, whitener): 37 products of the numerator's size. No cancellation
  problem for a centroid (at most ~20 % of its energy is in the span; an edge is another matter,
  section 8).

- **Ranking and exact re-scoring.** The map uses the *base* clutter columns only. When the
  null has been extended ([leak projection](../GLOSSARY.md#leak-and-leak-projection),
  accepted-gain projection: up to hundreds of columns) the map is a ranking, not the evidence:
  its 64 highest local maxima (8-neighbourhood) are re-scored exactly,
  $`\lvert \langle \Pi E_j, r \rangle \rvert / (\lVert \Pi E_j \rVert\, \sigma)`$ with the full
  projector applied to the node's own response ($`\sigma`$ the noise level), and detection reads
  only those 64 values. For an unextended null the ranking is already exact and re-scoring
  changes round-off only.

- **Isolation** is the 1-D rule with Euclidean distance: no same-kind peak above −6 dB in the
  annulus 1.5–3 $`w`$. Expected consequence in 2-D: the annulus holds ~60 independent cells
  instead of ~5, so a source within ~1.5 dB of the gate meets a noise rival ~10 % of the time
  (1 % in 1-D). The noise-only peak is also higher ($`\approx \sqrt{\ln 765}\,\sigma`$ = 8.2 dB
  against 6.6 dB).

- **Cost** (expected; measured figures in section 7): whitener $`\approx`$ 37 responses + 37
  coefficient products $`\approx 5\cdot10^{10}`$ multiply-adds, seconds; evidence map
  $`\approx`$ 0.1 s; a fit $`\approx`$ 150 projections of a 16 384-vector on 37 columns.

---

## 4. Fit, bound, peel

- **Fit.** Profile likelihood
  $`J(x, y) = \lvert \langle t, r \rangle \rvert^2/\lVert t \rVert^2`$, $`t = \Pi K(x, y; A = 1)`$:
  bounded scalar searches along $`x`$ then $`y`$ (twice) on the candidate node $`\pm 2\,dx`$,
  widened once on a bound, then a Newton polish on the analytic score vector
  $`s_c = \operatorname{Re}[\overline{\hat{A}} \langle \partial_c t, r - \hat{A} t \rangle]`$
  with a central-difference Hessian, to a normalised score below $`10^{-9}`$ on each axis. With
  one free axis this is `fit.py` step for step.

- **Bound.** Fisher matrix of $`(x, y)`$ with the complex amplitude profiled out:
  $`I_{cd} = (2/\sigma^2) \cdot \operatorname{Re}\langle \Pi_t \partial_c K, \Pi_t \partial_d K \rangle`$;
  the per-axis bound (the [Cramér-Rao bound](../GLOSSARY.md#cramér-rao-bound-crb), CRB) is
  $`\sqrt{(I^{-1})_{cc}}`$, which includes the cost of not knowing the other coordinate
  (`metrics/crb2d.py`). $`y`$ is a *real* parameter: it must not be projected out as a complex
  direction.

- **[Peel](../GLOSSARY.md#peel-greedy-peel).** `peel2d.peel` is `peel.peel` for centroids:
  gate, strongest isolated, fit, residue rule (a candidate within $`3\,w`$ of an accepted feature
  stops the peel), subtract through the same projector. Not in stage 1: split guard,
  [joint refit](../GLOSSARY.md#joint-refit), accepted-gain projection, blobs and edges (each
  raises `NotImplementedError`).

- **Scene.** `generate_scene_2d`: levels with amplitude 12 nm times $`\gamma^{\ell}`$ (the
  [contrast decay](../GLOSSARY.md#contrast-decay-per-level-γ) $`\gamma`$ to the power of the level
  $`\ell`$), positions by random sequential placement with pairwise distance
  $`\ge 6 \max(w(r_i), w(r_j))`$ and at least `margin_w` times $`w`$ from the patch edge, $`w`$
  the local measured width. A 20 mm patch holds at most 5 primitives under that rule at
  $`w \approx 1.3`$ mm (four corners and the centre). Depth is `ell_realised` with Euclidean
  distance (within $`w/10`$ of an unclaimed truth).

- **[SNR](../GLOSSARY.md#signal-to-noise-ratio-snr-and-aggregate-snr-ρ).** Unchanged:
  $`\sigma`$ is solved from the matched-filter output (the correlation of the data with the
  expected response) of the level-0 primitive alone against its unit-norm nulled model.

---

## 5. Acceptance, fixed in advance

Tests (`tests/test_operator2d.py`, `tests/test_peel2d.py`):

- (a) a collinear aperture with a one-row grid reproduces the 1-D `Operator.K`, `dK_dx`, the
  clutter modes, the projections, the evidence map, and the positions of a peel of the same
  data, to $`10^{-10}`$ (relative; positions `rtol = atol = 1e-10` in µm);

- (b) band-limited 2-D clutter is nulled to $`10^{-12}`$; a lone centroid at 60 dB attains its
  bound with rms/CRB $`\le 1.10`$ on each axis and no [bias](../GLOSSARY.md#bias) beyond
  3 standard errors;

- (c) on a 50 × 50 grid the matrix-free map equals brute-force evidence, and with a
  leak-extended null the detection after top-64 re-scoring equals brute-force detection;

- (d) the existing suite still ends `226 passed` and `git diff main` touches no existing file
  except the two registry lines in `experiments/library.py`.

Experiment `E14_null_cost_2d` (`experiments/null_cost2d.py`, `configs/experiments/E14_null_cost_2d.yaml`):

- **Statistic.**
  $`f_j = \sum_k \lvert \langle B_k, E_j \rangle \rvert^2 / \lVert E_j \rVert^2`$, the power
  fraction of a unit point response at node $`j`$ removed by the null, on the ungained geometry.
  The judged number is the patch-averaged cost $`-10\log_{10}(1 - \operatorname{mean}_j f_j)`$
  over all $`N`$ nodes, averaged over 24 aperture draws (layout seeds 0–23), with the 95 %
  interval over draws.

- **[Verdict](../GLOSSARY.md#claim-ledger-and-verdicts).** `D1-null-cost-patch` agrees if
  $`\lvert \text{measured} - 0.238 \rvert \le 0.1`$ dB, i.e. 0.138–0.338 dB. (The review's
  falsifying result, "above 0.34 dB", is the upper edge.)

- **Also reported, never judged:** the on-axis cost, the four corners, map percentiles, the
  mean of per-node dB and the sensitivity-weighted mean; one-axis arms (each varying one
  setting) around the reference [cell](../GLOSSARY.md#seed-and-cell) in patch size (10–40 mm),
  $`k_c`$ (0.09–0.36 cycles/mm), element count (32–256), aperture shape, element gains
  (log-normal 0.3) and quadrature step; the formula at each cell.

- **Ladder.** 5 levels at $`\gamma = 0.5`$, $`\rho_{\mathrm{agg}} \in \{20, 26, 32, 38\}`$ dB
  (the aggregate SNR), 8 seeds per cell, greedy peel, gate 14 dB. If each level costs 6.02 dB
  (the [octave rate](../GLOSSARY.md#octave-rate-db-per-level)) the mean depth is 1.5, 2.5, 3.5,
  4.5; at 12.04 dB it would be 1.0, 1.5, 2.0, 2.5. Judges no claim (32 scenes).

---

## 6. What "the same call surface" means

| 1-D | 2-D sibling |
| --- | --- |
| `forward/operator.py::Operator` | `forward/operator2d.py::Operator2D` |
| `forward/primitives.py` (`Centroid`, `Scene`, `generate_scene`) | `forward/primitives2d.py` (`Centroid2D`, `Scene2D`, `generate_scene_2d`) |
| `forward/clutter.py` (`band_modes`, `sample_field`) | `forward/clutter2d.py` |
| `forward/psf.py::measure_psf` | `forward/psf2d.py::two_way_width` |
| `geometry/array.py::random_sparse` | `geometry/array2d.py::random_sparse_disc`, `random_sparse_square` |
| `estimator/whiten.py` (`clutter_basis`, `build_whitener`) | `estimator/whiten2d.py`, through the same `Whitener` / `from_clutter_basis` |
| `estimator/detect.py`, `fit.py`, `peel.py` | `estimator/detect2d.py`, `fit2d.py`, `peel2d.py` |
| `metrics/crb.py`, `metrics/depth.py` | `metrics/crb2d.py`, `metrics/depth2d.py` |
| `experiments/forward_data.py`, `ladder.py` | `experiments/forward_data2d.py`, `ladder2d.py` |

`configs/patch2d_2mhz_na030.yaml` carries `geometry.dim: 2` and `array.shape`; nothing is
added to `base.yaml`.

---

## 7. Measured

Everything here ran on the Linux box from branch `track/twod`, one BLAS thread per process.
The E14 figures are a **[development run](../GLOSSARY.md#development-run)**
(`~/work/twod/out/2557e3901c86`, asterism 0.3.0), not an official result: the official run is
the lead's, after the merge.

### 7.1 Acceptance tests — verified

`tests/test_operator2d.py` (23 tests) and `tests/test_peel2d.py` (11 tests), 12 s together.

- **(a)** The one-row case is the 1-D harness *bit for bit*, not merely to $`10^{-10}`$: with
  the 128-element collinear aperture, its screen and the 60 mm row at 50 µm, `K`, `dK_dx`, the
  whitener basis and $`\Pi K`$ differ from the 1-D ones by exactly 0, the evidence map by
  $`7\times10^{-16}`$ (relative), and a peel of the 3-level ladder of `test_peel.py` gives the
  same three positions at 72 dB (residue stop) and at 48.3 dB (gate) with
  $`\max \lvert \Delta x \rvert = 0`$ µm.

- **(b)** Band-limited clutter on a patch is nulled to $`8\times10^{-16}`$ (bar $`10^{-12}`$). A
  lone centroid at 60 dB, 400 seeds, 32 elements, 20 mm patch: rms/CRB = **0.992 on $`x`$,
  1.030 on $`y`$** (bar 1.10), bias 0.004 and 0.009 µm against a standard error of 0.02.

- **(c)** On the 50 × 50 grid the matrix-free map equals brute force to $`3.7\times10^{-9}`$ of
  the peak and the re-scored peaks to $`2\times10^{-15}`$; with a leak-extended null
  ([calibration error](../GLOSSARY.md#calibration-pilots-and-the-calibration-error)
  $`\varepsilon_{\mathrm{cal}} = 1.9\times10^{-3}`$, two iterations, 37 $`\to`$ more than 111
  columns) the detection after re-scoring is the brute-force detection at each of three peel
  steps.

  The $`3.7\times10^{-9}`$ is not the scheme's: it is what one pass of the projector leaves of
  the clutter in the residual (the map uses $`\langle E_j, r \rangle`$, brute force
  $`\langle \Pi E_j, r \rangle`$); a second pass brings the two to $`5\times10^{-16}`$. See 7.5
  on why the clutter is that large.

- **(d)** The suite ends `260 passed` (226 + 34). `git diff main...HEAD` adds files and two
  lines to `experiments/library.py`; no existing arithmetic is touched.

### 7.2 The operating point at full size — measured (layout seed 0)

128 elements on the 25.2 mm disc, 20 × 20 mm at 100 µm ($`4\cdot10^{4}`$ nodes, 37 clutter
modes).

- Local width (largest of four cuts): **1323 µm on axis** (cuts 1238–1323; filled disc 1260),
  1361–1430 µm at the middles of the patch edges, 1468–1510 µm at the corners. Other layouts:
  1341 and 1396 µm on axis.

- Sensitivity: −0.8 to −1.0 dB at the edge middles, −1.6 to −1.8 dB at the corners.
  [Sidelobe](../GLOSSARY.md#point-spread-function-and-sidelobes) floor on the cuts: −30 to
  −38 dB.

- Cost on a loaded machine: assembling a seed 4.1 s (the whitener is most of it), the
  coefficient table 3.8 s, an evidence map 0.19 s, a whole 4-level seed 9.2 s.

### 7.3 E14, the null cost — measured; `D1-null-cost-patch` is refuted at the fixed tolerance

Reference cell: 24 aperture draws, ungained. Intervals are 95 % over draws.

| statistic | dB | interval |
| --- | --- | --- |
| **patch-averaged cost (judged)** | **0.376** | 0.373 – 0.379 |
| quoted (D.1) | 0.238 | agrees within $`\pm 0.1`$: 0.138 – 0.338 |
| on axis | 0.880 | 0.853 – 0.906 |
| worst corner / best corner | 0.232 / 0.121 | 0.212 – 0.253 / 0.114 – 0.129 |
| map: 5 % / median / 95 % / max | 0.082 / 0.333 / 0.818 / 0.923 | |
| mean of per-node dB; sensitivity-weighted mean | 0.382; 0.394 | |

The measured cost is **0.138 dB above the quoted figure** (the lost power is 8.3 % of a point
response, not 5.3 %), outside the tolerance by 0.038 dB, twelve half-widths of the interval.

The mode count alone gives 0.238 dB with the appendix's counts (40.7 of 763), 0.216 dB with the
37 modes the periodic patch has, and 0.24 / 0.20 / 0.16 dB if the signal count is the measured
number of eigenvalues of the point-response Gram above $`10^{-2}`$ / $`10^{-4}`$ / $`10^{-8}`$ of
the largest (679 / 811 / 1002; the largest eigenvalue is 4.6× the even share). Radial profile of
the cost, in dB at 0.9, 2.7, 4.4, 6.2, 8.0, 9.7, 11.5, 13.3 mm from the axis: 0.86, 0.78, 0.64,
0.48, 0.31, 0.22, 0.14, 0.11. In practice a point source on this patch loses 8.3 % of its power
to the null rather than the 5.3 % the appendix budgets, and no way of counting modes tried here
reproduces that loss.

One-axis arms (patch-averaged cost; the reference value of each arm is in bold):

| arm | values | patch mean, dB | on axis, dB | note |
| --- | --- | --- | --- | --- |
| patch side, mm | 10, 15, **20**, 30, 40 | 0.566, 0.479, **0.376**, 0.328, 0.320 | 0.77, 0.83, 0.88, 1.21, 1.63 | worst corner 0.07, 0.12, 0.23, 1.31, 5.74; formula 0.238 at every size |
| $`k_c`$, cycles/mm | 0.09, 0.135, **0.18**, 0.27, 0.36 | 0.094, 0.214, **0.376**, 1.015, 1.777 | 0.25, 0.53, 0.88, 2.16, 3.68 | 1.81, 1.77, 1.74, 1.72, 1.73 × the formula with the grid's count |
| elements | 32, 64, **128**, 256 | 0.693, 0.434, **0.376**, 0.359 | 1.20, 0.93, 0.88, 0.87 | minus the pair floor (0.316, 0.078, 0.020, 0.005): 0.377, 0.356, 0.356, 0.354 |
| aperture | **disc**, square | **0.376**, 0.343 | 0.88, 0.69 | |
| element gains | **none**, log-normal 0.3 | **0.376**, 0.387 | 0.88, 0.89 | |
| quadrature, µm | 200, **100** | 0.376, **0.376** | 0.879, 0.880 | converged |

Every variant of the 20 mm cell — the other two averages, the gained aperture, the square
aperture, 256 elements — is above 0.338 dB.

### 7.4 E14, the ladder — measured (32 scenes; judges nothing)

5 levels, $`\gamma = 0.5`$, gate 14 dB, greedy peel, 8 seeds per $`\rho`$, the full-size
operating point.

| $`\rho_{\mathrm{agg}}`$, dB | 20 | 26 | 32 | 38 |
| --- | --- | --- | --- | --- |
| mean depth (sd) | 1.50 (0.53) | 2.38 (0.52) | 3.50 (0.53) | 4.25 (0.46) |
| expected at 6.02 dB per level | 1.5 | 2.5 | 3.5 | 4.5 |
| expected at 12.04 dB per level | 1.0 | 1.5 | 2.0 | 2.5 |

The slope of mean depth on $`\rho`$ gives **6.40 dB per level** (seed-bootstrap interval
5.78–8.00): the 1-D rate carries over and 12.04 dB is excluded. The primary estimator of the 1-D
runs (50 % crossings per level) is inconclusive here by its own rule (two crossings; it needs
three). In practice each finer level costs about as much signal-to-noise ratio in two dimensions
as in one, not the 12.04 dB of the appendix's formula.

The quarter level missing at 38 dB is the gate: of the eight level-4 sources, three are under it,
two are stopped by the isolation rule at 14.5 and 14.6 dB, one is found 238 µm from the truth
(2-D bound 117 µm; $`w/10`$ is 132 µm) and two are correct. Over the 32 scenes the isolation rule
stops the peel four times, always on a source at 14.3–15.0 dB (expected in section 3), and all
three "[false features](../GLOSSARY.md#false-feature)" are true sources located 153–238 µm off at
14–15 dB; there is no spurious detection. Located peels sit at rms error / CRB of 1.20 ($`x`$)
and 0.86 ($`y`$), $`n = 93`$.

### 7.5 Where the expectations of sections 2–3 failed, and one that needs the owner

- **The patch mean.** Expected 0.22–0.26 dB from the cone of specular midpoints; measured
  0.376. The cone is there — 0.88 dB on axis against 0.82 expected (square: 0.69 against 0.64),
  falling outward — but the measured profile sits a roughly uniform 0.10–0.18 dB above it and
  does not reach zero at the corners (0.12–0.23 dB against 0.02). The independent review's
  reduced probe is confirmed instead: 0.38–0.42 dB patch-averaged and 0.83–0.90 dB on axis.

- **The patch size.** Expected to fall as $`1/\text{area}`$ beyond the aperture's footprint
  (0.10 dB at 30 mm, 0.06 at 40 mm); measured 0.33 and 0.32, with the on-axis cost *rising* with
  the patch (0.77 $`\to`$ 1.63 dB) and the corners of the 40 mm patch at 5 dB. The formula's
  independence of the area is not what is measured either (0.57 dB at 10 mm, 0.32 at 40 mm).

- **Confirmed:** the sparse-aperture floor ($`N_c`$ over the distinct Tx–Rx pairs) accounts for
  the whole dependence on the element count; the cost scales with $`k_c`$ as the mode count does,
  at 1.7–1.8 × its value; the ladder; the frequency of isolation stops.

- **The clutter is 140 dB above the level-0 source in the raw matrix** (measured, every
  seed), against 68 dB in 1-D (measured: 64–72 dB over eight draws). The 72 dB between them is
  the convention, not physics: the clutter is a displacement *density* integrated over the
  patch in µm², a centroid's 12 nm is a strength, and a second dimension multiplies the
  specular zone by another $`\sqrt{\lambda z/2} = 3{,}924`$ µm. With an exact null this costs
  only round-off (7.1 c).

  It makes every 2-D experiment with $`\varepsilon_{\mathrm{cal}} > 0`$ meaningless until the
  owner says how an 8 nm clutter and a 12 nm source are to be compared on a patch: by the 1-D
  scaling (leak $`\approx \varepsilon \times`$ clutter) a $`1.9\times10^{-3}`$ gain error would
  leak clutter some 85 dB above the source (expected, not measured).

### 7.6 Exploratory, after the run — not part of E14

Two questions put to the loss map afterwards (`experiments/probes/null_cost2d_probe.py`, one
aperture layout unless stated, 200 µm quadrature). They say how to read 7.3, and neither was
fixed in advance.

- *Which null directions carry the cost.* On the 20 mm patch the 37 clutter responses are
  well conditioned (singular values, the strengths of their independent directions, 1 to 0.2 of
  the largest): no weak direction is involved, and dropping the three weakest moves the patch
  mean from 0.368 to 0.354 dB.

  On the 40 mm patch the 161 singular values decay continuously to $`3\times10^{-5}`$; nulling
  only those above 0.3 / 0.1 / 0.01 of the largest (41 / 62 / 106 directions) costs
  0.12 / 0.15 / 0.23 dB patch-averaged and 0.02 / 0.04 / 0.10 dB at a corner, against 0.32 and
  4.7 dB for all 161. The cost of a large patch is therefore the cost of nulling directions the
  clutter barely excites — which the hard projector must do while the clutter is 140 dB above
  the source.

- *Is 0.376 dB an artefact of the clutter field's sharp edge at the patch boundary?* No. With
  the 37 modes tapered to zero over the outer 1 / 2 / 4 mm of the 20 mm patch (raised cosine,
  six draws) the cost at the corners and edge middles falls from 0.17 and 0.27 dB to 0.02 dB
  — so those *were* the edge — but the patch mean goes to 0.394 / 0.402 / 0.417 dB (untapered
  $`0.376 \pm 0.005`$) and the on-axis cost to 0.87 / 0.90 / 0.97 dB (0.85): the taper moves the
  loss inward, it does not remove it.

  On the 40 mm patch the same tapers take the corner from 5.2 dB to 2.1 / 0.24 / 0.17 dB and
  leave the patch mean at 0.35 / 0.33 / 0.33 dB (0.325) and the on-axis cost at 1.5–1.6 dB. Why
  the specular-cone estimate of section 2 is a third too low off axis is not established (it is
  paraxial; the patch reaches 30° off the aperture's edge).

---

## 8. Stage 2 — edges of finite length: what it needs

- **A definition of a 2-D edge.** The 1-D edge is $`\operatorname{erf}((x - x_0)/\sqrt{2}\sigma)`$
  over the whole ROI (region of interest). In the plane it needs: a straight segment of length
  $`L`$ with centre $`r_0`$ and normal $`\hat{n}`$ (an angle); the profile across it (erf of the
  signed distance, width $`\sigma`$); what happens at its ends (a hard cut is two corners, i.e.
  two point-like features that detection will find first; a taper adds a length scale) and on
  its far side (a half-plane step has infinite support: in 1-D the step runs to the ROI ends and
  its DC part, its constant level, is the $`k = 0`$ clutter mode). A closed region boundary (a
  blob's rim) avoids both. The appendix gives none of this.

- **Its parameters and nuisances.** Position is the offset along $`\hat{n}`$; the orientation is a
  new nuisance (a parameter that must be fitted but is not itself wanted) that couples to
  position at the ends; length and the two end positions are others. C.3.1's parity argument
  (width and contrast odd, position even) must be re-derived for a segment: it holds across the
  edge, not along it.

- **The SNR of an edge.** C.3 writes $`\sigma_e = C_e \cdot w/(\rho \cdot \sqrt{L/w})`$. Either
  $`\rho`$ is the matched-filter SNR of one resolution cell of the edge (then the whole edge has
  $`\rho \cdot \sqrt{L/w}`$ and $`C_e`$ multiplies a per-cell quantity) or $`\rho`$ is the SNR of
  the whole edge (then $`\sqrt{L/w}`$ is a second gain). The two differ by
  $`\sqrt{L/w} = 3`$ at 10 mm. The harness convention (equal raw energy at the on-axis reference
  for every kind) is a third. Stage 2 has to report $`C_e`$ under each.

- **The null.** A straight step is a line in $`k`$-space (the space of spatial frequencies)
  through the origin along $`\hat{n}`$, so most of its energy is in $`\lvert k \rvert \le k_c`$
  (1-D: 99.7 %, a 17–25 dB loss). $`\lVert S \rVert^2 - \lVert B^{H} S \rVert^2`$ is then a
  cancellation and the matrix-free denominator of section 3 is not usable: extended kinds need
  exact norms for the re-scored peaks (direct projection of the template) and a ranking map
  from an FFT convolution of the point evidence with the template profile.

- **Quadrature.** 100 µm is twice the 1-D edge $`\sigma`$ (the 1-D operator refuses spacing
  $`> \sigma`$: 1.4 % lattice ripple at 100 µm). A 50 µm grid is $`1.6\cdot10^{5}`$ nodes, 330 MB
  per steering table; or the template is integrated on a local strip.

- **The test.** `C4-boundary-precision`: fit from within $`w`$ of the truth for $`L`$ = 2.5–20 mm
  and check the $`L^{-1/2}`$ exponent to 0.05 before quoting any $`C_e`$.

---

## 9. Stage 3 — depth: what it needs

- Sources off the focal plane. Steering is already three-dimensional; the patch becomes a
  slab, $`N`$ grows by the number of depth planes (the axial two-way width at NA 0.30 is several
  mm, so tens of planes for a 10 mm slab at 100–200 µm), the tables grow with it and detection
  runs plane by plane.

- A third position parameter: $`\partial K/\partial z`$, a 3 × 3 Fisher matrix, an axial width
  for the separation rule, and an isolation rule in an ellipsoid.

- **Clutter in depth is the open modelling question.** The harness's clutter is a thin
  uniformly reflecting sheet at the focal depth. In a slab it is a volume field; its mode
  count is the lateral count times the number of resolvable depth slices, and whether it is
  band-limited at all in the raw matrix is the question the review put to the owner (in which
  data is the 8 nm clutter a smooth field). Stage 3 is blocked on that answer.
