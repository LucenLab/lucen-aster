# Full-wave skull track: design, validation, limits, first findings

Code: `src/asterism/fullwave/` (`helmholtz.py`, `skull.py`, `screen.py`, `broadband.py`),
experiment `E13_fullwave_screen` (`experiments/fullwave_seed.py`,
`configs/experiments/E13_fullwave_screen.yaml`), probes `experiments/probes/fullwave_checks.py`
(the validation numbers) and `experiments/probes/fullwave_broadband.py` (the depth gate).
Tests: `tests/test_helmholtz.py`, `tests/test_fullwave_skull.py`, `tests/test_fullwave_screen.py`,
`tests/test_fullwave_experiment.py`, `tests/test_fullwave_broadband.py`.

Throughout, "verified" means a test or a run on the Linux box produced the number; "expected"
and "inferred" mean it did not.

## 1. Why

The harness's forward model is free-space steering times one complex gain per element: a
point source at lateral position x puts `K[m, q] = g[m] a_m(x) * g[q] a_q(x)` into the Tx-Rx
matrix, with `a_m` the free-space term and `g` a per-element "screen" standing for the skull,
constant over an isoplanatic patch. The appendix needs a model error of 1.9e-3 for its p = 1
precision claim (C.3.3); the pilot calibration delivers about 2e-2 at 600 s (FINDINGS.md, E2). In a
real skull the aberration depends on the path, hence on x. This track measures how large a
patch one screen can serve, against a wave solver that does not assume the answer.

## 2. Equation and conventions

A heterogeneous fluid with sound speed c, density rho and amplitude absorption alpha
(nepers per length), at one frequency:

    div( (rho0 / rho) grad p ) + (rho0 / rho) k^2 p = -s,      k = omega / c - i alpha.

rho0 is the density of the reference cell `[0, 0]`, so in the reference fluid the Green's
function solves `(laplacian + k^2) G = -delta`. Conventions are those of
`forward/steering.py`: an outgoing wave is `exp(-i k r)` (time factor `exp(+i omega t)`), so
the free-space Green's function is `-(i/4) H0^(2)(k r)`, the complex conjugate of the
textbook `(i/4) H0^(1)(k r)`, and absorption makes `Im k` negative. Maps are indexed
`[ix, iz]`: axis 0 lateral, axis 1 depth; the array is on z = 0 and looks toward +z.

Steering's amplitude law is `cos(theta) / r`. In two dimensions the spreading is `1 / sqrt(r)`
and cannot be otherwise; the obliquity is reproduced: an element is the z-dipole
`(1 / (i k)) d/dz` of a monopole, whose far field is the monopole times `cos(theta)` with the
same phase (`greens(..., obliquity=True)`).

## 3. Discretisation

* **Weak form, symmetric matrix.** Stiffness and mass are assembled as bilinear forms on the
  nodes, so the matrix `A = K - M` is complex symmetric and `G(a -> b) = w_b^T A^-1 w_a` is
  reciprocal to roundoff by construction.
* **Stencils.** Stiffness is `a * (Cartesian five-point star) + (1 - a) * (rotated star)`, the
  rotated star being the gradient at each cell centre from its four corners; the mass of a
  node is spread over the node (c), its four edge neighbours (d) and its four diagonal
  neighbours (e = (1 - c - 4d) / 4). `five_point`: a = 1, c = 1. `nine_point`: a = 2/3,
  c = 2/3, d = 1/12, the classical fourth-order compact scheme (isotropic nine-point Laplacian;
  mass term `k^2 (1 + h^2 laplacian_5 / 12)`). No coefficient is fitted.
  The min-max coefficients of Jo, Shin and Suh (1996) were tried first and give 2.5e-3 at this
  sampling (they are optimised down to four points per wavelength); the design review's
  figure of 9.5e-4 is that of the fourth-order compact scheme, which is what is used.
* **Heterogeneity.** Density is averaged arithmetically on edges and at cell centres (flux
  continuity across a face that lies half-way between two nodes); the mass shared by two
  nodes is the mean of their `k^2 rho0 / rho`. In one dimension, of the symmetric variants
  tried (arithmetic, geometric or harmonic pair mass; a consistent-mass diagonal; harmonic
  density) this one has the smallest interface error, by a factor of two or more
  (`experiments/probes/fullwave_interface_1d.py`, second table).
* **PML.** Complex coordinate stretching `s = 1 - i beta (depth / thickness)^3` on every side,
  beta set by a continuum round-trip reflection of 1e-10 at normal incidence; it enters as the
  anisotropic coefficients `s_z / s_x`, `s_x / s_z` and the mass factor `s_x s_z`, which keep
  the matrix symmetric. The medium is continued into the layer with its edge values. On a
  30 x 30 mm homogeneous grid a 20-cell layer leaves the Green's function where a 40-cell
  layer does to 1e-6 of the field (order 2, or 1e-6, does not).
* **Sources and receivers.** A point off the nodes uses cubic Lagrange weights on the 4 x 4
  nodes around it, the same on injection and on sampling. A unit node source of the compact
  scheme radiates `1 / (1 - (k h)^2 / 12)` too strongly (the scheme's consistent right-hand
  side is `(1 + h^2 laplacian / 12) s`); applying that operator to the source alone would
  break the symmetry, so its far-field value multiplies every Green's function instead. It is
  one scalar and cancels in every ratio of two fields on the same grid, which is all the
  experiment uses. The obliquity source is a fourth-order central difference in z.
* **Solve.** `scipy.sparse.linalg.splu` with COLAMD ordering, factorised once per medium and
  frequency, one pair of triangular solves per source. `periodic_x` replaces the lateral PML
  by a periodic wrap (a line of sources is then a plane wave: used for slab transmission).

Cost, verified (one thread): 700 x 450 nodes plus PML = 363,340 unknowns, 64 M non-zeros in
L + U, 4.0 s to factorise and 8.8 s for 128 sources on a lightly loaded machine; the same
voxels at 50 um, 1,453,360 unknowns, 8.5 GB peak, about 2 minutes per medium on a loaded one.

## 4. The synthetic skull

Three layers (outer table, diploe, inner table) between four interfaces; the local thickness
is `T0 (1 + s_T u(x))` and each interface carries its own roughness `r_i(x)`; `u` and the `r_i`
are independent Gaussian random functions with Gaussian autocorrelation, drawn as Fourier
series in a fixed order so that the same seed gives the same skull on any grid.

| quantity | value | source |
|---|---|---|
| cortical bone | 2800 m/s, 1850 kg/m^3, 4 dB/cm at 500 kHz | Aubry et al., JASA 152, 1003 (2022), Table I (checked against the open-access text) |
| trabecular bone | 2300 m/s, 1700 kg/m^3, 8 dB/cm at 500 kHz | same table |
| layer proportions | 1.5 : 4 : 1 | that paper's multi-layer benchmark (6.5 mm in total); kept for 2.5 and 4 mm: an assumption |
| absorption at 2 MHz | 18.4 and 36.8 dB/cm | f^1.1 from 500 kHz: the appendix's own exponent (D.3) |
| fluid on both sides | 1540 m/s, 1000 kg/m^3, lossless | the harness's medium |
| standoff of the outer surface | 5 mm | assumption (scalp and coupling) |
| thickness variation | 5 % rms, FWHM 3.3 mm | assumption, sized to the aberration literature (below) |
| interface roughness | 50 um rms, FWHM 1 mm, on each interface | assumption |

The assumptions were sized so that the arrival-time aberration is of the order measured
through skull bone: 31 and 45 ns rms with a correlation length near 3.3 mm on castings of
temporal bone (Ivancevich et al., IEEE Trans. UFFC 2006-2009; figures from abstracts found
by a web search, not checked against the papers). What the skulls of the development run
actually produce is in section 7.

**Voxelised, and why.** A node belongs to the layer its centre lies in, so every face sits
half-way between two rows of nodes. A one-dimensional prototype of the scheme
(`experiments/probes/fullwave_interface_1d.py`: normal incidence, 2.5 to 6.5 mm slabs,
verified) gives a transmission error of 0.7 to 1.3 % with the faces there, and 3 to 13 % when
a face is placed elsewhere in a cell by averaging the two materials on the node and edge
grids (0.6 to 2.7 % at 50 um): at 7.7 points per wavelength a cut cell is not small. The price of voxelising: each interface is rounded to the 100 um
lattice, which adds 29 um rms to its roughness (58 um instead of 50). A finer solver grid does
not re-draw the skull: `skull.refine` copies each voxel onto 2 x 2 finer nodes, so both grids
solve the same medium and the comparison measures the solver alone.

## 5. The screen fit and what is reported

`fit_screen(G_true, G_ref, patch_index)`: for each patch, the least-squares gain
`g_m = sum_x conj(G_ref) G_true / sum_x |G_ref|^2`, and for each point the two-way error

    eps_K(x) = || a a^T - b b^T ||_F / || a a^T ||_F,   a = G_true[:, x],  b = g * G_ref[:, x]

(between sqrt 2 and 2 times the one-way relative error; computed without forming the
matrices and without cancellation). Per point it also returns the amplitude part (true
phases, model magnitudes), the phase part (the reverse), `eps_scaled` (one free complex
amplitude per point) and, when the lateral derivative of the reference is supplied,
`eps_registered` (amplitude and position both free: the error a fit of the source's position
cannot absorb as a bias).

E13 uses two references: **free-space** (the homogeneous fluid on the same grid: the harness's
model as coded; dispersion and source discretisation cancel) and **plate** (the same skull
with its randomness switched off: what a steering model that knows the nominal plate would
leave). And two layouts: **centred** (one patch on the axis) and **tiled** (the whole 60 mm
ROI tiled, averaged over all points). Patch sizes 0.2 to 60 mm; ROI points every 100 um.

## 6. Validations

Tolerances were fixed before the first run of each test, with two exceptions: the
Green's-function amplitude tolerances were set after a first comparison exposed the source
normalisation above (they are derived from the scheme's error terms, not from the measured
values), and the 1.5 % pin on the 100 um slab figure is after the fact. Numbers are from
`experiments/probes/fullwave_checks.py`, which calls the functions the tests assert on.

| check | tolerance | measured | verdict |
|---|---|---|---|
| reciprocity, random lossy medium with density contrast, off-node points (nine-point / five-point / periodic) | 1e-10 | 3.0e-15 / 2.2e-15 / 5.7e-15 | pass |
| reciprocity of the obliquity source against dipole reception | 1e-10 | 1.4e-15 | pass |
| reciprocity through a 4 mm layered skull at the operating point (8 elements x 8 ROI points) | 1e-10 | 8.0e-14 | pass |
| phase-velocity error at 7.7 points per wavelength, worst direction | < 1.5e-3 | 9.51e-4 (five-point: 2.92e-2) | pass |
| the solver's own wavenumber against the dispersion relation (axis, diagonal) | agree to 1e-4 | -9.510e-4 / -9.510e-4 and +1.506e-4 / +1.506e-4 | pass |
| Green's function against `(i/4) H0^(1)(k r)` (conjugated), plain, k r up to 287 | 9.5e-4 k r + 5e-3 (stated from the dispersion figure) | largest error 0.202; largest excess over 9.5e-4 k r: 6e-5 | pass |
| the same with the stencil's wavenumber along each ray, points on nodes | 5e-3 | 1.9e-3 (2.3e-3 on the 70 x 45 mm grid) | pass |
| the same, points off nodes / source off its node | 1.5e-2 | 1.15e-2 / 1.09e-2 (1.24e-2 / 1.14e-2 full grid) | pass |
| obliquity source against `-(1/4) H1^(2)(k r) cos(theta)` | 2e-2 | 1.45e-2 | pass |
| slab transmission at normal incidence, complex, 100 um: cortical 2.5 mm lossless / cortical 2.5 mm / cortical 6.5 mm / trabecular 4 mm | 1e-2 | 1.34e-2 / 1.07e-2 / 9.2e-3 / 7.4e-3 | **two fail**, two pass |
| the same voxels at 50 um | 1e-2 | 2.6e-3 / 2.1e-3 / 1.7e-3 / 1.0e-3 | pass |
| explicit one-node inclusion against the Born product, strength `delta(k^2) h^2`, nothing fitted (monopole / obliquity elements) | 1e-2 | 2.9e-3 / 2.9e-3 | pass |

**The failed expectation.** At the working sampling the transmitted amplitude of a thin slab
comes out 1.1 to 1.3 % low (the phase is right to 1e-3 rad): the interface error of the scheme
is second order, with a constant that 7.7 points per wavelength does not make small. It falls
five-fold at 50 um. The two cases are strict-xfail tests, so they stay visible. What it does
to the experiment's quantity is measured directly by the refinement check of section 7, which
solves the same voxels at 50 um.

**A check that owes nothing to the solver.** For the flat slab the error has a closed-form
estimate: a plate of index n = c_bone / c_fluid makes the source look deeper,
`D_eff = D + t (n - 1)` (paraxial), so a source moved by dx tilts the true wavefront by
`k dx X / D_eff` where free-space steering has `k dx X / D`, and
`eps_K = sqrt 2 * k * rms(X) * (1 / D - 1 / D_eff) * L / 4` for a centred patch of size L.

| slab | eps_K at 1 mm, solver | ray estimate | ratio |
|---|---|---|---|
| 2.5 mm | 0.0256 | 0.0272 | 0.94 |
| 4 mm | 0.0387 | 0.0423 | 0.92 |
| 6.5 mm | 0.0608 | 0.0656 | 0.93 |

## 7. E13 development run

**This is a development run**, made on the scratch machine while the track was being built
(`~/work/fullwave/out/d218f76c42c1`, asterism 0.3.0, 8 seeds 1000 to 1007 per cell); it is not in
`results/` and the official run is the lead's. Nine cells: three kinds of skull -- `layered`
(thickness variation and interface roughness), `smooth` (the same thickness functions without
the roughness) and `slab` (flat homogeneous cortical bone, the control) -- at 2.5, 4 and
6.5 mm. 128 elements, 600 ROI points, 363,340 unknowns, 25 to 70 s per seed on a loaded machine.

### 7.1 What the skulls do to a wave

In the tables `layered` is the rough skull of the text.

| skull | one-way insertion loss, dB (range over seeds) | appendix D.3, one way, dB | arrival-time aberration, ns rms (range) | its autocorrelation FWHM, mm (range) |
|---|---|---|---|---|
| layered 2.5 mm | 11.6 (11.2 to 11.9) | 12.0 | 29 (23 to 41) | 1.9 (1.3 to 3.3) |
| layered 4 mm | 15.8 (15.2 to 16.2) | 19.2 | 34 (25 to 57) | 2.5 (1.6 to 4.1) |
| layered 6.5 mm | 23.8 (22.8 to 24.6) | 31.2 | 60 (39 to 84) | 2.7 (1.4 to 4.1) |
| smooth 2.5 mm | 11.6 (11.4 to 11.8) | 12.0 | 20 (14 to 32) | 3.1 (2.1 to 4.2) |
| smooth 4 mm | 16.1 (15.6 to 16.7) | 19.2 | 30 (17 to 55) | 3.3 (2.1 to 4.6) |
| smooth 6.5 mm | 24.0 (23.0 to 24.7) | 31.2 | 44 (25 to 64) | 3.1 (2.0 to 4.5) |
| slab 2.5 mm | 8.9 (8.9 to 8.9) | 12.0 | 1 (1 to 1) | 3.1 (3.1 to 3.1) |
| slab 4 mm | 11.6 (11.6 to 11.6) | 19.2 | 1 (1 to 1) | 2.2 (2.2 to 2.2) |
| slab 6.5 mm | 16.3 (16.3 to 16.3) | 31.2 | 0 (0 to 0) | 2.9 (2.9 to 2.9) |

The 2.5 mm skull loses what the appendix's D.3 says (11.6 against 12.0 dB one way); thicker
skulls lose less than D.3's law, which is linear in thickness where the two faces are not.
The arrival-time aberration (one 1 mm patch's screen, a quadratic removed) is 20 to 60 ns rms:
the casting measurements (31 and 45 ns, FWHM near 3.3 mm) sit inside that range. The smooth
kind has their correlation length (3.1 to 3.3 mm); the rough kind is shorter (1.9 to 2.7 mm).
The slab has none (about 1 ns).

### 7.2 The error against patch size

**eps_K, centred patch, free-space reference** (mean over seeds, 95 % Student-t interval)

| skull | 0.2 mm | 0.5 mm | 1 mm | 2 mm | 5 mm | 10 mm | 20 mm | 60 mm |
|---|---|---|---|---|---|---|---|---|
| layered 2.5 mm | 1.4e-02 (1.3e-02 to 1.5e-02) | 3.4e-02 (3.2e-02 to 3.7e-02) | 7.0e-02 (6.5e-02 to 7.5e-02) | 1.3e-01 (1.3e-01 to 1.4e-01) | 2.8e-01 (2.7e-01 to 3.0e-01) | 4.4e-01 (4.2e-01 to 4.5e-01) | 6.2e-01 (5.8e-01 to 6.5e-01) | 1.1e+00 (1.0e+00 to 1.1e+00) |
| layered 4 mm | 1.6e-02 (1.6e-02 to 1.7e-02) | 4.0e-02 (3.8e-02 to 4.2e-02) | 8.2e-02 (7.7e-02 to 8.6e-02) | 1.6e-01 (1.5e-01 to 1.7e-01) | 3.5e-01 (3.3e-01 to 3.6e-01) | 5.5e-01 (5.3e-01 to 5.8e-01) | 7.7e-01 (7.4e-01 to 8.1e-01) | 1.1e+00 (1.0e+00 to 1.1e+00) |
| layered 6.5 mm | 2.4e-02 (2.2e-02 to 2.5e-02) | 5.8e-02 (5.5e-02 to 6.2e-02) | 1.2e-01 (1.1e-01 to 1.3e-01) | 2.3e-01 (2.2e-01 to 2.4e-01) | 5.0e-01 (4.8e-01 to 5.2e-01) | 7.5e-01 (7.3e-01 to 7.7e-01) | 9.2e-01 (9.0e-01 to 9.3e-01) | 1.0e+00 (1.0e+00 to 1.0e+00) |
| smooth 2.5 mm | 6.5e-03 (6.1e-03 to 6.9e-03) | 1.6e-02 (1.5e-02 to 1.7e-02) | 3.2e-02 (3.0e-02 to 3.5e-02) | 6.5e-02 (6.0e-02 to 6.9e-02) | 1.6e-01 (1.5e-01 to 1.7e-01) | 2.9e-01 (2.7e-01 to 3.1e-01) | 5.1e-01 (4.8e-01 to 5.4e-01) | 1.1e+00 (1.1e+00 to 1.2e+00) |
| smooth 4 mm | 1.1e-02 (9.8e-03 to 1.2e-02) | 2.6e-02 (2.4e-02 to 2.9e-02) | 5.4e-02 (4.9e-02 to 6.0e-02) | 1.1e-01 (9.7e-02 to 1.2e-01) | 2.6e-01 (2.3e-01 to 2.8e-01) | 4.6e-01 (4.2e-01 to 5.0e-01) | 7.2e-01 (6.9e-01 to 7.5e-01) | 1.1e+00 (1.0e+00 to 1.1e+00) |
| smooth 6.5 mm | 2.0e-02 (1.8e-02 to 2.1e-02) | 4.7e-02 (4.4e-02 to 5.1e-02) | 9.8e-02 (9.0e-02 to 1.1e-01) | 1.9e-01 (1.8e-01 to 2.1e-01) | 4.4e-01 (4.1e-01 to 4.7e-01) | 7.0e-01 (6.8e-01 to 7.3e-01) | 9.0e-01 (8.8e-01 to 9.2e-01) | 1.0e+00 (1.0e+00 to 1.1e+00) |
| slab 2.5 mm | 5.1e-03 | 1.2e-02 | 2.6e-02 | 5.1e-02 | 1.3e-01 | 2.7e-01 | 5.3e-01 | 1.1e+00 |
| slab 4 mm | 7.7e-03 | 1.9e-02 | 3.9e-02 | 7.8e-02 | 2.0e-01 | 3.9e-01 | 6.9e-01 | 1.1e+00 |
| slab 6.5 mm | 1.2e-02 | 2.9e-02 | 6.1e-02 | 1.2e-01 | 3.0e-01 | 5.6e-01 | 8.4e-01 | 1.0e+00 |

**eps_K, tiled ROI, free-space reference**

| skull | 0.2 mm | 0.5 mm | 1 mm | 2 mm | 5 mm | 10 mm | 20 mm | 60 mm |
|---|---|---|---|---|---|---|---|---|
| layered 2.5 mm | 1.8e-02 (1.7e-02 to 1.8e-02) | 4.3e-02 (4.2e-02 to 4.5e-02) | 8.8e-02 (8.5e-02 to 9.1e-02) | 1.7e-01 (1.6e-01 to 1.8e-01) | 3.6e-01 (3.5e-01 to 3.7e-01) | 5.7e-01 (5.5e-01 to 5.9e-01) | 8.4e-01 (8.1e-01 to 8.7e-01) | 1.1e+00 (1.0e+00 to 1.1e+00) |
| layered 4 mm | 2.1e-02 (2.0e-02 to 2.1e-02) | 5.1e-02 (5.0e-02 to 5.2e-02) | 1.0e-01 (1.0e-01 to 1.1e-01) | 2.0e-01 (2.0e-01 to 2.1e-01) | 4.3e-01 (4.3e-01 to 4.4e-01) | 6.8e-01 (6.7e-01 to 6.9e-01) | 9.3e-01 (9.1e-01 to 9.6e-01) | 1.1e+00 (1.0e+00 to 1.1e+00) |
| layered 6.5 mm | 2.8e-02 (2.7e-02 to 2.9e-02) | 6.8e-02 (6.5e-02 to 7.1e-02) | 1.4e-01 (1.3e-01 to 1.4e-01) | 2.7e-01 (2.6e-01 to 2.8e-01) | 5.6e-01 (5.4e-01 to 5.8e-01) | 8.1e-01 (7.8e-01 to 8.3e-01) | 9.8e-01 (9.6e-01 to 1.0e+00) | 1.0e+00 (1.0e+00 to 1.0e+00) |
| smooth 2.5 mm | 1.1e-02 (1.0e-02 to 1.1e-02) | 2.6e-02 (2.5e-02 to 2.7e-02) | 5.4e-02 (5.1e-02 to 5.7e-02) | 1.1e-01 (1.0e-01 to 1.1e-01) | 2.6e-01 (2.5e-01 to 2.7e-01) | 4.8e-01 (4.6e-01 to 5.0e-01) | 8.6e-01 (8.1e-01 to 9.1e-01) | 1.1e+00 (1.1e+00 to 1.2e+00) |
| smooth 4 mm | 1.6e-02 (1.5e-02 to 1.6e-02) | 3.8e-02 (3.7e-02 to 4.0e-02) | 7.9e-02 (7.5e-02 to 8.2e-02) | 1.6e-01 (1.5e-01 to 1.6e-01) | 3.7e-01 (3.6e-01 to 3.9e-01) | 6.4e-01 (6.2e-01 to 6.6e-01) | 9.4e-01 (8.9e-01 to 9.9e-01) | 1.1e+00 (1.0e+00 to 1.1e+00) |
| smooth 6.5 mm | 2.3e-02 (2.3e-02 to 2.4e-02) | 5.7e-02 (5.5e-02 to 5.9e-02) | 1.2e-01 (1.1e-01 to 1.2e-01) | 2.3e-01 (2.2e-01 to 2.4e-01) | 5.1e-01 (4.9e-01 to 5.3e-01) | 7.9e-01 (7.6e-01 to 8.2e-01) | 9.9e-01 (9.7e-01 to 1.0e+00) | 1.0e+00 (1.0e+00 to 1.1e+00) |
| slab 2.5 mm | 1.5e-02 | 3.6e-02 | 7.4e-02 | 1.5e-01 | 3.6e-01 | 6.4e-01 | 9.2e-01 | 1.1e+00 |
| slab 4 mm | 2.0e-02 | 4.8e-02 | 1.0e-01 | 2.0e-01 | 4.7e-01 | 7.6e-01 | 9.7e-01 | 1.1e+00 |
| slab 6.5 mm | 2.8e-02 | 6.8e-02 | 1.4e-01 | 2.8e-01 | 6.1e-01 | 8.5e-01 | 9.7e-01 | 1.0e+00 |

**What the error is made of, at a 1 mm patch** (seed means)

| skull, centred | eps_K | amplitude part | phase part | amplitude free | amplitude and position free | plate reference | plate reference, amplitude and position free |
|---|---|---|---|---|---|---|---|
| layered 2.5 mm | 6.99e-02 | 4.89e-02 | 4.98e-02 | 6.92e-02 | 6.75e-02 | 6.92e-02 | 6.74e-02 |
| layered 4 mm | 8.19e-02 | 5.83e-02 | 5.75e-02 | 8.06e-02 | 7.64e-02 | 7.81e-02 | 7.65e-02 |
| layered 6.5 mm | 1.19e-01 | 8.59e-02 | 8.27e-02 | 1.15e-01 | 1.10e-01 | 1.20e-01 | 1.10e-01 |
| smooth 2.5 mm | 3.25e-02 | 2.04e-02 | 2.52e-02 | 3.20e-02 | 2.67e-02 | 2.76e-02 | 2.66e-02 |
| smooth 4 mm | 5.43e-02 | 3.58e-02 | 4.04e-02 | 5.23e-02 | 4.53e-02 | 4.71e-02 | 4.54e-02 |
| smooth 6.5 mm | 9.76e-02 | 7.01e-02 | 6.82e-02 | 9.28e-02 | 8.65e-02 | 9.47e-02 | 8.67e-02 |
| slab 2.5 mm | 2.56e-02 | 2.27e-03 | 2.55e-02 | 2.53e-02 | 5.31e-03 | 1.94e-16 | 1.34e-08 |
| slab 4 mm | 3.87e-02 | 5.04e-03 | 3.84e-02 | 3.82e-02 | 4.96e-03 | 1.91e-16 | 2.90e-09 |
| slab 6.5 mm | 6.08e-02 | 1.02e-02 | 6.00e-02 | 5.99e-02 | 3.72e-03 | 1.58e-16 | 1.24e-08 |

| skull, tiled | eps_K | inner third of abs(x) | middle third | outer third | amplitude and position free | plate reference | plate reference, amplitude and position free |
|---|---|---|---|---|---|---|---|
| layered 2.5 mm | 8.80e-02 | 7.32e-02 | 8.58e-02 | 1.05e-01 | 8.19e-02 | 9.02e-02 | 8.25e-02 |
| layered 4 mm | 1.04e-01 | 8.58e-02 | 1.02e-01 | 1.24e-01 | 9.23e-02 | 1.10e-01 | 9.36e-02 |
| layered 6.5 mm | 1.39e-01 | 1.22e-01 | 1.36e-01 | 1.58e-01 | 1.25e-01 | 1.72e-01 | 1.31e-01 |
| smooth 2.5 mm | 5.38e-02 | 3.53e-02 | 5.02e-02 | 7.57e-02 | 4.04e-02 | 4.59e-02 | 4.10e-02 |
| smooth 4 mm | 7.86e-02 | 5.62e-02 | 7.56e-02 | 1.04e-01 | 5.80e-02 | 7.26e-02 | 5.92e-02 |
| smooth 6.5 mm | 1.17e-01 | 1.00e-01 | 1.15e-01 | 1.35e-01 | 9.48e-02 | 1.38e-01 | 1.01e-01 |
| slab 2.5 mm | 7.36e-02 | 3.81e-02 | 6.84e-02 | 1.14e-01 | 1.55e-02 | 2.13e-16 | 2.34e-08 |
| slab 4 mm | 9.98e-02 | 5.04e-02 | 9.22e-02 | 1.57e-01 | 1.23e-02 | 2.06e-16 | 2.59e-08 |
| slab 6.5 mm | 1.41e-01 | 7.26e-02 | 1.28e-01 | 2.21e-01 | 9.15e-03 | 2.03e-16 | 2.49e-08 |

**Patch size (mm) at which the seed-mean error crosses each bar** (log-log interpolation between
the two patch sizes that bracket it; in brackets the range over the seeds whose own curve
crosses inside the sizes measured; "< 0.2": already above the bar at the smallest patch)


bar 0.0019

| skull | centred | centred, amplitude and position free | centred, plate reference | tiled | tiled, amplitude and position free | tiled, plate reference |
|---|---|---|---|---|---|---|
| layered 2.5 mm | < 0.2 | < 0.2 | < 0.2 | < 0.2 | < 0.2 | < 0.2 |
| layered 4 mm | < 0.2 | < 0.2 | < 0.2 | < 0.2 | < 0.2 | < 0.2 |
| layered 6.5 mm | < 0.2 | < 0.2 | < 0.2 | < 0.2 | < 0.2 | < 0.2 |
| smooth 2.5 mm | < 0.2 | < 0.2 | < 0.2 | < 0.2 | < 0.2 | < 0.2 |
| smooth 4 mm | < 0.2 | < 0.2 | < 0.2 | < 0.2 | < 0.2 | < 0.2 |
| smooth 6.5 mm | < 0.2 | < 0.2 | < 0.2 | < 0.2 | < 0.2 | < 0.2 |
| slab 2.5 mm | < 0.2 | 0.39 | never (to 60 mm) | < 0.2 | < 0.2 | never (to 60 mm) |
| slab 4 mm | < 0.2 | 0.42 | never (to 60 mm) | < 0.2 | < 0.2 | never (to 60 mm) |
| slab 6.5 mm | < 0.2 | 0.64 | never (to 60 mm) | < 0.2 | 0.24 | never (to 60 mm) |

bar 0.02

| skull | centred | centred, amplitude and position free | centred, plate reference | tiled | tiled, amplitude and position free | tiled, plate reference |
|---|---|---|---|---|---|---|
| layered 2.5 mm | 0.31 [0.28 to 0.35] | 0.32 [0.29 to 0.36] | 0.31 [0.29 to 0.35] | 0.23 [0.21 to 0.25] | 0.26 [0.23 to 0.28] | 0.23 [0.22 to 0.26], 1 seed(s) < 0.2 |
| layered 4 mm | 0.26 [0.23 to 0.31] | 0.28 [0.26 to 0.33] | 0.28 [0.25 to 0.32] | < 0.2 | 0.22 [0.20 to 0.23] | < 0.2 |
| layered 6.5 mm | < 0.2 | < 0.2 | < 0.2 | < 0.2 | < 0.2 | < 0.2 |
| smooth 2.5 mm | 0.63 [0.55 to 0.69] | 0.76 [0.69 to 0.83] | 0.73 [0.68 to 0.82] | 0.40 [0.36 to 0.42] | 0.51 [0.47 to 0.57] | 0.45 [0.41 to 0.50] |
| smooth 4 mm | 0.39 [0.32 to 0.43] | 0.46 [0.39 to 0.52] | 0.44 [0.37 to 0.51] | 0.28 [0.24 to 0.30] | 0.37 [0.35 to 0.41] | 0.30 [0.26 to 0.35] |
| smooth 6.5 mm | 0.21 [0.21 to 0.24], 2 seed(s) < 0.2 | 0.24 [0.21 to 0.30], 1 seed(s) < 0.2 | 0.21 [0.23 to 0.28], 3 seed(s) < 0.2 | < 0.2 | 0.21 [0.20 to 0.24], 1 seed(s) < 0.2 | < 0.2 |
| slab 2.5 mm | 0.79 | 3.42 | never (to 60 mm) | 0.30 | 1.28 | never (to 60 mm) |
| slab 4 mm | 0.53 | 3.16 | never (to 60 mm) | < 0.2 | 1.57 | never (to 60 mm) |
| slab 6.5 mm | 0.36 | 2.53 | never (to 60 mm) | < 0.2 | 1.82 | never (to 60 mm) |

Read with the tables:

1. **eps_K grows in proportion to the patch**, from the smallest patch measured up to a few
   millimetres: 0.070, 0.082 and 0.119 per mm of patch for the rough skull at 2.5, 4 and
   6.5 mm (centred), 0.033, 0.054 and 0.098 for the smooth one, 0.026, 0.039 and 0.061 for the
   flat slab. It saturates near 1 (no model at all) from about 20 mm.
2. **The 2e-2 bar is crossed below a millimetre in every case**: at 0.31, 0.26 and under
   0.2 mm for the rough skull, 0.63, 0.39 and 0.21 mm for the smooth one, 0.79, 0.53 and
   0.36 mm for the flat slab (centred patch; over the tiled ROI the sizes are smaller still).
   The measured two-way PSF width w is 1.08 mm.
3. **For eps_K itself the 1.9e-3 bar is below the smallest patch measured, 0.2 mm (two ROI
   points), in every case and every seed.** At 0.2 mm the error is 7 to 13 times the bar for
   the rough skull.
   Extended along the proportionality of point 1 the crossing would fall at 0.016 to 0.027 mm
   (rough), 0.019 to 0.058 mm (smooth) and 0.031 to 0.074 mm (slab): an inference, not a
   measurement.
4. **The flat slab's error is geometry, and a position fit absorbs most of it.** It is almost
   all phase, it matches the ray estimate of section 6 (the plate makes the source look
   deeper, so the lateral coordinate is rescaled by 5 to 12 %), and with the amplitude and the
   position of each point free it drops to 4e-3 to 5e-3 at a 1 mm patch; that reading crosses 2e-2
   at 2.5 to 3.4 mm and 1.9e-3 at 0.39 to 0.64 mm. Against the plate reference the slab has no
   error at all (it is the plate).
5. **The rough and smooth skulls' error is not geometry.** Amplitude and phase parts are of
   equal size; freeing the amplitude and the position of each point, or steering through the
   nominal plate, moves the 2e-2 crossing by 0.13 mm at most. Each element's response
   changes with the source position in its own way.
6. **Off axis it is worse** (inner, middle and outer thirds of |x| in the tiled table), but
   the outer figures belong to the fluid model: those paths are beyond the critical angle.

### 7.3 Why, and how much rests on the assumptions

A thin-screen ray estimate reproduces the phase part. A source moved by dx moves the point
where the ray to element m crosses an interface at depth z_i by `dx * z_i / D` (D the focal
depth), so the element's phase changes by that interface's lateral phase gradient times
`z_i / D`. For a Gaussian-correlated height error the rms gradient is `k_contrast * rms / l`
(l = FWHM / 2.355; the contrast in wavenumber is 3.67 rad/mm across a fluid-cortical face and
0.98 across a cortical-trabecular one), the four roughness terms add in quadrature, the
thickness term adds to them, and `eps_phase = sqrt 2 * (sum over interfaces) * L / 4`:

| skull | roughness term, rad per mm of source displacement (58 um rms on four faces) | thickness term (5 % rms, FWHM 3.3 mm) | estimate of the phase part at L = 1 mm | measured | measured / estimate |
|---|---|---|---|---|---|
| rough 2.5 mm | 0.117 | 0.051 | 0.045 | 0.050 | 1.10 |
| rough 4 mm | 0.133 | 0.098 | 0.059 | 0.058 | 0.98 |
| rough 6.5 mm | 0.162 | 0.203 | 0.092 | 0.083 | 0.90 |
| smooth 2.5 mm | - | 0.051 | 0.018 | 0.025 | 1.39 |
| smooth 4 mm | - | 0.098 | 0.035 | 0.040 | 1.16 |
| smooth 6.5 mm | - | 0.203 | 0.072 | 0.068 | 0.95 |

(The estimate is arithmetic on the config, not a run; 58 um is the 50 um roughness after
voxelising.) Four things follow.

* **The roughness assumption carries 18 to 54 % of the rough skull's error** (most for the
  thin skull): the smooth kind, which has the casting measurements' correlation length, gives
  0.46 to 0.82 of the rough kind's error.
* **The voxel pitch carries about a tenth of the rough skull's error and less of the smooth
  one's.** Re-drawing the 4 mm skulls of the first seed on a 50 um lattice (finer voxels, the
  same solver accuracy) lowers eps_K at small patches by 13 % for the rough skull and 4 % for
  the smooth one (centred; 12 % and 7 % tiled), and moves the 2e-2 crossing from 0.25 to
  0.30 mm and from 0.37 to 0.38 mm (7.4).
* **The standoff matters in proportion.** With the outer surface 1 mm from the array instead
  of 5 mm (four seeds of the rough 4 mm skull, a probe outside the experiment), eps_K at a 1 mm
  patch is 0.047 against 0.082 and the 2e-2 crossing 0.44 to 0.46 mm against 0.26 mm.
* **An estimate from the literature alone lands in the same place** (inference): 31 to 45 ns
  rms with a 3.3 mm FWHM is a gradient of 0.28 to 0.40 rad/mm at 2 MHz; with the skull 7 to
  9 mm from the array and the source at 40 mm that is a phase part of 0.017 to 0.032 at 1 mm,
  so 2e-2 is reached at 0.6 to 1.2 mm from the phase alone, and 1.9e-3 at 0.06 to 0.11 mm.

**Against the design review's risk 3** ("patch size at eps_K = 2e-2 below 3.5 mm breaks C.2's
patch budget; below w, or a floor above 2e-2, breaks the premise"): in this model the patch
over which one per-element screen holds to 2e-2 is 0.2 to 0.8 mm, below w = 1.08 mm, for
every skull tried including the flat plate; the only reading that exceeds w is the flat plate
with the position of each source fitted (2.5 to 3.4 mm centred, 1.3 to 1.8 mm tiled), and no
reading reaches 3.5 mm. To 1.9e-3 no patch of 0.2 mm or more holds, except the flat plate with
positions fitted (0.4 to 0.6 mm). The model is two-dimensional, fluid and synthetic
(section 8); within it the result is converged (7.4) and agrees with two estimates that do
not use the solver (the plate's ray estimate in section 6, the thin-screen estimate above).

### 7.4 Checks of the run

**Checks** (run passed = True; hash d218f76c42c1)

| check | what changes | gates | tolerance | largest change of eps_centred | of eps_tiled | verdict |
|---|---|---|---|---|---|---|
| refine | {'fullwave.refine': 2} on {'fullwave.skull.kind': 'layered', 'fullwave.skull.thickness_mm': 4.0} | True | 0.1 | 0.013 | 0.009 | pass |
| pml | {'fullwave.pml_mm': 4.0} on {'fullwave.skull.kind': 'layered', 'fullwave.skull.thickness_mm': 4.0} | True | 0.1 | 0.000 | 0.000 | pass |
| lattice | {'fullwave.dx_um': 50} on {'fullwave.skull.kind': 'layered', 'fullwave.skull.thickness_mm': 4.0} | False | 0.1 | 0.139 | 0.116 | FAIL |
| lattice_smooth | {'fullwave.dx_um': 50} on {'fullwave.skull.kind': 'smooth', 'fullwave.skull.thickness_mm': 4.0} | False | 0.1 | 0.042 | 0.065 | pass |

refine: unknowns [363340, 1453360], seconds [53, 354]
  eps_centred relative change by patch size: -0.012 -0.013 -0.012 -0.012 -0.010 -0.009 -0.007 -0.005 -0.003 -0.001 +0.000 +0.002 +0.002 +0.001 +0.000
  eps_centred base:   1.69e-02 2.30e-02 4.13e-02 8.42e-02 1.26e-01 1.64e-01 2.35e-01 2.96e-01 3.51e-01 4.68e-01 5.61e-01 6.98e-01 7.87e-01 8.92e-01 1.05e+00
  eps_centred varied: 1.67e-02 2.27e-02 4.08e-02 8.32e-02 1.24e-01 1.63e-01 2.33e-01 2.95e-01 3.49e-01 4.68e-01 5.61e-01 6.99e-01 7.89e-01 8.93e-01 1.05e+00
  eps_tiled relative change by patch size: -0.009 -0.009 -0.009 -0.008 -0.007 -0.006 -0.005 -0.003 -0.001 +0.001 +0.003 +0.004 +0.002 +0.001 +0.000
  eps_tiled base:   2.13e-02 2.90e-02 5.19e-02 1.06e-01 1.57e-01 2.06e-01 2.95e-01 3.73e-01 4.44e-01 5.85e-01 7.00e-01 8.40e-01 9.38e-01 1.06e+00 1.05e+00
  eps_tiled varied: 2.11e-02 2.87e-02 5.15e-02 1.05e-01 1.56e-01 2.05e-01 2.94e-01 3.72e-01 4.44e-01 5.86e-01 7.02e-01 8.43e-01 9.41e-01 1.06e+00 1.05e+00
  crossings base/varied: {'eps_centred': [[0.2, 0.24933185142048309], [0.2, 0.2534980033949878]], 'eps_tiled': [[0.2, 0.2], [0.2, 0.2]]}

pml: unknowns [363340, 414180], seconds [18, 68]
  eps_centred relative change by patch size: +0.000 +0.000 +0.000 +0.000 +0.000 -0.000 -0.000 -0.000 -0.000 -0.000 -0.000 -0.000 -0.000 -0.000 -0.000
  eps_centred base:   1.69e-02 2.30e-02 4.13e-02 8.42e-02 1.26e-01 1.64e-01 2.35e-01 2.96e-01 3.51e-01 4.68e-01 5.61e-01 6.98e-01 7.87e-01 8.92e-01 1.05e+00
  eps_centred varied: 1.69e-02 2.30e-02 4.13e-02 8.42e-02 1.26e-01 1.64e-01 2.35e-01 2.96e-01 3.51e-01 4.68e-01 5.61e-01 6.98e-01 7.87e-01 8.92e-01 1.05e+00
  eps_tiled relative change by patch size: -0.000 -0.000 -0.000 -0.000 -0.000 -0.000 -0.000 -0.000 -0.000 -0.000 -0.000 -0.000 -0.000 -0.000 -0.000
  eps_tiled base:   2.13e-02 2.90e-02 5.19e-02 1.06e-01 1.57e-01 2.06e-01 2.95e-01 3.73e-01 4.44e-01 5.85e-01 7.00e-01 8.40e-01 9.38e-01 1.06e+00 1.05e+00
  eps_tiled varied: 2.13e-02 2.90e-02 5.19e-02 1.06e-01 1.57e-01 2.06e-01 2.95e-01 3.73e-01 4.44e-01 5.85e-01 7.00e-01 8.40e-01 9.38e-01 1.06e+00 1.05e+00
  crossings base/varied: {'eps_centred': [[0.2, 0.24933185142048309], [0.2, 0.24933032610121336]], 'eps_tiled': [[0.2, 0.2], [0.2, 0.2]]}

lattice: unknowns [363340, 1452861], seconds [17, 307]
  eps_centred relative change by patch size: -0.132 -0.139 -0.138 -0.129 -0.127 -0.114 -0.091 -0.067 -0.047 -0.020 -0.013 -0.010 -0.006 -0.001 +0.003
  eps_centred base:   1.69e-02 2.30e-02 4.13e-02 8.42e-02 1.26e-01 1.64e-01 2.35e-01 2.96e-01 3.51e-01 4.68e-01 5.61e-01 6.98e-01 7.87e-01 8.92e-01 1.05e+00
  eps_centred varied: 1.47e-02 1.98e-02 3.56e-02 7.33e-02 1.10e-01 1.45e-01 2.14e-01 2.76e-01 3.34e-01 4.59e-01 5.54e-01 6.91e-01 7.83e-01 8.92e-01 1.05e+00
  eps_tiled relative change by patch size: -0.112 -0.116 -0.114 -0.108 -0.101 -0.094 -0.075 -0.062 -0.048 -0.020 -0.012 -0.002 -0.002 +0.003 +0.003
  eps_tiled base:   2.13e-02 2.90e-02 5.19e-02 1.06e-01 1.57e-01 2.06e-01 2.95e-01 3.73e-01 4.44e-01 5.85e-01 7.00e-01 8.40e-01 9.38e-01 1.06e+00 1.05e+00
  eps_tiled varied: 1.89e-02 2.56e-02 4.60e-02 9.44e-02 1.41e-01 1.87e-01 2.73e-01 3.50e-01 4.23e-01 5.73e-01 6.92e-01 8.38e-01 9.37e-01 1.07e+00 1.05e+00
  crossings base/varied: {'eps_centred': [[0.2, 0.24933185142048309], [0.2, 0.30234143894141924]], 'eps_tiled': [[0.2, 0.2], [0.2, 0.21515510523534578]]}

lattice_smooth: unknowns [363340, 1452861], seconds [34, 216]
  eps_centred relative change by patch size: -0.037 -0.042 -0.041 -0.037 -0.040 -0.038 -0.035 -0.031 -0.026 -0.015 -0.007 +0.001 +0.001 -0.002 +0.013
  eps_centred base:   1.17e-02 1.58e-02 2.84e-02 5.85e-02 8.81e-02 1.17e-01 1.74e-01 2.30e-01 2.83e-01 4.07e-01 5.09e-01 6.62e-01 7.59e-01 8.72e-01 1.08e+00
  eps_centred varied: 1.13e-02 1.52e-02 2.73e-02 5.63e-02 8.46e-02 1.12e-01 1.68e-01 2.23e-01 2.76e-01 4.00e-01 5.06e-01 6.63e-01 7.60e-01 8.70e-01 1.10e+00
  eps_tiled relative change by patch size: -0.062 -0.065 -0.065 -0.062 -0.063 -0.060 -0.053 -0.048 -0.042 -0.014 +0.002 +0.011 +0.019 +0.020 +0.013
  eps_tiled base:   1.61e-02 2.16e-02 3.89e-02 8.03e-02 1.20e-01 1.60e-01 2.38e-01 3.13e-01 3.86e-01 5.42e-01 6.77e-01 8.43e-01 9.57e-01 1.12e+00 1.08e+00
  eps_tiled varied: 1.51e-02 2.02e-02 3.64e-02 7.53e-02 1.13e-01 1.51e-01 2.25e-01 2.98e-01 3.70e-01 5.35e-01 6.78e-01 8.52e-01 9.75e-01 1.14e+00 1.10e+00
  crossings base/varied: {'eps_centred': [[0.2, 0.3679914089375139], [0.2, 0.38181027830084474]], 'eps_tiled': [[0.2, 0.269822184007441], [0.2, 0.2957641244512587]]}

The two solver checks pass with a wide margin: the same voxels at 50 um move no eps_K by more
than 1.3 % (tolerance 10 %), and doubling the PML moves the 2e-2 crossing in its sixth digit.
The two lattice checks are for information and do not gate (the table prints their verdict
against the same 10 % only for comparison): they change the skull, not the solver.

### 7.5 Broadband probe: a depth gate around a point target (item 6 of the brief)

A development probe (`experiments/probes/fullwave_broadband.py`, analysis in
`asterism/fullwave/broadband.py`), not an experiment: one target on the axis at the focal
depth; the flat slab and four seeds (1000 to 1003) of the rough skull at each thickness;
31 frequencies from 1.4 to 2.6 MHz on the 100 um lattice. With every trace aligned on the
target's delay, a gate acts on the echo as a weight per frequency, so the gated, demodulated
matrix is `Y = sum_f W(f) S(f) T(f) T(f)^T`, with `T_m(f) = G_true / G_ref` the skull's
transfer function on element m's path, S a raised-cosine pulse spectrum over the band (pulse
envelope 1.55 us FWHM) and W the transform of a Tukey gate centred on the echo. Two limits are
tests (`tests/test_fullwave_broadband.py`): gating nothing gives the single-frequency matrix,
rank one whatever T is; and a second arrival of relative size r costs rank only at order
r^2, where the gate treats the doubly delayed arrival differently from the product of the
singly delayed ones. A pure delay per element costs rank only where the gate truncates the
pulse (the first version of that test expected otherwise and was wrong).

31 frequencies 1.4 to 2.6 MHz; raised-cosine pulse; Tukey gate (taper 0.25) centred on the echo; bar 0.0019. Depth gate = c t / 2: 2 us = 1.5 mm, 3 us = 2.3 mm, 4 us = 3.1 mm, 6 us = 4.6 mm, 8 us = 6.2 mm, 12 us = 9.2 mm, 16 us = 12.3 mm, 20 us = 15.4 mm, 24 us = 18.5 mm

**s2 / s1 of the gated matrix, traces aligned on the free-space arrival**

| skull | 2 us | 3 us | 4 us | 6 us | 8 us | 12 us | 16 us | 20 us | 24 us | whole record, no taper |
|---|---|---|---|---|---|---|---|---|---|---|
| slab 2.5 mm | 5.5e-04 | 9.3e-04 | 1.0e-03 | 4.0e-03 | 2.2e-03 | 5.5e-04 | 9.1e-05 | 1.2e-05 | 1.4e-06 | 2e-16 |
| slab 4 mm | 1.1e-03 | 3.3e-04 | 5.3e-04 | 1.3e-03 | 1.2e-03 | 1.2e-03 | 1.7e-04 | 6.0e-05 | 1.2e-05 | 2e-16 |
| slab 6.5 mm | 2.5e-03 | 1.1e-03 | 3.6e-05 | 6.0e-05 | 4.0e-04 | 6.5e-04 | 2.2e-04 | 1.6e-04 | 2.1e-05 | 2e-16 |
| layered 2.5 mm | 9.5e-03 (8.7e-03 to 1.1e-02) | 8.2e-03 (7.0e-03 to 1.0e-02) | 8.5e-03 (6.6e-03 to 1.1e-02) | 7.8e-03 (6.0e-03 to 9.3e-03) | 5.2e-03 (4.4e-03 to 6.0e-03) | 2.4e-03 (1.8e-03 to 3.1e-03) | 1.4e-03 (1.1e-03 to 1.6e-03) | 9.3e-04 (8.3e-04 to 9.9e-04) | 6.2e-04 (5.3e-04 to 6.9e-04) | 2e-16 |
| layered 4 mm | 1.2e-02 (9.3e-03 to 1.4e-02) | 8.7e-03 (7.2e-03 to 1.0e-02) | 7.6e-03 (6.0e-03 to 9.7e-03) | 6.1e-03 (4.5e-03 to 8.0e-03) | 4.5e-03 (3.3e-03 to 6.5e-03) | 2.3e-03 (1.8e-03 to 3.3e-03) | 1.3e-03 (9.9e-04 to 1.7e-03) | 8.2e-04 (6.5e-04 to 1.0e-03) | 5.3e-04 (4.4e-04 to 6.2e-04) | 2e-16 |
| layered 6.5 mm | 2.3e-02 (1.3e-02 to 3.6e-02) | 1.5e-02 (8.7e-03 to 2.3e-02) | 1.2e-02 (7.3e-03 to 1.6e-02) | 8.1e-03 (4.7e-03 to 1.0e-02) | 5.7e-03 (3.5e-03 to 7.5e-03) | 3.0e-03 (2.2e-03 to 3.8e-03) | 1.5e-03 (1.2e-03 to 2.0e-03) | 1.0e-03 (7.2e-04 to 1.3e-03) | 6.2e-04 (4.0e-04 to 7.8e-04) | 2e-16 |

**s2 / s1 of the gated matrix, traces aligned on each element's own arrival**

| skull | 2 us | 3 us | 4 us | 6 us | 8 us | 12 us | 16 us | 20 us | 24 us | whole record, no taper |
|---|---|---|---|---|---|---|---|---|---|---|
| slab 2.5 mm | 1.7e-04 | 3.5e-04 | 1.4e-03 | 4.5e-03 | 2.2e-03 | 5.7e-04 | 9.3e-05 | 1.2e-05 | 1.4e-06 | 2e-16 |
| slab 4 mm | 7.7e-06 | 2.7e-05 | 8.3e-05 | 5.1e-04 | 1.6e-03 | 1.2e-03 | 1.9e-04 | 5.9e-05 | 1.2e-05 | 2e-16 |
| slab 6.5 mm | 3.1e-05 | 1.5e-05 | 2.6e-06 | 8.1e-06 | 5.6e-05 | 2.0e-04 | 2.2e-04 | 1.6e-04 | 1.8e-05 | 2e-16 |
| layered 2.5 mm | 3.8e-03 (3.0e-03 to 5.3e-03) | 4.1e-03 (3.2e-03 to 4.9e-03) | 5.9e-03 (4.4e-03 to 7.2e-03) | 7.4e-03 (5.7e-03 to 8.9e-03) | 5.3e-03 (4.6e-03 to 5.9e-03) | 2.4e-03 (1.7e-03 to 3.1e-03) | 1.3e-03 (1.1e-03 to 1.6e-03) | 9.1e-04 (7.9e-04 to 9.7e-04) | 6.2e-04 (5.2e-04 to 6.8e-04) | 2e-16 |
| layered 4 mm | 4.1e-03 (3.9e-03 to 4.3e-03) | 3.8e-03 (3.6e-03 to 4.1e-03) | 5.2e-03 (4.3e-03 to 6.0e-03) | 5.6e-03 (4.3e-03 to 7.1e-03) | 4.4e-03 (3.4e-03 to 6.2e-03) | 2.3e-03 (1.8e-03 to 3.3e-03) | 1.3e-03 (9.7e-04 to 1.7e-03) | 8.2e-04 (6.3e-04 to 9.8e-04) | 5.4e-04 (4.2e-04 to 6.5e-04) | 2e-16 |
| layered 6.5 mm | 8.0e-03 (5.7e-03 to 9.8e-03) | 6.8e-03 (4.3e-03 to 8.4e-03) | 9.3e-03 (5.4e-03 to 1.1e-02) | 8.0e-03 (4.2e-03 to 1.0e-02) | 5.5e-03 (3.2e-03 to 7.9e-03) | 3.1e-03 (2.1e-03 to 4.5e-03) | 1.5e-03 (1.2e-03 to 2.0e-03) | 9.9e-04 (6.6e-04 to 1.3e-03) | 6.2e-04 (3.6e-04 to 9.1e-04) | 2e-16 |

**What the transfer functions look like**

| skull | per-element delay, ns rms about its mean (range over seeds) | mean delay, ns | ripple of abs(T) across the band, rms / mean | abs(T) at 2 MHz, dB |
|---|---|---|---|---|
| slab 2.5 mm | 15.4 (15.4 to 15.4) | -760 | 0.122 | -8.9 |
| slab 4 mm | 28.9 (28.9 to 28.9) | -1215 | 0.190 | -11.6 |
| slab 6.5 mm | 44.3 (44.3 to 44.3) | -1972 | 0.283 | -16.3 |
| layered 2.5 mm | 66.6 (52.4 to 75.7) | -638 | 0.207 | -11.8 |
| layered 4 mm | 90.5 (74.4 to 125.6) | -1006 | 0.327 | -16.3 |
| layered 6.5 mm | 160.0 (126.6 to 234.9) | -1638 | 0.514 | -25.0 |

**The flat slab against the plane-wave formula (element nearest the axis)**

| slab | largest difference of abs(T) from the analytic normal-incidence value over the band | rms difference of phase, rad |
|---|---|---|
| 2.5 mm | 0.041 | 0.007 |
| 4 mm | 0.055 | 0.012 |
| 6.5 mm | 0.077 | 0.015 |

Read with the tables:

* **Verification.** The whole record gives s2 / s1 = 2e-16 for every skull: the
  single-frequency limit holds on the solver's own transfer functions. The flat slab's transfer
  function on the central element follows the analytic normal-incidence value across the band
  to 4 to 8 % in magnitude (the plate also spreads the wave: sqrt(D / D_eff) is 2.5 to 6 % below
  one) and 0.007 to 0.015 rad in phase once a delay is removed; its mean delays (-0.76, -1.2,
  -2.0 us) are the plate's advance t (1 / c_bone - 1 / c_fluid) to 4 %.
* **Finding.** For the rough skull the gated matrix is not rank one at the 1.9e-3 level for
  any gate shorter than about 13 us (10 mm of depth): 8e-3 to 2e-2 at 2 to 4 us with the traces
  aligned on the free-space arrival, 4e-3 to 9e-3 with each trace aligned on its own arrival,
  falling through 2.3e-3 to 3.0e-3 at 12 us and reaching 1.3e-3 to 1.5e-3 at 16 us and 5e-4 to
  6e-4 at 24 us. Aligning the traces helps only below 6 us. The flat slab stays under the bar
  except at 2.5 mm under the 6 and 8 us gates (4e-3 and 2e-3: the gate edge falls on its
  reverberation) and, with free-space alignment only, at 6.5 mm under the 2 us gate (2.5e-3:
  a delay spread under a gate that truncates the pulse).
* **Against the review's risk 4** ("s2 / s1 above 1.9e-3 for every gate that excludes the
  skull's own echo"): not for every gate -- the skull's own echo is some 45 us ahead of the
  target's, and gates of 16 us and more are under the bar -- but for every gate shorter than
  the skull's reverberation tail. A 16 us gate is 12 mm of depth.
* **Limits of the probe.** One target; four seeds; the 25 us period of the synthesis folds
  anything later than 12 us back into the record, so the 20 and 24 us columns are the least
  certain; the solver is at 5.9 points per wavelength at 2.6 MHz (interface error about twice
  that at 2 MHz); sound speed is not dispersive; nothing but the target scatters.

## 8. Limits

* **Two-dimensional.** Elements are line sources, the skull does not vary out of plane,
  spreading is `1 / sqrt(r)`. A second lateral dimension adds aberration gradients along it.
* **Fluid only.** No shear wave. Beyond the longitudinal critical angle of cortical bone
  (33 degrees at 2800 m/s) the model transmits almost nothing where a skull converts to shear.
  At NA 0.30 the on-axis patch stays below that angle up to a size of about 27 mm; ROI points
  beyond about 14 mm off axis have paths above it, so the outer bands of the tiled figures
  describe the fluid model. At NA 0.85 the model is not usable.
* **A synthetic, voxelised skull.** The thickness variation and above all the interface
  roughness are assumptions (section 4); the result scales with them (section 7). The diploe
  is a homogeneous lossy layer with no trabecular microstructure, which in a real skull
  scatters. The skull is flat on average.
* **One frequency** in E13. The depth gate is a probe on a few skulls (7.5), not an
  experiment with intervals; sound speed is not dispersive.
* **Interface accuracy** at 100 um is 1 % in transmitted amplitude (section 6).
* **The medium behind the array** is an absorbing boundary: no transducer face, hence no
  reverberation between skull and array. Soft tissue is lossless, as in the harness.
* **eps_K is literal.** The model point and the true point are the same x. `eps_registered`
  says how much of it a position fit would absorb as bias; no estimator was run on full-wave
  data (stage 5 of the review).

## 9. Reproduce

    # on the Linux box, from the repository root
    PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m pytest -q -p no:cacheprovider \
        tests/test_helmholtz.py tests/test_fullwave_skull.py tests/test_fullwave_screen.py tests/test_fullwave_experiment.py
    PYTHONPATH=src python experiments/probes/fullwave_checks.py          # the validation tables of section 6
    PYTHONPATH=src python experiments/probes/fullwave_interface_1d.py    # the interface study of sections 3 and 4
    PYTHONPATH=src python experiments/run.py configs/experiments/E13_fullwave_screen.yaml --root <out> --workers 10
    PYTHONPATH=src python experiments/probes/fullwave_broadband.py --workers 12 --seeds 4     # section 7.5

    # the standoff sensitivity of 7.3, one seed (seeds 1000 to 1003 were used):
    PYTHONPATH=src python -c "from experiments import fullwave_seed as fs; from experiments.registry import resolve_config; \
    c = {k: v for k, v in resolve_config('configs/experiments/E13_fullwave_screen.yaml').items() if k != 'sweep'}; \
    c['fullwave']['skull']['standoff_mm'] = 1.0; r, _ = fs.run_seed(c, 1000); \
    print(r['eps_centred'][r['patch_mm'].index(1.0)], r['crossing']['eps_centred'])"

The E13 run takes about 5 minutes for its nine cells on 10 workers and another 25 for its four
checks (three of them solve 1.45 million unknowns, 8.5 GB each, one after the other).
