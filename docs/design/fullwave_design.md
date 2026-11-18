# Full-wave skull track: design, validation, limits, first findings

Code: `src/asterism/fullwave/` (`helmholtz.py`, `skull.py`, `screen.py`, `broadband.py`),
experiment `E13_fullwave_screen` (`experiments/fullwave_seed.py`,
`configs/experiments/E13_fullwave_screen.yaml`), probes `experiments/probes/fullwave_checks.py`
(the validation numbers) and `experiments/probes/fullwave_broadband.py` (the depth gate).
Tests: `tests/test_helmholtz.py`, `tests/test_fullwave_skull.py`, `tests/test_fullwave_screen.py`,
`tests/test_fullwave_experiment.py`, `tests/test_fullwave_broadband.py`.

Throughout, "verified" means a test or a run on the Linux box produced the number; "expected"
and "inferred" mean it did not.

## In plain terms

The harness models the skull as a [screen](../GLOSSARY.md#skull-screen-per-element-gain): one
fixed correction per array element, applied alike to every point of the region being mapped. Real
bone distorts the sound differently along every path, so this note simulates sound crossing a
synthetic three-layer skull with a wave solver that does not assume the screen, and measures how
wide a patch one screen can serve.

The appendix's finest precision needs the screen to be right to $`1.9\times10^{-3}`$, about two
parts in a thousand, and the calibration actually delivers about $`2\times10^{-2}`$. In this model
one screen holds to $`2\times10^{-2}`$ over only 0.2 to 0.8 mm, less than one
[resolution cell](../GLOSSARY.md#two-way-width-w-resolution-cell) (1.08 mm), and to
$`1.9\times10^{-3}`$ over no patch of 0.2 mm or more, for every skull tried; only a perfectly flat
plate, with each source's position fitted as well, does better. In practice one correction per
element does not carry across even a single resolution cell of skull, because each element's
response changes with the source position in its own way.

A second probe finds that cutting the echo to a short time window, a
[range gate](../GLOSSARY.md#range-gate) of less than about 13 µs (10 mm of depth), breaks the
same one-correction-per-element picture behind a rough skull at the $`1.9\times10^{-3}`$ level.

---

## 1. Why

The harness's forward model (its prediction of the recorded data) is free-space steering, the
response each element would have in a uniform fluid, times one complex gain per element: a point
source at lateral position $`x`$ puts $`K[m, q] = g[m]\, a_m(x) \cdot g[q]\, a_q(x)`$ into the
[transmit-receive (Tx-Rx) matrix](../GLOSSARY.md#transmit-receive-matrix), with $`a_m`$ the
free-space term and $`g`$ a per-element "screen" standing for the skull, constant over an
isoplanatic patch (a region over which the skull's effect stays the same). The appendix needs a
model error of $`1.9\times10^{-3}`$ for its $`p = 1`$ precision claim (C.3.3); the
[pilot calibration](../GLOSSARY.md#calibration-pilots-and-the-calibration-error) delivers about
$`2\times10^{-2}`$ at 600 s (FINDINGS.md, E2).

In a real skull the [aberration](../GLOSSARY.md#aberration-and-insertion-loss) depends on the
path, hence on $`x`$. This track measures how large a patch one screen can serve, against a wave
solver that does not assume the answer.

---

## 2. Equation and conventions

The solver works with the Helmholtz equation, the wave equation at a single frequency. A
heterogeneous fluid with sound speed $`c`$, density $`\rho`$ and amplitude absorption $`\alpha`$
(nepers per length), at one frequency, for the pressure $`p`$ and a source $`s`$:

```math
\nabla \cdot \left( \frac{\rho_0}{\rho} \nabla p \right) + \frac{\rho_0}{\rho} k^2 p = -s, \qquad k = \frac{\omega}{c} - i\alpha.
```

$`\rho_0`$ is the density of the reference cell `[0, 0]`, so in the reference fluid the Green's
function (the field a point source produces) solves $`(\nabla^2 + k^2)\, G = -\delta`$.
Conventions are those of `forward/steering.py`: an outgoing wave is $`\exp(-ikr)`$ (time factor
$`\exp(+i\omega t)`$), so the free-space Green's function is $`-(i/4)\, H_0^{(2)}(kr)`$, the
complex conjugate of the textbook $`(i/4)\, H_0^{(1)}(kr)`$, and absorption makes
$`\operatorname{Im} k`$ negative. Maps are indexed `[ix, iz]`: axis 0 lateral, axis 1 depth; the
array is on $`z = 0`$ and looks toward $`+z`$.

Steering's amplitude law is $`\cos\theta / r`$. In two dimensions the spreading is
$`1/\sqrt{r}`$ and cannot be otherwise; the obliquity (the fall of an element's response with
angle) is reproduced: an element is the $`z`$-dipole $`(1/(ik))\, d/dz`$ of a monopole, whose far
field is the monopole times $`\cos\theta`$ with the same phase (`greens(..., obliquity=True)`).

---

## 3. Discretisation

* **Weak form, symmetric matrix.** Stiffness and mass are assembled as bilinear forms on the
  nodes, so the matrix $`A = K - M`$ is complex symmetric and $`G(a \to b) = w_b^{T} A^{-1} w_a`$
  is reciprocal (the same from $`a`$ to $`b`$ as from $`b`$ to $`a`$) to roundoff by construction.

* **Stencils** (the pattern of neighbouring nodes a derivative is taken from). Stiffness is
  $`a \cdot (\text{Cartesian five-point star}) + (1 - a) \cdot (\text{rotated star})`$, the
  rotated star being the gradient at each cell centre from its four corners; the mass of a node is
  spread over the node ($`c`$), its four edge neighbours ($`d`$) and its four diagonal neighbours
  ($`e = (1 - c - 4d)/4`$). `five_point`: $`a = 1`$, $`c = 1`$. `nine_point`: $`a = 2/3`$,
  $`c = 2/3`$, $`d = 1/12`$, the classical fourth-order compact scheme (isotropic nine-point
  Laplacian; mass term $`k^2 (1 + h^2 \nabla_5^2/12)`$). No coefficient is fitted.
  The min-max coefficients of Jo, Shin and Suh (1996) were tried first and give
  $`2.5\times10^{-3}`$ at this sampling (they are optimised down to four points per
  [wavelength](../GLOSSARY.md#frequency-and-wavelength)); the design review's figure of
  $`9.5\times10^{-4}`$ is that of the fourth-order compact scheme, which is what is used.

* **Heterogeneity.** Density is averaged arithmetically on edges and at cell centres (flux
  continuity across a face that lies half-way between two nodes); the mass shared by two
  nodes is the mean of their $`k^2 \rho_0/\rho`$. In one dimension, of the symmetric variants
  tried (arithmetic, geometric or harmonic pair mass; a consistent-mass diagonal; harmonic
  density) this one has the smallest interface error, by a factor of two or more
  (`experiments/probes/fullwave_interface_1d.py`, second table).

* **PML** (perfectly matched layer: an absorbing border that keeps waves from reflecting off the
  edge of the grid). Complex coordinate stretching
  $`s = 1 - i\beta\,(\text{depth}/\text{thickness})^3`$ on every side, $`\beta`$ set by a
  continuum round-trip reflection of $`10^{-10}`$ at normal incidence; it enters as the
  anisotropic coefficients $`s_z/s_x`$, $`s_x/s_z`$ and the mass factor $`s_x s_z`$, which keep
  the matrix symmetric. The medium is continued into the layer with its edge values. On a
  30 × 30 mm homogeneous grid a 20-cell layer leaves the Green's function where a 40-cell
  layer does to $`10^{-6}`$ of the field (order 2, or $`10^{-6}`$, does not).

* **Sources and receivers.** A point off the nodes uses cubic Lagrange weights on the 4 × 4
  nodes around it, the same on injection and on sampling. A unit node source of the compact
  scheme radiates $`1/(1 - (kh)^2/12)`$ too strongly (the scheme's consistent right-hand
  side is $`(1 + h^2 \nabla^2/12)\, s`$); applying that operator to the source alone would
  break the symmetry, so its far-field value multiplies every Green's function instead. It is
  one scalar and cancels in every ratio of two fields on the same grid, which is all the
  experiment uses. The obliquity source is a fourth-order central difference in $`z`$.

* **Solve.** `scipy.sparse.linalg.splu` with COLAMD ordering, factorised once per medium and
  frequency, one pair of triangular solves per source. `periodic_x` replaces the lateral PML
  by a periodic wrap (a line of sources is then a plane wave: used for slab transmission).

Cost, verified (one thread): 700 × 450 nodes plus PML = 363,340 unknowns, 64 M non-zeros in the
factors $`L + U`$, 4.0 s to factorise and 8.8 s for 128 sources on a lightly loaded machine; the
same voxels at 50 µm, 1,453,360 unknowns, 8.5 GB peak, about 2 minutes per medium on a loaded
one.

---

## 4. The synthetic skull

Three layers (outer table, diploe, inner table: dense cortical bone on either side of a spongy
trabecular layer) between four interfaces; the local thickness is $`T_0 (1 + s_T\, u(x))`$ and
each interface carries its own roughness $`r_i(x)`$; $`u`$ and the $`r_i`$ are independent
Gaussian random functions with Gaussian autocorrelation, drawn as Fourier series in a fixed order
so that the same [seed](../GLOSSARY.md#seed-and-cell) gives the same skull on any grid.

| quantity | value | source |
|---|---|---|
| cortical bone | 2800 m/s, 1850 kg/m³, 4 dB/cm at 500 kHz | Aubry et al., JASA 152, 1003 (2022), Table I (checked against the open-access text) |
| trabecular bone | 2300 m/s, 1700 kg/m³, 8 dB/cm at 500 kHz | same table |
| layer proportions | 1.5 : 4 : 1 | that paper's multi-layer benchmark (6.5 mm in total); kept for 2.5 and 4 mm: an assumption |
| absorption at 2 MHz | 18.4 and 36.8 dB/cm | $`f^{1.1}`$ from 500 kHz: the appendix's own exponent (D.3) |
| fluid on both sides | 1540 m/s, 1000 kg/m³, lossless | the harness's medium |
| standoff of the outer surface | 5 mm | assumption (scalp and coupling) |
| thickness variation | 5 % rms, FWHM 3.3 mm | assumption, sized to the aberration literature (below) |
| interface roughness | 50 µm rms, FWHM 1 mm, on each interface | assumption |

In the table, rms is a root-mean-square value and FWHM a full width at half maximum.

The assumptions were sized so that the arrival-time aberration is of the order measured
through skull bone: 31 and 45 ns rms with a correlation length near 3.3 mm on castings of
temporal bone (Ivancevich et al., IEEE Trans. UFFC 2006-2009; figures from abstracts found
by a web search, not checked against the papers). What the skulls of the development run
actually produce is in section 7.

**Voxelised, and why.** The skull is voxelised, built from cells that each hold one material: a
node belongs to the layer its centre lies in, so every face sits half-way between two rows of
nodes. A one-dimensional prototype of the scheme
(`experiments/probes/fullwave_interface_1d.py`: normal incidence, 2.5 to 6.5 mm slabs,
verified) gives a transmission error of 0.7 to 1.3 % with the faces there, and 3 to 13 % when
a face is placed elsewhere in a cell by averaging the two materials on the node and edge
grids (0.6 to 2.7 % at 50 µm): at 7.7 points per wavelength a cut cell is not small.

The price of voxelising: each interface is rounded to the 100 µm lattice, which adds 29 µm rms to
its roughness (58 µm instead of 50). A finer solver grid does not re-draw the skull:
`skull.refine` copies each voxel onto 2 × 2 finer nodes, so both grids solve the same medium and
the comparison measures the solver alone.

---

## 5. The screen fit and what is reported

`fit_screen(G_true, G_ref, patch_index)`: for each patch, the least-squares gain of element
$`m`$,

```math
g_m = \frac{\sum_x \overline{G_{\mathrm{ref}}}\, G_{\mathrm{true}}}{\sum_x \lvert G_{\mathrm{ref}} \rvert^2},
```

and for each point the two-way error

```math
\varepsilon_K(x) = \frac{\lVert a a^{T} - b b^{T} \rVert_F}{\lVert a a^{T} \rVert_F}, \qquad a = G_{\mathrm{true}}[:, x], \quad b = g \odot G_{\mathrm{ref}}[:, x]
```

(between $`\sqrt{2}`$ and 2 times the one-way relative error; computed without forming the
matrices and without cancellation). Here $`G_{\mathrm{true}}`$ holds the solver's Green's
functions through the skull, $`G_{\mathrm{ref}}`$ those of the reference (below), $`\odot`$ is a
product element by element and $`\lVert \cdot \rVert_F`$ the Frobenius norm (the root of the sum of
squared magnitudes).

Per point it also returns the amplitude part (true phases, model magnitudes), the phase part (the
reverse), `eps_scaled` (one free complex amplitude per point) and, when the lateral derivative of
the reference is supplied, `eps_registered` (amplitude and position both free: the error a fit of
the source's position cannot absorb as a [bias](../GLOSSARY.md#bias)).

E13 uses two references: **free-space** (the homogeneous fluid on the same grid: the harness's
model as coded; dispersion, the grid's small error in wave speed, and source discretisation
cancel) and **plate** (the same skull with its randomness switched off: what a steering model that
knows the nominal plate would leave). And two layouts: **centred** (one patch on the axis) and
**tiled** (the whole 60 mm ROI, the region of interest, tiled and averaged over all points).
Patch sizes 0.2 to 60 mm; ROI points every 100 µm.

---

## 6. Validations

Tolerances were fixed before the first run of each test, with two exceptions: the
Green's-function amplitude tolerances were set after a first comparison exposed the source
normalisation above (they are derived from the scheme's error terms, not from the measured
values), and the 1.5 % pin on the 100 µm slab figure is after the fact. Numbers are from
`experiments/probes/fullwave_checks.py`, which calls the functions the tests assert on.

| check | tolerance | measured | verdict |
|---|---|---|---|
| reciprocity, random lossy medium with density contrast, off-node points (nine-point / five-point / periodic) | $`10^{-10}`$ | $`3.0\times10^{-15}`$ / $`2.2\times10^{-15}`$ / $`5.7\times10^{-15}`$ | pass |
| reciprocity of the obliquity source against dipole reception | $`10^{-10}`$ | $`1.4\times10^{-15}`$ | pass |
| reciprocity through a 4 mm layered skull at the [operating point](../GLOSSARY.md#operating-point) (8 elements × 8 ROI points) | $`10^{-10}`$ | $`8.0\times10^{-14}`$ | pass |
| phase-velocity error at 7.7 points per wavelength, worst direction | $`< 1.5\times10^{-3}`$ | $`9.51\times10^{-4}`$ (five-point: $`2.92\times10^{-2}`$) | pass |
| the solver's own wavenumber against the dispersion relation (axis, diagonal) | agree to $`10^{-4}`$ | $`-9.510\times10^{-4}`$ / $`-9.510\times10^{-4}`$ and $`+1.506\times10^{-4}`$ / $`+1.506\times10^{-4}`$ | pass |
| Green's function against $`(i/4)\, H_0^{(1)}(kr)`$ (conjugated), plain, $`kr`$ up to 287 | $`9.5\times10^{-4}\, kr + 5\times10^{-3}`$ (stated from the dispersion figure) | largest error 0.202; largest excess over $`9.5\times10^{-4}\, kr`$: $`6\times10^{-5}`$ | pass |
| the same with the stencil's wavenumber along each ray, points on nodes | $`5\times10^{-3}`$ | $`1.9\times10^{-3}`$ ($`2.3\times10^{-3}`$ on the 70 × 45 mm grid) | pass |
| the same, points off nodes / source off its node | $`1.5\times10^{-2}`$ | $`1.15\times10^{-2}`$ / $`1.09\times10^{-2}`$ ($`1.24\times10^{-2}`$ / $`1.14\times10^{-2}`$ full grid) | pass |
| obliquity source against $`-(1/4)\, H_1^{(2)}(kr) \cos\theta`$ | $`2\times10^{-2}`$ | $`1.45\times10^{-2}`$ | pass |
| slab transmission at normal incidence, complex, 100 µm: cortical 2.5 mm lossless / cortical 2.5 mm / cortical 6.5 mm / trabecular 4 mm | $`10^{-2}`$ | $`1.34\times10^{-2}`$ / $`1.07\times10^{-2}`$ / $`9.2\times10^{-3}`$ / $`7.4\times10^{-3}`$ | **two fail**, two pass |
| the same voxels at 50 µm | $`10^{-2}`$ | $`2.6\times10^{-3}`$ / $`2.1\times10^{-3}`$ / $`1.7\times10^{-3}`$ / $`1.0\times10^{-3}`$ | pass |
| explicit one-node inclusion against the Born product (the single-scattering prediction), strength $`\delta(k^2)\, h^2`$, nothing fitted (monopole / obliquity elements) | $`10^{-2}`$ | $`2.9\times10^{-3}`$ / $`2.9\times10^{-3}`$ | pass |

**The failed expectation.** At the working sampling the transmitted amplitude of a thin slab
comes out 1.1 to 1.3 % low (the phase is right to $`10^{-3}`$ rad): the interface error of the
scheme is second order, with a constant that 7.7 points per wavelength does not make small. It
falls five-fold at 50 µm. The two cases are strict-xfail tests (marked as expected to fail, and
reported if they start to pass), so they stay visible. What it does to the experiment's quantity
is measured directly by the refinement check of section 7, which solves the same voxels at 50 µm.

**A check that owes nothing to the solver.** For the flat slab the error has a closed-form
estimate: a plate of index $`n = c_{\mathrm{bone}}/c_{\mathrm{fluid}}`$ makes the source look
deeper, $`D_{\mathrm{eff}} = D + t\,(n - 1)`$ (paraxial, that is for small angles), so a source
moved by $`dx`$ tilts the true wavefront by $`k\, dx\, X/D_{\mathrm{eff}}`$ where free-space
steering has $`k\, dx\, X/D`$ ($`D`$ the source's depth, $`t`$ the plate's thickness, $`X`$ an
element's lateral position), and for a centred patch of size $`L`$

```math
\varepsilon_K = \sqrt{2}\, k\, \mathrm{rms}(X) \left( \frac{1}{D} - \frac{1}{D_{\mathrm{eff}}} \right) \frac{L}{4}.
```

| slab | $`\varepsilon_K`$ at 1 mm, solver | ray estimate | ratio |
|---|---|---|---|
| 2.5 mm | 0.0256 | 0.0272 | 0.94 |
| 4 mm | 0.0387 | 0.0423 | 0.92 |
| 6.5 mm | 0.0608 | 0.0656 | 0.93 |

---

## 7. E13 development run

**This is a [development run](../GLOSSARY.md#development-run)**, made on the scratch machine
while the track was being built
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
The slab has none (about 1 ns). In practice the rough and smooth skulls delay the wave by amounts
in the range measured through real bone, which is what they were sized to do.

### 7.2 The error against patch size

The tables below give the two-way error $`\varepsilon_K`$ of section 5 for each patch size, from
0.2 to 60 mm.

**$`\varepsilon_K`$, centred patch, free-space reference** (mean over seeds, 95 % Student-t
interval)

| skull | 0.2 mm | 0.5 mm | 1 mm | 2 mm | 5 mm | 10 mm | 20 mm | 60 mm |
|---|---|---|---|---|---|---|---|---|
| layered 2.5 mm | $`1.4\times10^{-2}`$ ($`1.3\times10^{-2}`$ to $`1.5\times10^{-2}`$) | $`3.4\times10^{-2}`$ ($`3.2\times10^{-2}`$ to $`3.7\times10^{-2}`$) | $`7.0\times10^{-2}`$ ($`6.5\times10^{-2}`$ to $`7.5\times10^{-2}`$) | $`1.3\times10^{-1}`$ ($`1.3\times10^{-1}`$ to $`1.4\times10^{-1}`$) | $`2.8\times10^{-1}`$ ($`2.7\times10^{-1}`$ to $`3.0\times10^{-1}`$) | $`4.4\times10^{-1}`$ ($`4.2\times10^{-1}`$ to $`4.5\times10^{-1}`$) | $`6.2\times10^{-1}`$ ($`5.8\times10^{-1}`$ to $`6.5\times10^{-1}`$) | $`1.1\times10^{0}`$ ($`1.0\times10^{0}`$ to $`1.1\times10^{0}`$) |
| layered 4 mm | $`1.6\times10^{-2}`$ ($`1.6\times10^{-2}`$ to $`1.7\times10^{-2}`$) | $`4.0\times10^{-2}`$ ($`3.8\times10^{-2}`$ to $`4.2\times10^{-2}`$) | $`8.2\times10^{-2}`$ ($`7.7\times10^{-2}`$ to $`8.6\times10^{-2}`$) | $`1.6\times10^{-1}`$ ($`1.5\times10^{-1}`$ to $`1.7\times10^{-1}`$) | $`3.5\times10^{-1}`$ ($`3.3\times10^{-1}`$ to $`3.6\times10^{-1}`$) | $`5.5\times10^{-1}`$ ($`5.3\times10^{-1}`$ to $`5.8\times10^{-1}`$) | $`7.7\times10^{-1}`$ ($`7.4\times10^{-1}`$ to $`8.1\times10^{-1}`$) | $`1.1\times10^{0}`$ ($`1.0\times10^{0}`$ to $`1.1\times10^{0}`$) |
| layered 6.5 mm | $`2.4\times10^{-2}`$ ($`2.2\times10^{-2}`$ to $`2.5\times10^{-2}`$) | $`5.8\times10^{-2}`$ ($`5.5\times10^{-2}`$ to $`6.2\times10^{-2}`$) | $`1.2\times10^{-1}`$ ($`1.1\times10^{-1}`$ to $`1.3\times10^{-1}`$) | $`2.3\times10^{-1}`$ ($`2.2\times10^{-1}`$ to $`2.4\times10^{-1}`$) | $`5.0\times10^{-1}`$ ($`4.8\times10^{-1}`$ to $`5.2\times10^{-1}`$) | $`7.5\times10^{-1}`$ ($`7.3\times10^{-1}`$ to $`7.7\times10^{-1}`$) | $`9.2\times10^{-1}`$ ($`9.0\times10^{-1}`$ to $`9.3\times10^{-1}`$) | $`1.0\times10^{0}`$ ($`1.0\times10^{0}`$ to $`1.0\times10^{0}`$) |
| smooth 2.5 mm | $`6.5\times10^{-3}`$ ($`6.1\times10^{-3}`$ to $`6.9\times10^{-3}`$) | $`1.6\times10^{-2}`$ ($`1.5\times10^{-2}`$ to $`1.7\times10^{-2}`$) | $`3.2\times10^{-2}`$ ($`3.0\times10^{-2}`$ to $`3.5\times10^{-2}`$) | $`6.5\times10^{-2}`$ ($`6.0\times10^{-2}`$ to $`6.9\times10^{-2}`$) | $`1.6\times10^{-1}`$ ($`1.5\times10^{-1}`$ to $`1.7\times10^{-1}`$) | $`2.9\times10^{-1}`$ ($`2.7\times10^{-1}`$ to $`3.1\times10^{-1}`$) | $`5.1\times10^{-1}`$ ($`4.8\times10^{-1}`$ to $`5.4\times10^{-1}`$) | $`1.1\times10^{0}`$ ($`1.1\times10^{0}`$ to $`1.2\times10^{0}`$) |
| smooth 4 mm | $`1.1\times10^{-2}`$ ($`9.8\times10^{-3}`$ to $`1.2\times10^{-2}`$) | $`2.6\times10^{-2}`$ ($`2.4\times10^{-2}`$ to $`2.9\times10^{-2}`$) | $`5.4\times10^{-2}`$ ($`4.9\times10^{-2}`$ to $`6.0\times10^{-2}`$) | $`1.1\times10^{-1}`$ ($`9.7\times10^{-2}`$ to $`1.2\times10^{-1}`$) | $`2.6\times10^{-1}`$ ($`2.3\times10^{-1}`$ to $`2.8\times10^{-1}`$) | $`4.6\times10^{-1}`$ ($`4.2\times10^{-1}`$ to $`5.0\times10^{-1}`$) | $`7.2\times10^{-1}`$ ($`6.9\times10^{-1}`$ to $`7.5\times10^{-1}`$) | $`1.1\times10^{0}`$ ($`1.0\times10^{0}`$ to $`1.1\times10^{0}`$) |
| smooth 6.5 mm | $`2.0\times10^{-2}`$ ($`1.8\times10^{-2}`$ to $`2.1\times10^{-2}`$) | $`4.7\times10^{-2}`$ ($`4.4\times10^{-2}`$ to $`5.1\times10^{-2}`$) | $`9.8\times10^{-2}`$ ($`9.0\times10^{-2}`$ to $`1.1\times10^{-1}`$) | $`1.9\times10^{-1}`$ ($`1.8\times10^{-1}`$ to $`2.1\times10^{-1}`$) | $`4.4\times10^{-1}`$ ($`4.1\times10^{-1}`$ to $`4.7\times10^{-1}`$) | $`7.0\times10^{-1}`$ ($`6.8\times10^{-1}`$ to $`7.3\times10^{-1}`$) | $`9.0\times10^{-1}`$ ($`8.8\times10^{-1}`$ to $`9.2\times10^{-1}`$) | $`1.0\times10^{0}`$ ($`1.0\times10^{0}`$ to $`1.1\times10^{0}`$) |
| slab 2.5 mm | $`5.1\times10^{-3}`$ | $`1.2\times10^{-2}`$ | $`2.6\times10^{-2}`$ | $`5.1\times10^{-2}`$ | $`1.3\times10^{-1}`$ | $`2.7\times10^{-1}`$ | $`5.3\times10^{-1}`$ | $`1.1\times10^{0}`$ |
| slab 4 mm | $`7.7\times10^{-3}`$ | $`1.9\times10^{-2}`$ | $`3.9\times10^{-2}`$ | $`7.8\times10^{-2}`$ | $`2.0\times10^{-1}`$ | $`3.9\times10^{-1}`$ | $`6.9\times10^{-1}`$ | $`1.1\times10^{0}`$ |
| slab 6.5 mm | $`1.2\times10^{-2}`$ | $`2.9\times10^{-2}`$ | $`6.1\times10^{-2}`$ | $`1.2\times10^{-1}`$ | $`3.0\times10^{-1}`$ | $`5.6\times10^{-1}`$ | $`8.4\times10^{-1}`$ | $`1.0\times10^{0}`$ |

**$`\varepsilon_K`$, tiled ROI, free-space reference**

| skull | 0.2 mm | 0.5 mm | 1 mm | 2 mm | 5 mm | 10 mm | 20 mm | 60 mm |
|---|---|---|---|---|---|---|---|---|
| layered 2.5 mm | $`1.8\times10^{-2}`$ ($`1.7\times10^{-2}`$ to $`1.8\times10^{-2}`$) | $`4.3\times10^{-2}`$ ($`4.2\times10^{-2}`$ to $`4.5\times10^{-2}`$) | $`8.8\times10^{-2}`$ ($`8.5\times10^{-2}`$ to $`9.1\times10^{-2}`$) | $`1.7\times10^{-1}`$ ($`1.6\times10^{-1}`$ to $`1.8\times10^{-1}`$) | $`3.6\times10^{-1}`$ ($`3.5\times10^{-1}`$ to $`3.7\times10^{-1}`$) | $`5.7\times10^{-1}`$ ($`5.5\times10^{-1}`$ to $`5.9\times10^{-1}`$) | $`8.4\times10^{-1}`$ ($`8.1\times10^{-1}`$ to $`8.7\times10^{-1}`$) | $`1.1\times10^{0}`$ ($`1.0\times10^{0}`$ to $`1.1\times10^{0}`$) |
| layered 4 mm | $`2.1\times10^{-2}`$ ($`2.0\times10^{-2}`$ to $`2.1\times10^{-2}`$) | $`5.1\times10^{-2}`$ ($`5.0\times10^{-2}`$ to $`5.2\times10^{-2}`$) | $`1.0\times10^{-1}`$ ($`1.0\times10^{-1}`$ to $`1.1\times10^{-1}`$) | $`2.0\times10^{-1}`$ ($`2.0\times10^{-1}`$ to $`2.1\times10^{-1}`$) | $`4.3\times10^{-1}`$ ($`4.3\times10^{-1}`$ to $`4.4\times10^{-1}`$) | $`6.8\times10^{-1}`$ ($`6.7\times10^{-1}`$ to $`6.9\times10^{-1}`$) | $`9.3\times10^{-1}`$ ($`9.1\times10^{-1}`$ to $`9.6\times10^{-1}`$) | $`1.1\times10^{0}`$ ($`1.0\times10^{0}`$ to $`1.1\times10^{0}`$) |
| layered 6.5 mm | $`2.8\times10^{-2}`$ ($`2.7\times10^{-2}`$ to $`2.9\times10^{-2}`$) | $`6.8\times10^{-2}`$ ($`6.5\times10^{-2}`$ to $`7.1\times10^{-2}`$) | $`1.4\times10^{-1}`$ ($`1.3\times10^{-1}`$ to $`1.4\times10^{-1}`$) | $`2.7\times10^{-1}`$ ($`2.6\times10^{-1}`$ to $`2.8\times10^{-1}`$) | $`5.6\times10^{-1}`$ ($`5.4\times10^{-1}`$ to $`5.8\times10^{-1}`$) | $`8.1\times10^{-1}`$ ($`7.8\times10^{-1}`$ to $`8.3\times10^{-1}`$) | $`9.8\times10^{-1}`$ ($`9.6\times10^{-1}`$ to $`1.0\times10^{0}`$) | $`1.0\times10^{0}`$ ($`1.0\times10^{0}`$ to $`1.0\times10^{0}`$) |
| smooth 2.5 mm | $`1.1\times10^{-2}`$ ($`1.0\times10^{-2}`$ to $`1.1\times10^{-2}`$) | $`2.6\times10^{-2}`$ ($`2.5\times10^{-2}`$ to $`2.7\times10^{-2}`$) | $`5.4\times10^{-2}`$ ($`5.1\times10^{-2}`$ to $`5.7\times10^{-2}`$) | $`1.1\times10^{-1}`$ ($`1.0\times10^{-1}`$ to $`1.1\times10^{-1}`$) | $`2.6\times10^{-1}`$ ($`2.5\times10^{-1}`$ to $`2.7\times10^{-1}`$) | $`4.8\times10^{-1}`$ ($`4.6\times10^{-1}`$ to $`5.0\times10^{-1}`$) | $`8.6\times10^{-1}`$ ($`8.1\times10^{-1}`$ to $`9.1\times10^{-1}`$) | $`1.1\times10^{0}`$ ($`1.1\times10^{0}`$ to $`1.2\times10^{0}`$) |
| smooth 4 mm | $`1.6\times10^{-2}`$ ($`1.5\times10^{-2}`$ to $`1.6\times10^{-2}`$) | $`3.8\times10^{-2}`$ ($`3.7\times10^{-2}`$ to $`4.0\times10^{-2}`$) | $`7.9\times10^{-2}`$ ($`7.5\times10^{-2}`$ to $`8.2\times10^{-2}`$) | $`1.6\times10^{-1}`$ ($`1.5\times10^{-1}`$ to $`1.6\times10^{-1}`$) | $`3.7\times10^{-1}`$ ($`3.6\times10^{-1}`$ to $`3.9\times10^{-1}`$) | $`6.4\times10^{-1}`$ ($`6.2\times10^{-1}`$ to $`6.6\times10^{-1}`$) | $`9.4\times10^{-1}`$ ($`8.9\times10^{-1}`$ to $`9.9\times10^{-1}`$) | $`1.1\times10^{0}`$ ($`1.0\times10^{0}`$ to $`1.1\times10^{0}`$) |
| smooth 6.5 mm | $`2.3\times10^{-2}`$ ($`2.3\times10^{-2}`$ to $`2.4\times10^{-2}`$) | $`5.7\times10^{-2}`$ ($`5.5\times10^{-2}`$ to $`5.9\times10^{-2}`$) | $`1.2\times10^{-1}`$ ($`1.1\times10^{-1}`$ to $`1.2\times10^{-1}`$) | $`2.3\times10^{-1}`$ ($`2.2\times10^{-1}`$ to $`2.4\times10^{-1}`$) | $`5.1\times10^{-1}`$ ($`4.9\times10^{-1}`$ to $`5.3\times10^{-1}`$) | $`7.9\times10^{-1}`$ ($`7.6\times10^{-1}`$ to $`8.2\times10^{-1}`$) | $`9.9\times10^{-1}`$ ($`9.7\times10^{-1}`$ to $`1.0\times10^{0}`$) | $`1.0\times10^{0}`$ ($`1.0\times10^{0}`$ to $`1.1\times10^{0}`$) |
| slab 2.5 mm | $`1.5\times10^{-2}`$ | $`3.6\times10^{-2}`$ | $`7.4\times10^{-2}`$ | $`1.5\times10^{-1}`$ | $`3.6\times10^{-1}`$ | $`6.4\times10^{-1}`$ | $`9.2\times10^{-1}`$ | $`1.1\times10^{0}`$ |
| slab 4 mm | $`2.0\times10^{-2}`$ | $`4.8\times10^{-2}`$ | $`1.0\times10^{-1}`$ | $`2.0\times10^{-1}`$ | $`4.7\times10^{-1}`$ | $`7.6\times10^{-1}`$ | $`9.7\times10^{-1}`$ | $`1.1\times10^{0}`$ |
| slab 6.5 mm | $`2.8\times10^{-2}`$ | $`6.8\times10^{-2}`$ | $`1.4\times10^{-1}`$ | $`2.8\times10^{-1}`$ | $`6.1\times10^{-1}`$ | $`8.5\times10^{-1}`$ | $`9.7\times10^{-1}`$ | $`1.0\times10^{0}`$ |

**What the error is made of, at a 1 mm patch** (seed means)

| skull, centred | $`\varepsilon_K`$ | amplitude part | phase part | amplitude free | amplitude and position free | plate reference | plate reference, amplitude and position free |
|---|---|---|---|---|---|---|---|
| layered 2.5 mm | $`6.99\times10^{-2}`$ | $`4.89\times10^{-2}`$ | $`4.98\times10^{-2}`$ | $`6.92\times10^{-2}`$ | $`6.75\times10^{-2}`$ | $`6.92\times10^{-2}`$ | $`6.74\times10^{-2}`$ |
| layered 4 mm | $`8.19\times10^{-2}`$ | $`5.83\times10^{-2}`$ | $`5.75\times10^{-2}`$ | $`8.06\times10^{-2}`$ | $`7.64\times10^{-2}`$ | $`7.81\times10^{-2}`$ | $`7.65\times10^{-2}`$ |
| layered 6.5 mm | $`1.19\times10^{-1}`$ | $`8.59\times10^{-2}`$ | $`8.27\times10^{-2}`$ | $`1.15\times10^{-1}`$ | $`1.10\times10^{-1}`$ | $`1.20\times10^{-1}`$ | $`1.10\times10^{-1}`$ |
| smooth 2.5 mm | $`3.25\times10^{-2}`$ | $`2.04\times10^{-2}`$ | $`2.52\times10^{-2}`$ | $`3.20\times10^{-2}`$ | $`2.67\times10^{-2}`$ | $`2.76\times10^{-2}`$ | $`2.66\times10^{-2}`$ |
| smooth 4 mm | $`5.43\times10^{-2}`$ | $`3.58\times10^{-2}`$ | $`4.04\times10^{-2}`$ | $`5.23\times10^{-2}`$ | $`4.53\times10^{-2}`$ | $`4.71\times10^{-2}`$ | $`4.54\times10^{-2}`$ |
| smooth 6.5 mm | $`9.76\times10^{-2}`$ | $`7.01\times10^{-2}`$ | $`6.82\times10^{-2}`$ | $`9.28\times10^{-2}`$ | $`8.65\times10^{-2}`$ | $`9.47\times10^{-2}`$ | $`8.67\times10^{-2}`$ |
| slab 2.5 mm | $`2.56\times10^{-2}`$ | $`2.27\times10^{-3}`$ | $`2.55\times10^{-2}`$ | $`2.53\times10^{-2}`$ | $`5.31\times10^{-3}`$ | $`1.94\times10^{-16}`$ | $`1.34\times10^{-8}`$ |
| slab 4 mm | $`3.87\times10^{-2}`$ | $`5.04\times10^{-3}`$ | $`3.84\times10^{-2}`$ | $`3.82\times10^{-2}`$ | $`4.96\times10^{-3}`$ | $`1.91\times10^{-16}`$ | $`2.90\times10^{-9}`$ |
| slab 6.5 mm | $`6.08\times10^{-2}`$ | $`1.02\times10^{-2}`$ | $`6.00\times10^{-2}`$ | $`5.99\times10^{-2}`$ | $`3.72\times10^{-3}`$ | $`1.58\times10^{-16}`$ | $`1.24\times10^{-8}`$ |

| skull, tiled | $`\varepsilon_K`$ | inner third of $`\lvert x \rvert`$ | middle third | outer third | amplitude and position free | plate reference | plate reference, amplitude and position free |
|---|---|---|---|---|---|---|---|
| layered 2.5 mm | $`8.80\times10^{-2}`$ | $`7.32\times10^{-2}`$ | $`8.58\times10^{-2}`$ | $`1.05\times10^{-1}`$ | $`8.19\times10^{-2}`$ | $`9.02\times10^{-2}`$ | $`8.25\times10^{-2}`$ |
| layered 4 mm | $`1.04\times10^{-1}`$ | $`8.58\times10^{-2}`$ | $`1.02\times10^{-1}`$ | $`1.24\times10^{-1}`$ | $`9.23\times10^{-2}`$ | $`1.10\times10^{-1}`$ | $`9.36\times10^{-2}`$ |
| layered 6.5 mm | $`1.39\times10^{-1}`$ | $`1.22\times10^{-1}`$ | $`1.36\times10^{-1}`$ | $`1.58\times10^{-1}`$ | $`1.25\times10^{-1}`$ | $`1.72\times10^{-1}`$ | $`1.31\times10^{-1}`$ |
| smooth 2.5 mm | $`5.38\times10^{-2}`$ | $`3.53\times10^{-2}`$ | $`5.02\times10^{-2}`$ | $`7.57\times10^{-2}`$ | $`4.04\times10^{-2}`$ | $`4.59\times10^{-2}`$ | $`4.10\times10^{-2}`$ |
| smooth 4 mm | $`7.86\times10^{-2}`$ | $`5.62\times10^{-2}`$ | $`7.56\times10^{-2}`$ | $`1.04\times10^{-1}`$ | $`5.80\times10^{-2}`$ | $`7.26\times10^{-2}`$ | $`5.92\times10^{-2}`$ |
| smooth 6.5 mm | $`1.17\times10^{-1}`$ | $`1.00\times10^{-1}`$ | $`1.15\times10^{-1}`$ | $`1.35\times10^{-1}`$ | $`9.48\times10^{-2}`$ | $`1.38\times10^{-1}`$ | $`1.01\times10^{-1}`$ |
| slab 2.5 mm | $`7.36\times10^{-2}`$ | $`3.81\times10^{-2}`$ | $`6.84\times10^{-2}`$ | $`1.14\times10^{-1}`$ | $`1.55\times10^{-2}`$ | $`2.13\times10^{-16}`$ | $`2.34\times10^{-8}`$ |
| slab 4 mm | $`9.98\times10^{-2}`$ | $`5.04\times10^{-2}`$ | $`9.22\times10^{-2}`$ | $`1.57\times10^{-1}`$ | $`1.23\times10^{-2}`$ | $`2.06\times10^{-16}`$ | $`2.59\times10^{-8}`$ |
| slab 6.5 mm | $`1.41\times10^{-1}`$ | $`7.26\times10^{-2}`$ | $`1.28\times10^{-1}`$ | $`2.21\times10^{-1}`$ | $`9.15\times10^{-3}`$ | $`2.03\times10^{-16}`$ | $`2.49\times10^{-8}`$ |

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

1. **$`\varepsilon_K`$ grows in proportion to the patch**, from the smallest patch measured up to
   a few millimetres: 0.070, 0.082 and 0.119 per mm of patch for the rough skull at 2.5, 4 and
   6.5 mm (centred), 0.033, 0.054 and 0.098 for the smooth one, 0.026, 0.039 and 0.061 for the
   flat slab. It saturates near 1 (no model at all) from about 20 mm.

2. **The $`2\times10^{-2}`$ bar is crossed below a millimetre in every case**: at 0.31, 0.26 and
   under 0.2 mm for the rough skull, 0.63, 0.39 and 0.21 mm for the smooth one, 0.79, 0.53 and
   0.36 mm for the flat slab (centred patch; over the tiled ROI the sizes are smaller still).
   The measured two-way
   [point-spread function (PSF)](../GLOSSARY.md#point-spread-function-and-sidelobes) width
   $`w`$ is 1.08 mm.

3. **For $`\varepsilon_K`$ itself the $`1.9\times10^{-3}`$ bar is below the smallest patch
   measured, 0.2 mm (two ROI points), in every case and every seed.** At 0.2 mm the error is 7 to
   13 times the bar for the rough skull.
   Extended along the proportionality of point 1 the crossing would fall at 0.016 to 0.027 mm
   (rough), 0.019 to 0.058 mm (smooth) and 0.031 to 0.074 mm (slab): an inference, not a
   measurement.

4. **The flat slab's error is geometry, and a position fit absorbs most of it.** It is almost
   all phase, it matches the ray estimate of section 6 (the plate makes the source look
   deeper, so the lateral coordinate is rescaled by 5 to 12 %), and with the amplitude and the
   position of each point free it drops to $`4\times10^{-3}`$ to $`5\times10^{-3}`$ at a 1 mm
   patch; that reading crosses $`2\times10^{-2}`$ at 2.5 to 3.4 mm and $`1.9\times10^{-3}`$ at
   0.39 to 0.64 mm. Against the plate reference the slab has no error at all (it is the plate).

5. **The rough and smooth skulls' error is not geometry.** Amplitude and phase parts are of
   equal size; freeing the amplitude and the position of each point, or steering through the
   nominal plate, moves the $`2\times10^{-2}`$ crossing by 0.13 mm at most. Each element's
   response changes with the source position in its own way.

6. **Off axis it is worse** (inner, middle and outer thirds of $`\lvert x \rvert`$ in the tiled
   table), but the outer figures belong to the fluid model: those paths are beyond the critical
   angle (the angle past which this fluid model transmits almost nothing through bone; section 8).

### 7.3 Why, and how much rests on the assumptions

A thin-screen ray estimate reproduces the phase part. A source moved by $`dx`$ moves the point
where the ray to element $`m`$ crosses an interface at depth $`z_i`$ by $`dx\, z_i/D`$ ($`D`$ the
[focal depth](../GLOSSARY.md#focal-plane)), so the element's phase changes by that interface's
lateral phase gradient times $`z_i/D`$.

For a Gaussian-correlated height error the rms gradient is
$`k_{\mathrm{contrast}} \cdot \mathrm{rms}/l`$ ($`l = \mathrm{FWHM}/2.355`$; the contrast in
wavenumber is 3.67 rad/mm across a fluid-cortical face and 0.98 across a cortical-trabecular one),
the four roughness terms add in quadrature, the thickness term adds to them, and
$`\varepsilon_{\mathrm{phase}} = \sqrt{2} \cdot (\text{sum over interfaces}) \cdot L/4`$:

| skull | roughness term, rad per mm of source displacement (58 µm rms on four faces) | thickness term (5 % rms, FWHM 3.3 mm) | estimate of the phase part at $`L = 1`$ mm | measured | measured / estimate |
|---|---|---|---|---|---|
| rough 2.5 mm | 0.117 | 0.051 | 0.045 | 0.050 | 1.10 |
| rough 4 mm | 0.133 | 0.098 | 0.059 | 0.058 | 0.98 |
| rough 6.5 mm | 0.162 | 0.203 | 0.092 | 0.083 | 0.90 |
| smooth 2.5 mm | - | 0.051 | 0.018 | 0.025 | 1.39 |
| smooth 4 mm | - | 0.098 | 0.035 | 0.040 | 1.16 |
| smooth 6.5 mm | - | 0.203 | 0.072 | 0.068 | 0.95 |

(The estimate is arithmetic on the config, not a run; 58 µm is the 50 µm roughness after
voxelising.) Four things follow.

* **The roughness assumption carries 18 to 54 % of the rough skull's error** (most for the
  thin skull): the smooth kind, which has the casting measurements' correlation length, gives
  0.46 to 0.82 of the rough kind's error.

* **The voxel pitch carries about a tenth of the rough skull's error and less of the smooth
  one's.** Re-drawing the 4 mm skulls of the first seed on a 50 µm lattice (finer voxels, the
  same solver accuracy) lowers $`\varepsilon_K`$ at small patches by 13 % for the rough skull and
  4 % for the smooth one (centred; 12 % and 7 % tiled), and moves the $`2\times10^{-2}`$ crossing
  from 0.25 to 0.30 mm and from 0.37 to 0.38 mm (7.4).

* **The standoff (the gap between the array and the skull's outer surface) matters in
  proportion.** With the outer surface 1 mm from the array instead of 5 mm (four seeds of the
  rough 4 mm skull, a probe outside the experiment), $`\varepsilon_K`$ at a 1 mm patch is 0.047
  against 0.082 and the $`2\times10^{-2}`$ crossing 0.44 to 0.46 mm against 0.26 mm.

* **An estimate from the literature alone lands in the same place** (inference): 31 to 45 ns
  rms with a 3.3 mm FWHM is a gradient of 0.28 to 0.40 rad/mm at 2 MHz; with the skull 7 to
  9 mm from the array and the source at 40 mm that is a phase part of 0.017 to 0.032 at 1 mm,
  so $`2\times10^{-2}`$ is reached at 0.6 to 1.2 mm from the phase alone, and
  $`1.9\times10^{-3}`$ at 0.06 to 0.11 mm.

**Against the design review's risk 3** ("patch size at $`\varepsilon_K = 2\times10^{-2}`$ below
3.5 mm breaks C.2's patch budget; below $`w`$, or a floor above $`2\times10^{-2}`$, breaks the
premise"): in this model the patch over which one per-element screen holds to
$`2\times10^{-2}`$ is 0.2 to 0.8 mm, below $`w = 1.08`$ mm, for every skull tried including the
flat plate; the only reading that exceeds $`w`$ is the flat plate with the position of each
source fitted (2.5 to 3.4 mm centred, 1.3 to 1.8 mm tiled), and no reading reaches 3.5 mm. To
$`1.9\times10^{-3}`$ no patch of 0.2 mm or more holds, except the flat plate with positions
fitted (0.4 to 0.6 mm).

The model is two-dimensional, fluid and synthetic (section 8); within it the result is converged
(7.4) and agrees with two estimates that do not use the solver (the plate's ray estimate in
section 6, the thin-screen estimate above). In practice this means that, within this model, the
result falls on the side of risk 3 that the review says breaks the premise (a patch smaller than
$`w`$), not only on the side that breaks C.2's patch budget.

### 7.4 Checks of the run

**Checks** (run passed = True; hash d218f76c42c1)

| check | what changes | gates | tolerance | largest change of `eps_centred` | of `eps_tiled` | verdict |
|---|---|---|---|---|---|---|
| refine | `{'fullwave.refine': 2}` on `{'fullwave.skull.kind': 'layered', 'fullwave.skull.thickness_mm': 4.0}` | True | 0.1 | 0.013 | 0.009 | pass |
| pml | `{'fullwave.pml_mm': 4.0}` on `{'fullwave.skull.kind': 'layered', 'fullwave.skull.thickness_mm': 4.0}` | True | 0.1 | 0.000 | 0.000 | pass |
| lattice | `{'fullwave.dx_um': 50}` on `{'fullwave.skull.kind': 'layered', 'fullwave.skull.thickness_mm': 4.0}` | False | 0.1 | 0.139 | 0.116 | FAIL |
| lattice_smooth | `{'fullwave.dx_um': 50}` on `{'fullwave.skull.kind': 'smooth', 'fullwave.skull.thickness_mm': 4.0}` | False | 0.1 | 0.042 | 0.065 | pass |

The run's own printout of the four checks:

```text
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
```

The two solver checks pass with a wide margin: the same voxels at 50 µm move no
$`\varepsilon_K`$ by more than 1.3 % (tolerance 10 %), and doubling the PML moves the
$`2\times10^{-2}`$ crossing in its sixth digit.
The two lattice checks are for information and do not gate (the table prints their verdict
against the same 10 % only for comparison): they change the skull, not the solver.

### 7.5 Broadband probe: a depth gate around a point target (item 6 of the brief)

A development probe (`experiments/probes/fullwave_broadband.py`, analysis in
`asterism/fullwave/broadband.py`), not an experiment: one target on the axis at the focal
depth; the flat slab and four seeds (1000 to 1003) of the rough skull at each thickness;
31 frequencies from 1.4 to 2.6 MHz on the 100 µm lattice.

With every trace aligned on the target's delay, a gate (a window in time on each echo, which
selects a range of depth) acts on the echo as a weight per frequency, so the gated, demodulated
matrix is

```math
Y = \sum_f W(f)\, S(f)\, T(f)\, T(f)^{T},
```

with $`T_m(f) = G_{\mathrm{true}}/G_{\mathrm{ref}}`$ the skull's transfer function (its effect on
the signal at each frequency) on element $`m`$'s path, $`S`$ a raised-cosine pulse spectrum over
the band (pulse envelope 1.55 µs FWHM) and $`W`$ the transform of a Tukey gate (a time window with
tapered edges) centred on the echo.

A matrix is rank one when it has the outer-product form of section 1, a single point seen through
a per-element screen; $`s_2/s_1`$, its second singular value over its first, measures how far it
is from that form. Two limits are tests (`tests/test_fullwave_broadband.py`): gating nothing gives
the single-frequency matrix, rank one whatever $`T`$ is; and a second arrival of relative size
$`r`$ costs rank only at order $`r^2`$, where the gate treats the doubly delayed arrival
differently from the product of the singly delayed ones. A pure delay per element costs rank only
where the gate truncates the pulse (the first version of that test expected otherwise and was
wrong).

31 frequencies 1.4 to 2.6 MHz; raised-cosine pulse; Tukey gate (taper 0.25) centred on the echo;
bar 0.0019. Depth gate $`= ct/2`$: 2 µs = 1.5 mm, 3 µs = 2.3 mm, 4 µs = 3.1 mm, 6 µs = 4.6 mm,
8 µs = 6.2 mm, 12 µs = 9.2 mm, 16 µs = 12.3 mm, 20 µs = 15.4 mm, 24 µs = 18.5 mm

**$`s_2/s_1`$ of the gated matrix, traces aligned on the free-space arrival**

| skull | 2 µs | 3 µs | 4 µs | 6 µs | 8 µs | 12 µs | 16 µs | 20 µs | 24 µs | whole record, no taper |
|---|---|---|---|---|---|---|---|---|---|---|
| slab 2.5 mm | $`5.5\times10^{-4}`$ | $`9.3\times10^{-4}`$ | $`1.0\times10^{-3}`$ | $`4.0\times10^{-3}`$ | $`2.2\times10^{-3}`$ | $`5.5\times10^{-4}`$ | $`9.1\times10^{-5}`$ | $`1.2\times10^{-5}`$ | $`1.4\times10^{-6}`$ | $`2\times10^{-16}`$ |
| slab 4 mm | $`1.1\times10^{-3}`$ | $`3.3\times10^{-4}`$ | $`5.3\times10^{-4}`$ | $`1.3\times10^{-3}`$ | $`1.2\times10^{-3}`$ | $`1.2\times10^{-3}`$ | $`1.7\times10^{-4}`$ | $`6.0\times10^{-5}`$ | $`1.2\times10^{-5}`$ | $`2\times10^{-16}`$ |
| slab 6.5 mm | $`2.5\times10^{-3}`$ | $`1.1\times10^{-3}`$ | $`3.6\times10^{-5}`$ | $`6.0\times10^{-5}`$ | $`4.0\times10^{-4}`$ | $`6.5\times10^{-4}`$ | $`2.2\times10^{-4}`$ | $`1.6\times10^{-4}`$ | $`2.1\times10^{-5}`$ | $`2\times10^{-16}`$ |
| layered 2.5 mm | $`9.5\times10^{-3}`$ ($`8.7\times10^{-3}`$ to $`1.1\times10^{-2}`$) | $`8.2\times10^{-3}`$ ($`7.0\times10^{-3}`$ to $`1.0\times10^{-2}`$) | $`8.5\times10^{-3}`$ ($`6.6\times10^{-3}`$ to $`1.1\times10^{-2}`$) | $`7.8\times10^{-3}`$ ($`6.0\times10^{-3}`$ to $`9.3\times10^{-3}`$) | $`5.2\times10^{-3}`$ ($`4.4\times10^{-3}`$ to $`6.0\times10^{-3}`$) | $`2.4\times10^{-3}`$ ($`1.8\times10^{-3}`$ to $`3.1\times10^{-3}`$) | $`1.4\times10^{-3}`$ ($`1.1\times10^{-3}`$ to $`1.6\times10^{-3}`$) | $`9.3\times10^{-4}`$ ($`8.3\times10^{-4}`$ to $`9.9\times10^{-4}`$) | $`6.2\times10^{-4}`$ ($`5.3\times10^{-4}`$ to $`6.9\times10^{-4}`$) | $`2\times10^{-16}`$ |
| layered 4 mm | $`1.2\times10^{-2}`$ ($`9.3\times10^{-3}`$ to $`1.4\times10^{-2}`$) | $`8.7\times10^{-3}`$ ($`7.2\times10^{-3}`$ to $`1.0\times10^{-2}`$) | $`7.6\times10^{-3}`$ ($`6.0\times10^{-3}`$ to $`9.7\times10^{-3}`$) | $`6.1\times10^{-3}`$ ($`4.5\times10^{-3}`$ to $`8.0\times10^{-3}`$) | $`4.5\times10^{-3}`$ ($`3.3\times10^{-3}`$ to $`6.5\times10^{-3}`$) | $`2.3\times10^{-3}`$ ($`1.8\times10^{-3}`$ to $`3.3\times10^{-3}`$) | $`1.3\times10^{-3}`$ ($`9.9\times10^{-4}`$ to $`1.7\times10^{-3}`$) | $`8.2\times10^{-4}`$ ($`6.5\times10^{-4}`$ to $`1.0\times10^{-3}`$) | $`5.3\times10^{-4}`$ ($`4.4\times10^{-4}`$ to $`6.2\times10^{-4}`$) | $`2\times10^{-16}`$ |
| layered 6.5 mm | $`2.3\times10^{-2}`$ ($`1.3\times10^{-2}`$ to $`3.6\times10^{-2}`$) | $`1.5\times10^{-2}`$ ($`8.7\times10^{-3}`$ to $`2.3\times10^{-2}`$) | $`1.2\times10^{-2}`$ ($`7.3\times10^{-3}`$ to $`1.6\times10^{-2}`$) | $`8.1\times10^{-3}`$ ($`4.7\times10^{-3}`$ to $`1.0\times10^{-2}`$) | $`5.7\times10^{-3}`$ ($`3.5\times10^{-3}`$ to $`7.5\times10^{-3}`$) | $`3.0\times10^{-3}`$ ($`2.2\times10^{-3}`$ to $`3.8\times10^{-3}`$) | $`1.5\times10^{-3}`$ ($`1.2\times10^{-3}`$ to $`2.0\times10^{-3}`$) | $`1.0\times10^{-3}`$ ($`7.2\times10^{-4}`$ to $`1.3\times10^{-3}`$) | $`6.2\times10^{-4}`$ ($`4.0\times10^{-4}`$ to $`7.8\times10^{-4}`$) | $`2\times10^{-16}`$ |

**$`s_2/s_1`$ of the gated matrix, traces aligned on each element's own arrival**

| skull | 2 µs | 3 µs | 4 µs | 6 µs | 8 µs | 12 µs | 16 µs | 20 µs | 24 µs | whole record, no taper |
|---|---|---|---|---|---|---|---|---|---|---|
| slab 2.5 mm | $`1.7\times10^{-4}`$ | $`3.5\times10^{-4}`$ | $`1.4\times10^{-3}`$ | $`4.5\times10^{-3}`$ | $`2.2\times10^{-3}`$ | $`5.7\times10^{-4}`$ | $`9.3\times10^{-5}`$ | $`1.2\times10^{-5}`$ | $`1.4\times10^{-6}`$ | $`2\times10^{-16}`$ |
| slab 4 mm | $`7.7\times10^{-6}`$ | $`2.7\times10^{-5}`$ | $`8.3\times10^{-5}`$ | $`5.1\times10^{-4}`$ | $`1.6\times10^{-3}`$ | $`1.2\times10^{-3}`$ | $`1.9\times10^{-4}`$ | $`5.9\times10^{-5}`$ | $`1.2\times10^{-5}`$ | $`2\times10^{-16}`$ |
| slab 6.5 mm | $`3.1\times10^{-5}`$ | $`1.5\times10^{-5}`$ | $`2.6\times10^{-6}`$ | $`8.1\times10^{-6}`$ | $`5.6\times10^{-5}`$ | $`2.0\times10^{-4}`$ | $`2.2\times10^{-4}`$ | $`1.6\times10^{-4}`$ | $`1.8\times10^{-5}`$ | $`2\times10^{-16}`$ |
| layered 2.5 mm | $`3.8\times10^{-3}`$ ($`3.0\times10^{-3}`$ to $`5.3\times10^{-3}`$) | $`4.1\times10^{-3}`$ ($`3.2\times10^{-3}`$ to $`4.9\times10^{-3}`$) | $`5.9\times10^{-3}`$ ($`4.4\times10^{-3}`$ to $`7.2\times10^{-3}`$) | $`7.4\times10^{-3}`$ ($`5.7\times10^{-3}`$ to $`8.9\times10^{-3}`$) | $`5.3\times10^{-3}`$ ($`4.6\times10^{-3}`$ to $`5.9\times10^{-3}`$) | $`2.4\times10^{-3}`$ ($`1.7\times10^{-3}`$ to $`3.1\times10^{-3}`$) | $`1.3\times10^{-3}`$ ($`1.1\times10^{-3}`$ to $`1.6\times10^{-3}`$) | $`9.1\times10^{-4}`$ ($`7.9\times10^{-4}`$ to $`9.7\times10^{-4}`$) | $`6.2\times10^{-4}`$ ($`5.2\times10^{-4}`$ to $`6.8\times10^{-4}`$) | $`2\times10^{-16}`$ |
| layered 4 mm | $`4.1\times10^{-3}`$ ($`3.9\times10^{-3}`$ to $`4.3\times10^{-3}`$) | $`3.8\times10^{-3}`$ ($`3.6\times10^{-3}`$ to $`4.1\times10^{-3}`$) | $`5.2\times10^{-3}`$ ($`4.3\times10^{-3}`$ to $`6.0\times10^{-3}`$) | $`5.6\times10^{-3}`$ ($`4.3\times10^{-3}`$ to $`7.1\times10^{-3}`$) | $`4.4\times10^{-3}`$ ($`3.4\times10^{-3}`$ to $`6.2\times10^{-3}`$) | $`2.3\times10^{-3}`$ ($`1.8\times10^{-3}`$ to $`3.3\times10^{-3}`$) | $`1.3\times10^{-3}`$ ($`9.7\times10^{-4}`$ to $`1.7\times10^{-3}`$) | $`8.2\times10^{-4}`$ ($`6.3\times10^{-4}`$ to $`9.8\times10^{-4}`$) | $`5.4\times10^{-4}`$ ($`4.2\times10^{-4}`$ to $`6.5\times10^{-4}`$) | $`2\times10^{-16}`$ |
| layered 6.5 mm | $`8.0\times10^{-3}`$ ($`5.7\times10^{-3}`$ to $`9.8\times10^{-3}`$) | $`6.8\times10^{-3}`$ ($`4.3\times10^{-3}`$ to $`8.4\times10^{-3}`$) | $`9.3\times10^{-3}`$ ($`5.4\times10^{-3}`$ to $`1.1\times10^{-2}`$) | $`8.0\times10^{-3}`$ ($`4.2\times10^{-3}`$ to $`1.0\times10^{-2}`$) | $`5.5\times10^{-3}`$ ($`3.2\times10^{-3}`$ to $`7.9\times10^{-3}`$) | $`3.1\times10^{-3}`$ ($`2.1\times10^{-3}`$ to $`4.5\times10^{-3}`$) | $`1.5\times10^{-3}`$ ($`1.2\times10^{-3}`$ to $`2.0\times10^{-3}`$) | $`9.9\times10^{-4}`$ ($`6.6\times10^{-4}`$ to $`1.3\times10^{-3}`$) | $`6.2\times10^{-4}`$ ($`3.6\times10^{-4}`$ to $`9.1\times10^{-4}`$) | $`2\times10^{-16}`$ |

**What the transfer functions look like**

| skull | per-element delay, ns rms about its mean (range over seeds) | mean delay, ns | ripple of $`\lvert T \rvert`$ across the band, rms / mean | $`\lvert T \rvert`$ at 2 MHz, dB |
|---|---|---|---|---|
| slab 2.5 mm | 15.4 (15.4 to 15.4) | -760 | 0.122 | -8.9 |
| slab 4 mm | 28.9 (28.9 to 28.9) | -1215 | 0.190 | -11.6 |
| slab 6.5 mm | 44.3 (44.3 to 44.3) | -1972 | 0.283 | -16.3 |
| layered 2.5 mm | 66.6 (52.4 to 75.7) | -638 | 0.207 | -11.8 |
| layered 4 mm | 90.5 (74.4 to 125.6) | -1006 | 0.327 | -16.3 |
| layered 6.5 mm | 160.0 (126.6 to 234.9) | -1638 | 0.514 | -25.0 |

**The flat slab against the plane-wave formula (element nearest the axis)**

| slab | largest difference of $`\lvert T \rvert`$ from the analytic normal-incidence value over the band | rms difference of phase, rad |
|---|---|---|
| 2.5 mm | 0.041 | 0.007 |
| 4 mm | 0.055 | 0.012 |
| 6.5 mm | 0.077 | 0.015 |

Read with the tables:

* **Verification.** The whole record gives $`s_2/s_1 = 2\times10^{-16}`$ for every skull: the
  single-frequency limit holds on the solver's own transfer functions. The flat slab's transfer
  function on the central element follows the analytic normal-incidence value across the band
  to 4 to 8 % in magnitude (the plate also spreads the wave: $`\sqrt{D/D_{\mathrm{eff}}}`$ is 2.5
  to 6 % below one) and 0.007 to 0.015 rad in phase once a delay is removed; its mean delays
  (-0.76, -1.2, -2.0 µs) are the plate's advance
  $`t\,(1/c_{\mathrm{bone}} - 1/c_{\mathrm{fluid}})`$ to 4 %.

* **Finding.** For the rough skull the gated matrix is not rank one at the $`1.9\times10^{-3}`$
  level for any gate shorter than about 13 µs (10 mm of depth): $`8\times10^{-3}`$ to
  $`2\times10^{-2}`$ at 2 to 4 µs with the traces aligned on the free-space arrival,
  $`4\times10^{-3}`$ to $`9\times10^{-3}`$ with each trace aligned on its own arrival, falling
  through $`2.3\times10^{-3}`$ to $`3.0\times10^{-3}`$ at 12 µs and reaching $`1.3\times10^{-3}`$
  to $`1.5\times10^{-3}`$ at 16 µs and $`5\times10^{-4}`$ to $`6\times10^{-4}`$ at 24 µs. Aligning
  the traces helps only below 6 µs.

  The flat slab stays under the bar except at 2.5 mm under the 6 and 8 µs gates
  ($`4\times10^{-3}`$ and $`2\times10^{-3}`$: the gate edge falls on its reverberation) and, with
  free-space alignment only, at 6.5 mm under the 2 µs gate ($`2.5\times10^{-3}`$: a delay spread
  under a gate that truncates the pulse).

* **Against the review's risk 4** ("$`s_2/s_1`$ above $`1.9\times10^{-3}`$ for every gate that
  excludes the skull's own echo"): not for every gate -- the skull's own echo is some 45 µs ahead
  of the target's, and gates of 16 µs and more are under the bar -- but for every gate shorter
  than the skull's reverberation tail. A 16 µs gate is 12 mm of depth. In practice this means
  that, behind a rough skull, a range gate cannot select a slice of tissue much thinner than
  about 10 mm of depth and still give a point target the rank-one form at the appendix's
  $`1.9\times10^{-3}`$ level.

* **Limits of the probe.** One target; four seeds; the 25 µs period of the synthesis folds
  anything later than 12 µs back into the record, so the 20 and 24 µs columns are the least
  certain; the solver is at 5.9 points per wavelength at 2.6 MHz (interface error about twice
  that at 2 MHz); sound speed is not dispersive; nothing but the target scatters.

---

## 8. Limits

* **Two-dimensional.** Elements are line sources, the skull does not vary out of plane,
  spreading is $`1/\sqrt{r}`$. A second lateral dimension adds aberration gradients along it.

* **Fluid only.** No shear wave (the transverse wave that solid bone also carries). Beyond the
  longitudinal critical angle of cortical bone (33 degrees at 2800 m/s) the model transmits almost
  nothing where a skull converts to shear. At [NA](../GLOSSARY.md#numerical-aperture-na) 0.30 the
  on-axis patch stays below that angle up to a size of about 27 mm; ROI points beyond about 14 mm
  off axis have paths above it, so the outer bands of the tiled figures describe the fluid model.
  At NA 0.85 the model is not usable.

* **A synthetic, voxelised skull.** The thickness variation and above all the interface
  roughness are assumptions (section 4); the result scales with them (section 7). The diploe
  is a homogeneous lossy layer with no trabecular microstructure, which in a real skull
  scatters. The skull is flat on average.

* **One frequency** in E13. The depth gate is a probe on a few skulls (7.5), not an
  experiment with intervals; sound speed is not dispersive.

* **Interface accuracy** at 100 µm is 1 % in transmitted amplitude (section 6).

* **The medium behind the array** is an absorbing boundary: no transducer face, hence no
  reverberation between skull and array. Soft tissue is lossless, as in the harness.

* **$`\varepsilon_K`$ is literal.** The model point and the true point are the same $`x`$.
  `eps_registered` says how much of it a position fit would absorb as bias; no estimator was run
  on full-wave data (stage 5 of the review).

---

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
