# Two lateral dimensions — design, stage 1 (centroids)

Status of every statement in this file is one of **verified** (a test or a run in this
repository asserts or measured it; the test or run is named), **expected** (derived here, not
measured) or **open**. Sections 1–6 were written before any 2-D number was measured; section 7
holds the measurements and says where an expectation failed.

The 1-D harness puts the elements on a line, the sources on a line at the focal depth and the
clutter in the 21 Fourier modes below k_c along that line. Two claims of the appendix need two
lateral dimensions: `D1-null-cost-patch` (the clutter null costs 0.238 dB on a 20 × 20 mm
patch) and `C4-boundary-precision` (an edge of finite length). Stage 1 is point sources only.
Nothing in the 1-D arithmetic is edited: every 2-D module is a sibling with the same call
surface, and the one-row case of the 2-D modules is the 1-D harness (section 6, test a).

## 1. Geometry

- **Aperture.** `array.shape: disc` — `n_elements` positions drawn uniformly over a disc in
  the z = 0 plane, normals +z, diameter `2 z tan(asin NA)` = 25.16 mm at NA 0.30 and 40 mm
  (`geometry/array2d.py::random_sparse_disc`). A disc is what the appendix's count
  N = A·π·k² assumes: the two-way transfer support of a circular aperture is the disc
  |k| ≤ k_max = 2 NA/λ. `array.shape: square` (side = the same diameter) is kept as an arm;
  its support is the square |k_x|, |k_y| ≤ k_max. With 128 elements the mean spacing is
  2.0 mm = 2.6 λ: sparse, unlike the 1-D line (λ/4).
- **Patch.** Sources on a `scene.roi_mm` × `scene.roi_mm` square (20 × 20 mm) centred on the
  axis in the plane z = focal depth (40 mm). Quadrature nodes are cell-centred at
  `operator.quadrature_um` = 100 µm: 200 × 200 = N = 4·10⁴ nodes, flattened row-major (y is
  the slow index). A zero-width axis is one row; then the operator, the clutter modes, the
  evidence map and the fit are the 1-D ones.
- **Steering** is unchanged (`forward/steering.py`: exact path, 1/r, obliquity). A point
  source is still an outer product, so E.7 (rank 1 through any per-element screen) holds.
- **Primitive.** `Centroid2D(x, y, amplitude, level)`; `Operator2D.K`, `dK_dx`, `dK_dy` are
  analytic, d ln a_m/dx_c = (−ik − 2/d_m)(d_c/d_m) + n_c/(d·n). Gains are a constant
  per-element screen (the smooth spatially varying screen of step 4 is not carried to 2-D yet).
- **Width.** The two-way FWHM is measured along four lateral directions through a point and
  the largest is "the local w" (`forward/psf2d.py`). Expected on axis for a filled disc:
  1.029·λz/D = 1.26 mm (line aperture, measured in 1-D: 0.886·λz/D = 1.084 mm).

## 2. Clutter in two dimensions and what the mode count predicts

The field is synthesised, as in 1-D, from the real Fourier modes of the operator's *periodic*
quadrature grid with |k| ≤ k_c, k = (i/L_x, j/L_y) (`forward/clutter2d.py`). On the 20 mm
patch that is the lattice points with i² + j² ≤ (0.18·20)² = 12.96: **37 modes** (1 constant +
18 cos/sin pairs), against the continuum count A·π·k_c² = 40.7 the appendix rounds to 41. The
whitener is the existing `Whitener` built by `from_clutter_basis` from the 37 responses
(`estimator/whiten2d.py`); the null is exact by construction, as in 1-D.

The appendix's argument (D.1): the signal occupies N_s = A·π·k_max² = 763 modes (765 with
k_max rounded to 0.78), the clutter N_c = 41 of them, so the null removes the fraction
N_c/N_s = (k_c/k_max)² = 5.3 % of the signal subspace: −10·log₁₀(1 − N_c/N_s) = **0.238 dB**,
for any patch area. With the 37 modes the harness actually has: **0.216 dB**. In 1-D the same
ratio is k_c/k_max = 23 %, 1.14 dB, and the measured on-axis loss is 3.4 dB.

That argument is exact for a signal spread evenly over the signal subspace. A point source is
not, in two ways (both **expected**, section 7 measures them):

1. *The transfer function is peaked at k = 0.* For a filled disc the two-way transfer function
   is the autocorrelation of a disc, 4× its mean at k = 0. The share of a point response
   inside |k| ≤ k_c is then 17.2 % on axis, **0.82 dB**, not 5.3 % (square aperture: 13.6 %,
   0.64 dB).
2. *Off axis the band empties.* In the raw matrix the clutter sheet is a specular reflector:
   entry (m, q) of a band-limited sheet response comes from the neighbourhood of the midpoint
   of elements m and q, and a point source at r₀ lies in the clutter span only through the
   pairs whose midpoint is within ρ_F = k_c·λ·z/2 = 2.77 mm of r₀. (k_c is 1/√(λz) at this
   operating point, so ρ_F is also the Fresnel-zone radius: about 2.5 clutter modes matter to
   any one source.) For elements uniform on a disc of radius R = 12.6 mm the density of
   midpoints falls with |r₀| as the same disc autocorrelation and is zero beyond R. So the
   loss map is a cone: 0.82 dB at the centre, about 0.40 dB 5 mm out, 0 at the corners
   (14.1 mm > R).

Averaged over the 20 × 20 mm patch the cone gives a lost power fraction of 5–6 %,
**0.22–0.26 dB**: the quoted figure, but by a different route. The mean is
π·ρ_F²/A_patch times the share of midpoints the patch covers, so it is **not** independent of
the patch size, as (k_c/k_max)² is: expected 0.5 dB at 10 mm, 0.10 dB at 30 mm, 0.06 dB at
40 mm, and roughly ∝ k_c² at fixed size. A sparse aperture adds a floor everywhere of about
N_c over the number of distinct Tx–Rx pairs, −10·log₁₀(1 − 37/(M(M+1)/2)): 0.31 dB at 32
elements, 0.08 at 64, 0.02 at 128. The independent review's reduced probe (32–96 elements)
gave 0.38–0.42 dB patch-averaged and 0.83–0.90 dB on axis; those are predictions too.

Limits of this clutter model, carried over from 1-D and more visible here: the field is
periodic on the patch (a band-limited field that is not periodic needs more modes: the patch
is only 3.6 cycles wide), and there is no clutter outside the patch.

## 3. Detection cost and the matrix-free scheme

At N = 4·10⁴ and 128 × 128 elements a dense node Gram is 25.6 GB and is never formed.

- **Steering tables.** A_tx, A_rx: (M, N) complex, 82 MB each (one table when Tx and Rx share
  an aperture and no gains), built in node chunks.
- **Numerator.** The residual is already nulled, so ⟨Π E_j, r⟩ = ⟨E_j, r⟩ = a_jᴴ r conj(b_j):
  one (M × Q)·(Q × N) product and a column-wise sum — 6.5·10⁸ complex multiply-adds.
- **Denominator.** ‖Π E_j‖² = |a_j|²|b_j|² − Σ_k |C_jk|², C_jk = ⟨B_k, E_j⟩ the clutter
  coefficients, an (N × 37) table built once per (operator, whitener): 37 products of the
  numerator's size. No cancellation problem for a centroid (at most ~20 % of its energy is in
  the span; an edge is another matter, section 8).
- **Ranking and exact re-scoring.** The map uses the *base* clutter columns only. When the
  null has been extended (leak projection, accepted-gain projection: up to hundreds of
  columns) the map is a ranking, not the evidence: its 64 highest local maxima
  (8-neighbourhood) are re-scored exactly, |⟨Π E_j, r⟩| / (‖Π E_j‖ σ) with the full projector
  applied to the node's own response, and detection reads only those 64 values. For an
  unextended null the ranking is already exact and re-scoring changes round-off only.
- **Isolation** is the 1-D rule with Euclidean distance: no same-kind peak above −6 dB in the
  annulus 1.5–3 w. Expected consequence in 2-D: the annulus holds ~60 independent cells
  instead of ~5, so a source within ~1.5 dB of the gate meets a noise rival ~10 % of the time
  (1 % in 1-D). The noise-only peak is also higher (≈ √ln 765 σ = 8.2 dB against 6.6 dB).
- **Cost** (expected; measured figures in section 7): whitener ≈ 37 responses + 37 coefficient
  products ≈ 5·10¹⁰ multiply-adds, seconds; evidence map ≈ 0.1 s; a fit ≈ 150 projections of
  a 16 384-vector on 37 columns.

## 4. Fit, bound, peel

- **Fit.** Profile likelihood J(x, y) = |⟨t, r⟩|²/‖t‖², t = Π K(x, y; A = 1): bounded scalar
  searches along x then y (twice) on the candidate node ± 2 dx, widened once on a bound, then
  a Newton polish on the analytic score vector s_c = Re[conj(Â)⟨∂_c t, r − Â t⟩] with a
  central-difference Hessian, to a normalised score below 1e-9 on each axis. With one free
  axis this is `fit.py` step for step.
- **Bound.** Fisher matrix of (x, y) with the complex amplitude profiled out:
  I_cd = (2/σ²)·Re⟨Π_t ∂_c K, Π_t ∂_d K⟩; the per-axis bound is √(I⁻¹)_cc, which includes the
  cost of not knowing the other coordinate (`metrics/crb2d.py`). y is a *real* parameter: it
  must not be projected out as a complex direction.
- **Peel.** `peel2d.peel` is `peel.peel` for centroids: gate, strongest isolated, fit,
  residue rule (a candidate within 3 w of an accepted feature stops the peel), subtract through
  the same projector. Not in stage 1: split guard, joint refit, accepted-gain projection,
  blobs and edges (each raises `NotImplementedError`).
- **Scene.** `generate_scene_2d`: levels with amplitude 12 nm·γ^ℓ, positions by random
  sequential placement with pairwise distance ≥ 6·max(w(r_i), w(r_j)) and ≥ `margin_w`·w from
  the patch edge, w the local measured width. A 20 mm patch holds at most 5 primitives under
  that rule at w ≈ 1.3 mm (four corners and the centre). Depth is `ell_realised` with
  Euclidean distance (within w/10 of an unclaimed truth).
- **SNR.** Unchanged: σ is solved from the matched-filter output of the level-0 primitive
  alone against its unit-norm nulled model.

## 5. Acceptance, fixed in advance

Tests (`tests/test_operator2d.py`, `tests/test_peel2d.py`):

- (a) a collinear aperture with a one-row grid reproduces the 1-D `Operator.K`, `dK_dx`, the
  clutter modes, the projections, the evidence map, and the positions of a peel of the same
  data, to 1e-10 (relative; positions `rtol = atol = 1e-10` in µm);
- (b) band-limited 2-D clutter is nulled to 1e-12; a lone centroid at 60 dB attains its bound
  with rms/CRB ≤ 1.10 on each axis and no bias beyond 3 standard errors;
- (c) on a 50 × 50 grid the matrix-free map equals brute-force evidence, and with a
  leak-extended null the detection after top-64 re-scoring equals brute-force detection;
- (d) the existing suite still ends `226 passed` and `git diff main` touches no existing file
  except the two registry lines in `experiments/library.py`.

Experiment `E14_null_cost_2d` (`experiments/null_cost2d.py`, `configs/experiments/E14_null_cost_2d.yaml`):

- **Statistic.** f_j = Σ_k |⟨B_k, E_j⟩|² / ‖E_j‖², the power fraction of a unit point response
  at node j removed by the null, on the ungained geometry. The judged number is the
  patch-averaged cost −10·log₁₀(1 − mean_j f_j) over all N nodes, averaged over 24 aperture
  draws (layout seeds 0–23), with the 95 % interval over draws.
- **Verdict.** `D1-null-cost-patch` agrees if |measured − 0.238| ≤ 0.1 dB, i.e. 0.138–0.338 dB.
  (The review's falsifying result, "above 0.34 dB", is the upper edge.)
- **Also reported, never judged:** the on-axis cost, the four corners, map percentiles, the
  mean of per-node dB and the sensitivity-weighted mean; one-axis arms around the reference
  cell in patch size (10–40 mm), k_c (0.09–0.36 cycles/mm), element count (32–256), aperture
  shape, element gains (log-normal 0.3) and quadrature step; the formula at each cell.
- **Ladder.** 5 levels at γ = 0.5, ρ_agg ∈ {20, 26, 32, 38} dB, 8 seeds per cell, greedy peel,
  gate 14 dB. If each level costs 6.02 dB the mean depth is 1.5, 2.5, 3.5, 4.5; at 12.04 dB
  it would be 1.0, 1.5, 2.0, 2.5. Judges no claim (32 scenes).

## 6. What "the same call surface" means

| 1-D | 2-D sibling |
|---|---|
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

## 7. Measured

*(filled in after the runs; see the end of this file)*

## 8. Stage 2 — edges of finite length: what it needs

- **A definition of a 2-D edge.** The 1-D edge is erf((x − x₀)/√2σ) over the whole ROI. In
  the plane it needs: a straight segment of length L with centre r₀ and normal n̂ (an angle);
  the profile across it (erf of the signed distance, width σ); what happens at its ends (a
  hard cut is two corners, i.e. two point-like features that detection will find first; a
  taper adds a length scale) and on its far side (a half-plane step has infinite support: in
  1-D the step runs to the ROI ends and its DC part is the k = 0 clutter mode). A closed
  region boundary (a blob's rim) avoids both. The appendix gives none of this.
- **Its parameters and nuisances.** Position is the offset along n̂; the orientation is a new
  nuisance that couples to position at the ends; length and the two end positions are others.
  C.3.1's parity argument (width and contrast odd, position even) must be re-derived for a
  segment: it holds across the edge, not along it.
- **The SNR of an edge.** C.3 writes σ_e = C_e·w/(ρ·√(L/w)). Either ρ is the matched-filter
  SNR of one resolution cell of the edge (then the whole edge has ρ·√(L/w) and C_e multiplies
  a per-cell quantity) or ρ is the SNR of the whole edge (then √(L/w) is a second gain). The
  two differ by √(L/w) = 3 at 10 mm. The harness convention (equal raw energy at the on-axis
  reference for every kind) is a third. Stage 2 has to report C_e under each.
- **The null.** A straight step is a line in k-space through the origin along n̂, so most of
  its energy is in |k| ≤ k_c (1-D: 99.7 %, a 17–25 dB loss). ‖S‖² − ‖BᴴS‖² is then a
  cancellation and the matrix-free denominator of section 3 is not usable: extended kinds need
  exact norms for the re-scored peaks (direct projection of the template) and a ranking map
  from an FFT convolution of the point evidence with the template profile.
- **Quadrature.** 100 µm is twice the 1-D edge σ (the 1-D operator refuses spacing > σ: 1.4 %
  lattice ripple at 100 µm). A 50 µm grid is 1.6·10⁵ nodes, 330 MB per steering table; or the
  template is integrated on a local strip.
- **The test.** `C4-boundary-precision`: fit from within w of the truth for L = 2.5–20 mm and
  check the L^(−1/2) exponent to 0.05 before quoting any C_e.

## 9. Stage 3 — depth: what it needs

- Sources off the focal plane. Steering is already three-dimensional; the patch becomes a
  slab, N grows by the number of depth planes (the axial two-way width at NA 0.30 is several
  mm, so tens of planes for a 10 mm slab at 100–200 µm), the tables grow with it and detection
  runs plane by plane.
- A third position parameter: ∂K/∂z, a 3 × 3 Fisher matrix, an axial width for the separation
  rule, and an isolation rule in an ellipsoid.
- **Clutter in depth is the open modelling question.** The harness's clutter is a thin
  uniformly reflecting sheet at the focal depth. In a slab it is a volume field; its mode
  count is the lateral count times the number of resolvable depth slices, and whether it is
  band-limited at all in the raw matrix is the question the review put to the owner (in which
  data is the 8 nm clutter a smooth field). Stage 3 is blocked on that answer.
