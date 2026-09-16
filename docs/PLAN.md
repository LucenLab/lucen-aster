# asterism-sim — implementation plan and state of evidence

Living document. One checkbox per stub, grouped by the spec §8 build step; a box is
ticked when the stub ships **and** its strict-xfail marker is removed in the same
commit. The evidence section records what the harness has measured, whatever it says.

Companion documents: [`asterism_sim_spec.md`](asterism_sim_spec.md) (design),
[`ASTER_Appendix_C.pdf`](ASTER_Appendix_C.pdf) (claims under test).

## State of evidence (updated 2026-09-16)

### Measured by the harness

- **E1, two-way FWHM**: 1084 / 437 / 291 / 845 µm at the patch, helmet-2 MHz, helmet-3 MHz
  and helmet-1 MHz operating points — **1.66–1.94× the paraxial formula** (654 / 231 / 154 /
  436). Cross-check: the analytic line-aperture result 0.886·λz/D = 1083 µm at the patch
  point, so the measurement is right and the appendix's 0.51·λ/(2NA) is the thing that is
  off (0.51·λ/NA circular, 0.886·λ/2NA line). Consequence at γ = 0.5: patch floor ≈ 67 µm,
  not 41; margin to the 450 µm biological cap at the worst γ shrinks from ~35 dB to ~18 dB.
- **Off-axis PSF, patch point**: w = 1084 (0), 1477 (±20 mm), 2020 µm (±30 mm); sensitivity
  −2.9 / −6.3 dB. A 60 mm ROI holds 6 levels under the local-w separation rule.
- **Sidelobe floor −30.5 dB**: 128 elements over 25 mm is λ/4 pitch — dense, not sparse. The
  spec's −12 dB and its "sidelobes govern depth more than SNR" claim need a truly sparse
  layout to test (E5 axis `array.n_elements ∈ {32, 128}`).
- **Null loss through the 21 clutter modes** (1-D, 60 mm ROI): centroid −3.4 dB on-axis
  (the two-way transfer function is triangular; 54 % of point energy lies below k_c) /
  −0.1 dB at 20 mm; blob −5 dB; **edge −17 to −25 dB** (a step's energy is low-k). The DC
  term nulls to 3e-16 when profile and k = 0 mode share the quadrature grid. The 1-D mode
  count 2·k·L predicts 1.2 dB; D.1's 0.24 dB is the 2-D count.
- Detection and precision diverge for edges: ∂K/∂x0 is a σ = 50 µm Gaussian (point-like),
  so an edge that is *found* is located as precisely as a centroid — the appendix's
  "peeling depth limits discovery, not precision", seen directly.

### Derived, not yet measured

- **Octave rate**: 12.04 dB (appendix formula, with the ln 2 conditioning term) vs
  6.02 dB (the SRF-independent branch that C.3.2's own justification implies). Spec 4.3's
  "ideal of 10 at 72 dB" matches the latter. **E3 decides.**
- **γ**: assumed 0.5. Volume scaling of the source term (0.2–0.4 nm per neuron, ~3.5e4
  neurons/mm³) gives 0.125 (coherent) – 0.354 (incoherent) → 24.1–15.0 dB/octave. The
  spectrum-measured value is unfilled (`data/derived/gamma_estimate.json`); the ledger
  refuses scalar floors until it is.
- **Operator nuisance is not projectable**: for rank-1 K, dK/dx = diag(s)K + K·diag(t)
  lies entirely in the span of the M+Q per-element gain directions, so projecting them out
  annihilates the position information. It enters as an ε_cal-weighted Schur term (step 4)
  — which is what the appendix actually says.
- **Residue-orthogonality floor**: complex-amplitude ML zeroes only Re(conj(Â)⟨dK, r⟩); the
  full |⟨dK, r⟩| measure floors at 1/√(2(MQ−N_c)) ≈ 5.5e-3. The *score* reaches 1e-6.
- ARFI budget: rho_pilot = 20log10(d_ARFI / 8 nm) + 20log10(√(rate·T)) reproduces the C.2
  table within ~1 dB (78.6 vs 78.8; 92.7 vs 93.5) from the 8 nm floor alone — E2's check.

### Design conventions (harness decisions, kept visible in metrics)

- Amplitude: K = A·c_kind·S_kind(θ), with c_kind fixing ‖K(x=0, A=1)‖_F = ‖E(0)‖_F (equal
  *raw* energy at the on-axis reference). Null loss and off-axis roll-off are physics and
  are recorded per primitive (`null_loss_db`, `nulled_mf_snr_db`).
- Separation: gap(i, j) ≥ 6·max(w(x_i), w(x_j)), w interpolated from E1's off-axis profile.
- Steps 2–3 use one screen patch (`isoplanatic.lateral_patches: 1`); the spatially varying
  screen returns with the step-4 solver and must then vary smoothly, not jump.
- Steps 2–3 hold primitive width at the config value; the dK/dwidth nuisance column is the
  appendix's "project out width". Full width profiling belongs to the step-4 split guard.
- E3 primary cells are centroid-only; mixed kinds are a second axis (an edge's null loss
  would otherwise bend the octave fit).

## Checklist

### Step 1 remainder

- [ ] `geometry/isoplanatic.py` — `tile`, `patch_index`, `operator_support`
- [ ] `geometry/array.py::optimised_sparse` — best of `array.optimise_draws` random layouts
- [ ] `geometry/array.py::helmet_shell` — 1-D arc on a circle, inward normals
- [ ] `forward/skull.py::two_way_loss_db` = 24.0·(f/2)^1.1·(t/2.5) (D.3 within 0.1 dB)
- [ ] E1: `w_profile` at ±10/20/30 mm and `sensitivity_db`

### Step 2 — one correct peel

- [ ] `forward/operator.py::Operator` — `focal_depth`, `roi`, `spacing`, gains, cached grid /
      steering / prefix blocks, `response(field)`, `with_gains()`
- [ ] `Operator.K` / `dK_dx` — centroid, analytic (`∂a_m/∂x = a_m·(x−x_m)/d_m·(−ik − 2/d_m)`)
- [ ] `Operator.K` / `dK_dx` / `dK_dwidth` — blob (support ±5·width)
- [ ] `Operator.K` / `dK_dx0` — boundary on the **fixed ROI grid**, prefix-cache fast path
- [ ] `Operator.nuisance_basis` — amplitude (+ width); no DC, no gain columns
- [ ] `tests/test_operator.py` — analytic vs FD 1e-6; `Π⊥K(B=1, A=0) < 1e-12`; unit norms;
      parity on a `filled` symmetric aperture (< 1e-3 dB)
- [ ] `forward/clutter.py` — `sample_field` (DFT-exact modes on the operator grid, AR(1)
      blocks), `above_band_power_db`, `mode_count_1d`
- [ ] flip `test_inv7` (+ random-scatterer negative case)
- [ ] `estimator/whiten.py::clutter_basis`
- [ ] `forward/primitives.py::generate_scene` — local-w sequential sampler; ladder | physical;
      `allow_violation` fence; `assert_separation(w_profile=...)`
- [ ] flip `test_generated_scenes_never_violate` (+ `n_levels 0`; ROI-too-small raises)
- [ ] `estimator/detect.py` — rank-1 point evidence, Gram cache, `strongest_isolated` with
      `Candidate.isolated`, `residual_snr_db`
- [ ] `tests/test_detect.py` — noiseless single source → argmax within one grid cell, all kinds
- [ ] `estimator/fit.py::profile_likelihood` + `score_orthogonality`
- [ ] flip `test_inv4` (score at 1e-6; full measure ≤ 3× floor)
- [ ] flip `test_crb` attainment (on-axis centroid, 60 dB, 300 seeds, ratio ≤ 1.10)
- [ ] flip `test_single_source_peel_leaves_a_noise_limited_residual` (66 dB through a screen)
- [ ] `tests/test_peel.py` — one centroid @ 48 dB → ℓ = 1; three-level ladder @ 72 dB → ℓ = 3
- [ ] `forward/noise.py::sigma_from_physics`
- [ ] `forward/motion.py::drift`, `nonrigid` (block-averaged over `motion.n_samples`)
- [ ] `notebooks/02_one_peel_anatomy.ipynb`

### Step 3 — E3 / E4 and the sweep driver

- [ ] `experiments/forward_data.py::assemble(cfg, seed)` — fixed draw order (scene → screen →
      ε_cal → clutter → noise); σ from level-0 alone; invariant 6 asserted; PSF cached
- [ ] `experiments/sweep.py::run_sweep` — cells, resume, `ProcessPoolExecutor`, BLAS threads
      pinned, `metrics.json` last via `os.replace`
- [ ] `experiments/run.py` — keep staging under `--sweep`; `--workers`
- [ ] `experiments/library.py::e_ladder_sweep` → E3, E4 bodies; per-seed diagnostics incl.
      `clutter_leak_snr_db`, `ceiling_hit`, realised MF SNR per primitive
- [ ] `raw.npz` policy — small arrays + sha256 of Y and the final residual; `save_raw_matrices`
- [ ] `metrics/discovery.py::discovery_curve` — ρ₅₀ per level, bootstrap CI, dB/level primary
      (OLS of ρ₅₀ on ℓ) and secondary (unsaturated cells)
- [ ] `configs/experiments/E3_smoke.yaml`; E3/E4 `scene.kinds` axis
- [ ] `configs/experiments/E8_separation_violation.yaml` (fenced; no ledger row)
- [ ] `report/claims.py` — `refuted (<hash>)` state; metrics `claims{}` format
- [ ] flip `test_full_run_is_bitwise_identical`; add `test_discovery_curve_recovers_synthetic_slope`
      and an E3 one-cell smoke test

### Step 4 — calibration, refit, split guard (planned)

- [ ] `calibration/arfi.py::schedule`, `inject`
- [ ] `calibration/solve.py::solve_operator` (per-patch bilinear LS; drift per block)
- [ ] `calibration/residual.py::perturb_operator`, `per_patch_residue`; Schur nuisance term in fit
- [ ] `estimator/refit.py::joint_refit` (amplitudes via `decode.decode`)
- [ ] `estimator/split_guard.py::check`
- [ ] E2, E5 bodies (`variant`, `split_guard`, `n_elements ∈ {32, 128}` axes)

### Step 5 — validation, decode (planned)

- [ ] `validate/heldout.py`, `bootstrap.py`, `remount.py`, `falsealarm.py`
- [ ] `estimator/decode.py::basis_from_features`
- [ ] E6, E7 bodies

### Step 6 — reporting (planned)

- [ ] `report/tables.py` (4 tables), `report/figures.py` (5 figures), `metrics/precision.py::precision_table`

## Verification for the first pass (steps 2–3)

1. `pytest` — step-2 and step-3 xfails removed and green; new operator/detect/clutter/peel
   tests pass; **0 XPASS**.
2. `python experiments/run.py configs/experiments/E1_psf_metrology.yaml` — reports
   `w_profile` and `sensitivity_db`.
3. `python experiments/run.py configs/experiments/E3_smoke.yaml --sweep` — minutes;
   `results/<hash>/{metrics.json, cells/*/metrics.json, raw.npz}`; a second invocation exits
   3; the same config into a second `--root` gives identical `raw.npz` hashes.
4. `python -m asterism.report.claims` — `C3-octave-rate` and `C4-discovery-floor` resolve to
   the E3 hash as supported *or refuted*, γ caveat attached.
5. `jupyter nbconvert --execute notebooks/02_one_peel_anatomy.ipynb` runs top to bottom.
6. Full E3 (`--sweep`, ~80 core-minutes) in the background; the fitted dB/level with CI is
   recorded in the evidence section above, whatever it says.
