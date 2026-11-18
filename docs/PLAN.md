# asterism-sim — implementation plan and state of evidence

Living document. One checkbox per stub, grouped by the spec §8 build step; a box is
ticked when the stub ships **and** its strict-xfail marker is removed in the same
commit. The evidence section records what the harness has measured, whatever it says.

Companion documents: [`asterism_sim_spec.md`](asterism_sim_spec.md) (design),
[`ASTER_Appendix_C.pdf`](ASTER_Appendix_C.pdf) (claims under test).

## State of evidence (updated 2026-11-17, third session; E0–E26, E30–E35 run; estimator 0.5.1; the tissue reading in docs/ASSUMPTIONS.md)

### Corrections found by a design review (2026-11-17, third session)

- **The self-calibration recipe was never applied to a screen interpolated from several
  pilots.** `calibration.selfcal._scaled` rescaled the base gains of the estimator's
  `GainField`; a field built by `GainField.from_samples` is the splines through its samples and
  ignores them. In E10 `c83435116b61` the `selfcal` recipe therefore changed nothing in every
  five-pilot cell (`eps_cal_used` equals `eps_cal_pilot`: 0.0722 and 0.0227 on the flat screen,
  0.0807 and 0.0403 on the varying one). "No recipe recovers" was tested there for the pilot
  alone and for the leak projection, not for the self-calibration. What stands as measured: with
  ONE pilot on a screen that truly varies, the self-calibration did act (0.196 → 0.172) and one
  gain per element cannot hold a field. Fixed in 0.5.0 (the correction scales the samples;
  `tests/test_selfcal.py`); E10 is rerun and `c83435116b61` is listed in
  `results/SUPERSEDED.yaml`.
- **A gain field interpolated from pilots had a slope where it holds its value.** Beyond its
  outer samples `skull.GainField` holds the outer gains (`on_grid`, `at`) but `d_dx` returned the
  spline's slope at the outer sample, so the fit's dK/dx carried a gain slope that K did not
  have, for every source beyond the outer pilots (in E10's five-pilot cells, beyond ±24 mm).
  Found by the mismatch track as a strict xfail; fixed in 0.5.1; E10 is rerun.
- **`E4_gamma_sensitivity` has no run that matches its config.** Its only run (`62a902982caf`,
  asterism 0.0.3) was made with `estimator.split_guard: true`; the config has resolved to
  `false` since the default changed. Found by `tests/test_run.py`, which now holds every key of
  a run from 0.4.0 on fixed; E4 is rerun at 0.5.0.

### Corrections found on re-reading the results (2026-11-17, second session)

Statements further down that were wrong. The runs that replace them are under "Measured at
asterism 0.3.0" below; the replaced runs stay on disk and are listed in
`results/SUPERSEDED.yaml`, which the ledger and the tables honour.

- **The mixed-kind plateau (ℓ ≈ 2.2–2.5; E3 mixed axis, E5_mixed, E7) is a defect in the
  position fit, not a property of the null or of the kinds.** For an edge or a blob
  `fit._Model.at` projects ∂K/∂width out of the template; the bounded search then maximises
  |⟨t, r⟩|²/‖t‖² with t = K ⊥ ∂K/∂width, whose maximum sits 200–300 µm from the truth (lone
  blob +200, lone edge +300 µm at 72 dB), while the Newton score that follows belongs to a
  different objective (the energy in span{K, ∂K/∂width}) and rescues the fit only when its
  guards let it. In a ladder the fit often stays at the edge of its ±200 µm bracket: every
  false feature that passed validation in E7 is a blob or an edge 140–430 µm from a truth,
  none is a centroid, and the oracle shows the same offset at a CRB of 1.5 µm. The E5_mixed
  oracle goes through the same fit, so "the oracle does no better" was not evidence of a
  physical ceiling. Re-running the committed seeds in memory with the width held at its scene
  value (same data, same null, 24 seeds per cell): refit 4.83 / 5.67 / 5.92 of 6 at 48 / 60 /
  72 dB with 0.42 / 0.42 / 0.29 false features per seed (committed: 2.17 / 2.46 / 2.33 with
  4.6 / 6.3 / 6.5); oracle 4.67 / 5.83 / 6.00; E7 maps 4.96 true features per seed (2.75) and
  passes no false one through validation (0.54). Centroid-only runs are bitwise unaffected.
- **`C1-w-patch` and `D2-helmet-2mhz-w` were never judged.** `e1_psf_metrology` lists its
  config's `supports` whenever the measured widths are finite; run `48280b233328` measured
  1,084 and 437 µm against the quoted 654 and 231.
- **E0 had not been run**, and its body could not list a claim (now run: `2602cda7a077`).
- **Helmet width**: the "helmet arc … w = 360 µm" below was measured on an arc geometry that
  no config reaches (`build_aperture` refuses `helmet_shell`); the helmet configs run a planar
  129–330 mm line and E1 measures 437 µm on it.

### Measured by the harness

- **E1, two-way FWHM**: 1084 / 437 / 291 / 845 µm at the patch, helmet-2 MHz, helmet-3 MHz
  and helmet-1 MHz operating points — **1.66–1.94× the paraxial formula** (654 / 231 / 154 /
  436). Cross-check: the analytic line-aperture result 0.886·λz/D = 1083 µm at the patch
  point, so the measurement is right and the appendix's 0.51·λ/(2NA) is the thing that is
  off (0.51·λ/NA circular, 0.886·λ/2NA line). Consequence at γ = 0.5: patch floor ≈ 67 µm,
  not 41; margin to the 450 µm biological cap at the worst γ shrinks from ~35 dB to ~18 dB.
- **Off-axis PSF** (E1, run `48280b233328`). Patch point: w = 1084 (0), 1421/1477 (∓20 mm),
  1925/2020 µm (∓30 mm); sensitivity −3.5/−2.9 and −7.1/−6.3 dB (asymmetric: the random
  layout is). A 60 mm ROI holds 6 levels under the local-w separation rule. The helmet
  points are **flat across the ROI** (2 MHz: 435–454 µm, sensitivity within 1.3 dB; 1 MHz
  deep: 841–846 µm) because their apertures are 128–329 mm wide — a helmet ROI could hold
  ~20 levels under the same rule. Sidelobe floors: patch −30.5, helmet −39.6 / −39.5 / −35.7 dB.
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
- **One correct peel** (step 2, real): a lone centroid at 48.3 dB through a screen is found
  at evidence 260 (= ρ_agg, by the SNR definition), fitted 0.75 µm from truth against a
  0.94 µm CRB, |Â| = 12.02 nm, residual/noise = 0.9999, 7.8 dB left (gate 14). CRB
  attainment at 60 dB over 200 seeds: rms/CRB ≤ 1.10 with no bias (test).
- **Nulling makes the PSF a Mexican hat**: the evidence around a source has −3 dB shoulders
  about ±1 w out (the low-pass part subtracted from the sharp mainlobe). A detector that
  treats any comparable local maximum within 3 w as a rival rejects every real peak; rivals
  count only in the annulus 1.5–3 w.
- **The ladder bias (spec 4.3), measured**: a lone source at 72 dB sits at 0.13 µm (CRB
  0.05); in a 3-level ladder the level-0 fit is off by 5.6 µm (120 CRB) and level 1 by
  2.3 µm. Cause: each other source's k ≤ k_c energy is spread over the whole ROI by the
  global-mode null as a smooth *ghost* whose gradient across the mainlobe shifts the fit.
  ℓ_realised is unaffected (tolerance w/10) but the residues (26.6 dB left after three
  peels) end the recursion — the bias ceiling. The step-4 joint refit removes it.
- **Template norms need the nulled Gram**: an edge template is 99.7 % inside the clutter
  span, so ‖S‖² − ‖BᴴS‖² is a cancellation; a 1e-3 interpolation error produced 3e5 false
  evidence at the ROI edges. Exact quadratic forms in G⊥ = G − CCᴴ (0.2 s at N = 1200).
- Helmet arc (1-D, 256 elements, NA 0.85; a geometry no config reaches, see Corrections):
  w = 360 µm vs 231 paraxial (spec: "~380").
  `optimised_sparse` at 32 elements: −25.0 dB floor vs −17.2 dB for one draw — the sparse
  regime the spec assumed lives at ~32 elements, not 128.
- The physical amplitude model returns γ = 0.354 = 2^-1.5 exactly (incoherent √N).
- **E3 in miniature** (`E3_smoke`, run `b1f0029142a0`: ρ ∈ {20…52} dB, γ = 0.5, ε = 0,
  centroids, 4 seeds): the 50 % crossings of levels 2–6 sit at 24, 25, 32, 40, 44 dB, i.e.
  **5.5 dB per level (CI 4.8–6.1)**, secondary estimate 5.3 (5.3–5.9). That is the
  gate-limited, SRF-independent branch — each level costs exactly its contrast decay,
  6.02 dB at γ = 0.5 — and not the appendix's 12.04 dB. The ledger marks C3-octave-rate
  *refuted at the assumed γ* pending the full sweep (24 seeds, 11 ρ values, 3 γ, 3 ε).
- The 6-level ladder saturates above ~44 dB at γ = 0.5 (the ROI holds 6–7 levels under
  the local-w rule), and at high ρ every seed ends in the residue stop (the spec 4.3
  ceiling). The rho50-per-level estimator is immune to both; the mean-ℓ slope is not.
- **E3, full run (`d75fc1a3963c`: 198 cells, 24 seeds each, version 0.0.3).** Centroid-only,
  ε = 0: γ = 0.5 → **6.02 dB per level (CI 5.66–6.36)**, secondary 6.08; γ = 0.35 →
  **9.09 (8.51–11.97)**; γ = 0.7 → inconclusive by the ≥3-crossings rule (the 6-level ladder
  spans 15.5 dB and the sweep starts at 24 dB), bootstrap 2.34–4.06. Predicted with no
  conditioning term: 6.02, 9.12, 3.10. Appendix: 12.04, 15.14, 9.12 — each outside its CI.
  **The cost per level is exactly the contrast step, 20·log₁₀(1/γ); the (2p−1)·ln 2 term
  is absent.** The ledger marks C3-octave-rate *refuted at the assumed γ*.
- **ε_cal binds through the null, not the model** (E3): at ε_cal = 1.9e-3 — the appendix's
  C.3.3 requirement for 5 µm at p = 1 — the centroid-only depth plateaus at ℓ ≈ 1.5 / 1.9 /
  3.1 (γ = 0.35 / 0.5 / 0.7) at *every* ρ from 24 to 84 dB, against 5.2 / 6 / 6 at ε = 0;
  at 1e-2 it is ≈ 0.2. A 0.19 % gain error leaks the 2,400×-stronger clutter through the
  estimator's null at ~4× the level-0 source. The appendix derives ε_cal from the signal
  model alone; the null needs ~100× more. E2 (step 4) asks whether the ARFI loop can get it.
- **E4, γ sensitivity (`62a902982caf`: γ ∈ [0.10, 0.80] step 0.05, ρ ∈ {48.3, 62.8} dB,
  centroids, 24 seeds).** Mean depth at 48.3 dB: 2.0 (γ = 0.10), 3.0 (0.20), 4.0 (0.30),
  4.2 (0.35), 5.9 (0.50), then the 6-level ladder cap. Measured instrument floors
  (w = 1084 µm / 2^ℓ): **271 / 139 / 70 / 60 µm at γ = 0.10 / 0.20 / 0.30 / 0.35**, and
  *< 17 µm, unresolved by a 60 mm ROI* for γ ≥ 0.5 (at 62.8 dB the cap is reached from
  γ = 0.5). Across the volume-scaling range 0.125–0.354 the patch floor is ~240–60 µm —
  below the 450 µm biological cap in every case, with 15 dB of margin even at γ = 0.10 (by
  the appendix's own conservative rate; more by the measured one). The appendix's 41 µm
  is neither the floor at its assumed γ (deeper: the ladder saturates) nor at the
  physically derived γ (shallower: 60–240 µm). To measure floors below 17 µm the ladder
  must be deeper than 6 levels: a helmet ROI (flat w) holds ~20.
- *[Wrong reading, see Corrections: the plateau was the fit defect.]* **Mixed-kind ladders are
  inconclusive until the joint refit exists** (E3, mixed axis, run `d75fc1a3963c`):
  ℓ_realised plateaus at 2.2–2.5 at every ρ. At ρ ≥ 60 dB, 99 % of seeds end in the residue
  stop after 4–5 peels of which only ~2.3 are correct: blob and edge fits land more than
  w/10 from any truth. The first miss is a blob 48 % of the time (33 % expected), an edge
  27 %, a centroid 25 %. Same ghost bias as for centroids, but an edge keeps only 0.3–2 %
  of its energy after the null, so the ghost that shifts a centroid by 5 µm shifts an edge
  by hundreds. The step-4 refit models all sources jointly and is the direct fix.
- Two detector defects found by the full run, fixed in 0.0.3: an edge template near the
  ROI boundary is the k = 0 mode and keeps 1e-15 of its energy after the null (fitted with
  amplitude 1.6e12, it poisoned the nulled space) — such nodes are now masked; and a
  source's own cross-kind offset peaks counted as isolation rivals — rivals are now
  same-kind only, and an unresolved best peak stops the peel until the split guard exists.

### Measured on 2026-11-17 — steps 4–6 (asterism 0.1.1 and 0.2.0)

Run on a 32-core Linux machine, every run from a clean commit with BLAS pinned to one
thread (`env.txt`). Hashes in backticks are `results/<hash>/`.

- **Refit removes the residue ghosts; it adds no depth at 128 elements (E5_algorithm_variants,
  `12584a0bd895`: 48 cells, 24 seeds).** At 128 elements greedy, refit and the oracle all
  reach 6.00 of 6 levels from 60 dB up (5.92 at 48 dB): there is no greedy-to-oracle gap for
  the refit to close, so `S4-refit-gain` (7 → 9 at 72 dB) gets no measured value from this
  run — the 6-level ladder saturates. What the refit changes is the false features: with the
  guard on, greedy accepts 1.67 / 3.83 / 5.67 per seed at 60 / 72 / 84 dB (from 72 dB every
  seed re-detects its own residue) and the refit accepts none. The step-4 one-seed smoke is
  confirmed. At 32 elements greedy stalls at 5.3–5.7 levels and the refit closes 80–100 % of
  the gap (0.21–0.67 levels).
- *[Wrong reading, see Corrections: the oracle went through the same defective fit.]* **Mixed
  kinds: the ceiling is not algorithmic (E5_mixed, `0a9926c4b66b`: 9 cells, 24 seeds).** ℓ = 2.2–2.5 for greedy and refit and 1.8–2.5 for the oracle, which is given the
  true positions, at 48 / 60 / 72 dB: knowing where the primitives are does not lift the
  plateau. The body records `S4-refit-gain` as refuted here (share 0 of a 0.12-level gap at
  72 dB); that verdict rests on a gap inside the seed scatter (sd 1.6–2.0 levels) and reads
  better as "no gap to close", as on the patch.
- **Helmet, 12 levels (E5_helmet_deep, `cb0f68686fdd`: 15 cells, 24 seeds, 256 elements).**
  Greedy peaks at 10.6 levels at 84 dB and then falls (9.2 at 90 dB, 8.0 at 96 dB) with
  2.3–2.9 false features per seed; refit equals the oracle at every ρ: 8.0 / 10.1 / 12.0 /
  12.0 / 12.0 levels at 60 / 72 / 84 / 90 / 96 dB, no false features. Judges no claim.
- **The accepted-gain projection is not needed where the refit works and does not help where
  it is needed (E5_schur, `919acce1b938`: 12 cells, 8 seeds, 128 elements, 84 dB; supersedes
  `9fa299c355f1`, whose greedy cells ran the refit).** At ε = 1.9e-3 greedy accepts 5.25
  false features per seed; either the refit (0.33 µm mean error) or the projection (4.79 µm,
  null grown to 2,029 columns) removes them all. At ε = 1e-2 nothing does: 5.9 (greedy),
  6.0 (refit), 5.0 (either, with the projection, null 3,457 columns) per seed. The oracle
  never enters the peel, so the projection axis does not apply to it (`projection_applies`).
- **Leak projection removes the ε_cal plateau (E3_leak, `6d409f420a5f`: 33 cells, 24
  seeds).** With two iterations the ladder reaches 6.0 levels from 54 dB at ε = 1.9e-3 and
  at 1e-2 (without it: ℓ ≈ 1.5–3.1 and ≈ 0.2), at 5.73 dB/level (CI 5.14–6.13) against 5.97
  (5.30–6.50) at ε = 0, where it tops out at 5.88. The E3 body judges no ε claim;
  `C3-eps-cal-p1` is E2's.
- **Calibration (E2_calibration, `69fb89ab6b81`: 72 cells, 16 seeds; supersedes
  `6769e396713d`, which judged the schedule at its 3 s cell).** `C2-arfi-rho-pilot`
  supported: 78.66 dB against 78.8. `C3-eps-cal-p1` supported: at ε = 1.9e-3 with no pilot
  the clutter leak sits 13.3 dB below the level-0 source (CI −14.3 to −12.3).
  `C2-residue-removed` refuted as stated: the pilot alone leaves ε = 1.9e-2 at 600 s and a
  residue 43.8 dB above the noise-only map (leak 2.5 dB above the source). Pilot + leak
  projection restores √N: deviation 0.0 dB at 600 s (0.6 dB at 100 s), leak −56.6 dB; a
  drift of 1e-2 costs it 4 dB (−52.8 dB).
- **A commensurate harmonic defeats the pilot unless the jitter spans its cycle
  (E2_harmonic, `632276ffb484`: 12 cells, 16 seeds, 600 s).** At 0.72 Hz with jitter 0 / 0.1
  the solve fails (ε ≈ 2.1 / 2.6; leak +58 / +65 dB, still +45 / +54 dB with the leak
  projection). Jitter 0.5: ε = 0.062, leak −31.9 dB with the projection. At 1.0 Hz (not
  commensurate) jitter only hurts: −48.0 / −30.4 / −21.3 dB at jitter 0 / 0.1 / 0.5. The
  step-4 prediction holds.
- **Separation violation, fenced (E8, `97d3e0a73b50`: 16 cells, 24 seeds).** With refit and
  guard, ladders at 6 / 3 / 2 / 1 w separation reach 5.92–6.00 levels at 48.3 dB and 6.00 at
  62.8 dB, false-feature rate ≤ 0.01, bias under 4 µm. `stop` and `suppress` give identical
  rows: the guard never rejects.
- **False alarms (E6, `f074681c0d3e`, since replaced by `c2cbebd53dc6`: 7 gates, 200 empty
  scenes each).**
  `S5-false-feature-rate` supported: 0 features in 200 scenes at the 14 dB gate (95 % upper
  bound 0.018 per scene). 0.405 per scene at 8 dB, 0.010 at 10 dB, none from 12 dB; the
  noise-only map peaks at 7.4 dB on average and 11.0 dB at worst, 3 dB under the gate.
- **End to end (E7, `f960d844ead8`: 24 seeds, mixed kinds, 48.3 dB, deformation 0 / 0.7 /
  7 µm; run with the pre-0.3.0 fit, so every one of its false survivors is an edge or a blob
  that fit mislocated; the rerun belongs to the validation phase).** The map holds 3.83 features per seed, 2.75 of them true; 3.04 survive all three
  validations and 0.54 of those are false (further than w/10 from any truth). Pass rates:
  held-out 1.00, bootstrap 0.97, remount 0.80 — the held-out test rejects nothing. Decoder
  accuracy on held-out remounts at 6 dB per decision: 0.875 (CI 0.833–0.918); by level
  1.00 / 0.90 / 0.89 / 0.67 / 0.67 / 0.55. Within one acquisition the deformation adds
  0.08 µm of position error at 0.7 µm and 0.78 µm at 7 µm (CI 0–1.39): the p = 1 immunity
  holds to about a tenth. Between mounts it adds 0.57 µm (CI 0–1.87) and 8.31 µm (CI
  1.75–12.92): `E8-floor3-deformation` supported, on a 24 µm baseline scatter that makes
  the interval wide.
- **Tables (`python -m asterism.report.tables`).** C.4 at 48 dB, measured against the
  appendix: level-0 centroid 6.21 µm RMS (CRB 1.92; quoted 1.57 for an isolated source),
  edges 42.5 µm RMS (n = 11; quoted 0.32 for a 10 mm border), floor 18 µm at γ 0.5 (quoted
  41 at ℓ = 4). No helmet floor in D.2 is supported: there is no E3 run at a helmet
  operating point.
- **Ledger after these runs (as reported then; the two width rows were never judged, see
  Corrections, and the current ledger is in the 0.3.0 section):** supported — `C1-w-patch`, `D2-helmet-2mhz-w`,
  `C2-arfi-rho-pilot`, `C3-eps-cal-p1`, `E8-floor3-deformation`, `S5-false-feature-rate`;
  refuted — `C2-residue-removed`, `S4-refit-gain` (see the caveat above), and
  `C3-octave-rate` at the assumed γ; the rest unsupported (γ unmeasured, or no body judges
  them: `C3-parity-zero-cost`, `C4-*`, `D1-null-cost-patch`, `E7-*`).
- **Harness defects found by these runs and fixed (0.1.1 unless noted):** the sweep pool
  forked on Linux, so the one-thread BLAS pin never reached the workers (now spawned, one
  task per seed); `run.py` pinned BLAS after numpy had loaded; E5_schur's greedy cells
  inherited `refit: true`; `residue_redetection_rate` could not be non-zero under the
  suppress policy; E3 / E5 bodies judged claims their config did not list; a child config
  inherited its parent's sweep axes (E2_harmonic was 216 cells for 12); `env.txt` called
  every run dirty because of its own results directory; E2 judged the 600 s schedule figure
  at its 3 s cell (0.2.0).

### Measured at asterism 0.3.0 (2026-11-17, second session)

- **The position fit of an edge or a blob (0.3.0).** Before, the bounded search maximised an
  objective that peaks 200–300 µm from a lone blob or edge and the Newton polish belonged to a
  different objective. `tests/test_contracts.py` holds the contracts that would have caught it
  (the search objective peaks at the truth; a lone primitive is located within 4 CRB from five
  starts, on axis and 21 mm off; a noise-free scene is fitted exactly; the oracle start stays
  at the truth; CRB attainment for edges and blobs). On 0.2.0 the same scenes give lone-blob
  errors of 115–206 µm and lone-edge errors of 265–281 µm from some starts, and an oracle blob
  9.4 µm off at a CRB of 1.5. Centroid arithmetic is bitwise unchanged.
- **Scorecard (`S0_scorecard`: 15 fixed cases, 12 seeds each; `aa9635e8b79e` at 0.2.0 against
  `bf82f880ce22` at 0.3.0; `python experiments/compare.py results/<A> results/<B>`).** Every
  point-source, helmet, leak, empty-scene and separation case is unchanged. Mixed kinds, depth
  of 6 (false features per seed): greedy 48 dB 2.17 → 5.08 (4.50 → 0.75); refit 48 / 60 / 72 dB
  1.50 → 4.67 (5.58 → 0.58), 1.92 → 5.58 (6.25 → 0.67), 1.83 → 5.83 (7.33 → 0.58); oracle 72 dB
  2.00 → 6.00 (2.42 → 0.00). A mixed refit seed takes 4.5–6.3 s (112–163 s before: the old fit
  ran to `ell_max` on false features).
- **E5_mixed (`8b5fe9399ec3`: 9 cells, 24 seeds), depth of 6 at 48 / 60 / 72 dB (false features
  per seed).** Greedy 5.08 / 5.62 / 5.54 (1.9 / 3.7 / 5.1); refit 4.83 / 5.67 / 5.92 (0.42 /
  0.42 / 0.29); oracle 4.67 / 5.83 / 6.00 (0.12 / 0.04 / 0.00). At 48 dB the faint edge and
  blob levels are under the gate for every variant (the oracle stops at the gate in 14 of 24
  seeds). `S4-refit-gain` gets **no verdict**: the greedy-to-oracle gap at 72 dB is 0.46 ± 0.16
  levels, under the 0.5 levels the rule asks for; of that gap the refit closes 82 %.
- **E3, mixed cells (`8fa6cf38e73d`: 198 cells, 24 seeds; greedy, no refit).** At ε = 0 a mixed
  ladder now reaches 4.96 / 5.46 / 5.71 of 6 at 84 dB for γ = 0.35 / 0.5 / 0.7 (2.2 / 2.4 / 2.5
  before), at 8.2 (CI 5.5–16.4) / 8.0 (4.5–13.2) / 7.5 (4.3–9.8) dB per level: wide, because
  the levels of a mixed ladder differ in kind and an edge sits 17.6 dB lower after the null.
  The centroid-only cells are identical to `d75fc1a3963c` (6.02 dB per level, CI 5.66–6.36, at
  γ = 0.5). With ε = 1.9e-3 or 1e-2 and no leak projection the plateau is where it was.
  `C4-discovery-floor` is now judged: at 48 dB the centroid ladder reaches 5.92 of its 6
  levels, so the floor is **at most 18 µm (CI 16.6–19.4) at γ = 0.5** against the quoted 41 —
  it disagrees with the quoted figure in the favourable direction, for the same reason the
  octave rate does (6 dB per level, not 12), and it is a bound because the ladder is exhausted.
- **An edge that is found is located at its bound.** Table C.4: 50 µm edges in a mixed ladder
  at 48 dB, 30.2 µm RMS against a CRB of 29.6 (n = 28; 42.5 µm with n = 11 before).
- **Cost of a wrong width (72 dB, 64 elements).** Edge of true σ 75 / 100 / 150 µm fitted with
  a 50 µm template: 0.55 / 1.26 / 3.3 µm with `none`, 0.11 / 0.12 / 0.24 µm with `subspace`
  (CRB about 0.1). Blob of true width 150 / 450 / 600 µm fitted with 300: 9.3 / 17.3 / 40.7 µm
  with `none`, 2.1 / 4.0 / 17.9 µm with `subspace`. Freeing the width is not free: 21 mm off
  axis it raises a blob's CRB from 0.19 to 1.74 µm.
- **E6 (`c2cbebd53dc6`).** `S5-false-feature-rate` supported as before: 0 features in 200 empty
  scenes at the 14 dB gate; 0.44 per scene at 8 dB, 0.010 at 10 dB, none from 12 dB.
- **E1 (`cda352e0c61c`) now compares.** `C1-w-patch` and `D2-helmet-2mhz-w` are **refuted**:
  1,084 and 437 µm measured against 654 and 231 quoted (the paraxial formula, 1.66 and 1.89
  times narrower); the tolerance is 5 % and the measurement is deterministic.
- **E0 (`2602cda7a077`), first run.** 225 tests pass. `E7-rank1` supported: the largest s₂/s₁
  over 24 point sources across the ROI, each through a fresh screen with unit log-normal gain
  spread, is 2.1e-16 (the quoted 1e-16 is the round-off floor; the bar is 1e-15).
  `E7-phase-dilution` supported: 42.03 dB (CI 41.77–42.31) against 42.1 for an independent 2°
  phase error on every Tx–Rx pair; with this config's element gains the figure is 39.0 dB.
- **The redesign probe** ([`probes/redesign_probe.md`](probes/redesign_probe.md)): soft and
  ridge nulls fail; profiling the clutter jointly is the hard null (the two fits agree to
  6e-4 µm and 3e-13 in residual energy, and a test holds the identity); the probe's amplitude
  table at the true positions is not reproduced.
- **Ledger now** (`python -m asterism.report.claims`): supported — `C2-arfi-rho-pilot`,
  `E7-rank1`, `E7-phase-dilution`, `S5-false-feature-rate`, and `C3-eps-cal-p1` by a proxy
  only (E2 compares the leak with the source; it does not measure a 5 µm floor); refuted —
  `C1-w-patch`, `D2-helmet-2mhz-w`, `C2-residue-removed`, and at the assumed γ
  `C3-octave-rate` and `C4-discovery-floor`; no verdict — `S4-refit-gain`; input —
  `E8-floor3-deformation`; not yet judged by any body — `C3-parity-zero-cost`,
  `C4-centroid-precision`, `C4-boundary-precision`, `D1-null-cost-patch`, the three helmet
  floors.
- **Open at 0.3.0, closed at 0.4.0 (next section):** a mixed ladder with the refit still
  accepted 0.3–0.6 false features per seed (kind confusion), and E7 had not been rerun.

### Measured at asterism 0.4.0 (2026-11-17, second session, continued)

Estimator, validation and forward-model work after the fit fix. Runs are from clean commits on
the 32-core machine unless marked *development run* (a delegated track's run in a scratch
directory, to be repeated officially).

**Estimator**

- **A feature's kind is now a coordinate of the joint refit (0.4.0).** Every false feature the
  mixed refit cases still had at 60 and 72 dB came from one seed in which the peel took a blob
  for an edge. Off axis the nulled data are close to single-sideband (a source at −6 mm is seen
  at two-way spatial frequencies from −0.4 to +1.1 cycles/mm and the null removes |k| ≤ 0.18),
  so an edge template 40 µm away matches a 300 µm blob to 99.2 % of its energy, and an edge
  8 mm away that has not been peeled yet flips the largest-evidence choice. The wrong kind leaves
  a residue 21 dB under the blob, which is then fitted with features that are not there. With
  `estimator.kind_reselect` the refit fits each feature as every kind on the residual with the
  others subtracted and changes kind when another explains more energy by 6 (log-likelihood).
  Scorecard `98ff90dca805` against `bf82f880ce22`, 12 seeds: mixed refit at 48 / 60 / 72 dB
  4.67 → 5.00, 5.58 → 5.92, 5.83 → 6.00 of 6, false features per seed 0.58 → 0.08, 0.67 → 0.00,
  0.58 → 0.00; the other twelve cases unchanged. Also: the fit no longer leaves the ROI (the
  peel had accepted a blob at −30,047 µm).
- **E5_mixed (`d1c4c8a834b6`, 24 seeds).** Refit 5.00 / 5.88 / 6.00 at 48 / 60 / 72 dB with
  0.17 / 0.04 / 0.00 false features per seed; oracle 4.67 / 5.83 / 6.00; greedy 5.08 / 5.62 /
  5.54 with 2.2 / 3.6 / 5.1. Located features sit at their bound with the refit (RMS error over
  CRB 0.82–1.23 at every level) and 12–118 CRB off with the greedy peel at 72 dB: that is the
  ladder bias, now visible because the per-level summary counts only the peel that located a
  level. What is missed at 48 dB is under the noise (a level-2 blob at 15.9 dB has a CRB of
  132 µm against a tolerance of 108). `S4-refit-gain`: still no verdict (gap 0.46 ± 0.16).
- **Greedy ghosts.** Helmet ladders say the same at depth: greedy peaks at 10.6–11.0 of 12
  levels near 75–81 dB and falls back to 6.5–8.5 at 99 dB, because residues of the strongest
  sources are picked before the faintest true levels; the refit goes to 12.0. Greedy is a
  baseline, not a variant to run.
- **Where the time goes** (one seed, profiled): a mixed refit seed takes 4.3 s, 57 % of it in
  `Operator.response` (1,444 calls of 1.7 ms); a leak-projection seed 14 s, 69 % in the
  projection through a null of two to three thousand columns. Neither was optimised: the
  remedies (support-restricted responses; a half projection or a structured leak basis) change
  results at round-off, and the runs are minutes as they are.

**Validation and end to end (E7 `3abee1cd90ea`, 24 seeds, 48.3 dB, mixed kinds)**

- **The held-out test is now a test.** "Dropping the feature worsens the prediction" on a map
  made from every channel passed everything (1.00) because a noise-born feature was selected on
  the noise it was then tested on: in 400 empty scenes at an 8 dB gate its held-out z averages
  0.80 where an honest test gives 0 (0.06, sd 1.05, none of 82 above the 1 % threshold, once
  the map is made without those channels). The map is peeled on 90 % of the receive channels and
  each feature is scored on the rest with a z that is N(0, 1) for a feature that is not there.
- **Refit:** 5.17 features mapped per seed, 5.00 true; after the three tests 4.79 true and no
  false one. True features pass held-out 97.5 % (the test's own power is 98 %), bootstrap
  97.5 %, remount 98.3 %. **Greedy:** 6.67 mapped, 1.67 of them false; 4.75 true and 0.00–0.04
  false survive. Of greedy's false features 37.5 % pass the held-out test (they are residues of
  real sources, not noise), 15 % the bootstrap and 0–2.5 % the remount: the remount is what
  removes ghosts.
- **Remounts carry an unknown rigid offset** (±300 µm), registered from the two feature lists
  to 1.8 µm RMS (refit; 5.4 µm greedy) and, for the decoder, from the data and the map's
  templates to 2.1 µm.
- **Decoder** on mounts the map never saw, 6 dB per decision: 0.789 (CI 0.752–0.826); by level
  1.00 / 0.82 / 0.78 / 0.69 / 0.65 / 0.62; against decision SNR 0.72 (0 dB), 0.76, 0.79, 0.82,
  0.85, 0.92 (18 dB).
- **Deformation.** On features the map located to under 3 µm the between-mount scatter is
  1.79 µm and a 7 µm static deformation raises it to 5.44: a floor of 5.1 µm (CI 3.7–6.3; the
  rest goes into the registered offset), 0.35 µm (0–0.6) at 0.7 µm. Without the refit the
  baseline is 5.9 µm. Within one acquisition 7 µm of zero-mean motion adds 1.05 µm (0.64–1.37).
- **The cheap bootstrap agrees with the honest one** (`15591e6e74d3`: 8 seeds, 42 features,
  40 resamples): conditional re-detection against a full re-peel, mean difference in survival
  0.023, worst 0.25, the same verdict for all 42.

**One primitive alone (E9)**

- **`C4-centroid-precision` (`a1e737b52dcc`, 200 seeds per cell).** One centroid at 48.3 dB:
  0.88 µm RMS on axis (CI 0.80–0.96), at its bound; 2.01 µm at 10 mm, 1.84 µm at 20 mm. The
  quoted 1.57 µm is refuted as a number: better on axis, worse off it. An isolated edge or blob
  at its own 48.3 dB: 1.18 / 0.97 µm on axis, 2.1–2.9 µm off.
- **`C3-parity-zero-cost` (`6a6170ade804`): supported, with a condition the harness does not
  meet.** After the null, unknown REAL contrast and width cost the position of an edge at most
  0.012 dB anywhere in the ROI (a blob 0.2 dB at ±25 mm), on a sparse or a filled aperture,
  behind any screen. The harness fits a COMPLEX amplitude (the scene draws a random phase):
  that costs 0.2 dB on axis, 7–9 dB at 5–10 mm, 12 dB at 20 mm and 15 dB at 25 mm. An
  estimator that trusts the calibrated phase would be that much more precise off axis; a phase
  error of 1 mrad would then bias the position by about 0.14 µm at 20 mm.
- **`C3-eps-cal-p1` (`8845d613625f`, 84 dB): supported, by a factor of 70, if the leak is
  dealt with.** The source model alone leaves 0.026 / 0.042 / 0.073 / 0.18 / 0.36 µm at
  ε = 5e-4 / 1e-3 / 1.9e-3 / 5e-3 / 1e-2: 37 µm × ε, where the appendix's w z ε gives 2,600 µm
  × ε. With the 8 nm clutter and no leak projection the same ε leave 8.5 / 17 / 33 µm and then
  nothing located (42 % at 5e-3, 8 % at 1e-2); with the projection 0.070 µm at 1.9e-3.

**Depth at the helmet operating points (12-level ladders, refit; 24 seeds)**

| point | dB per level | depth at 62.8 dB | floor at γ 0.5 | appendix |
| --- | --- | --- | --- | --- |
| helmet 2 MHz (`aa098606b3db`) | 6.08 (5.93–6.24) | 8.54 of 12 | 1.17 µm (1.02–1.35) | 6.2 µm |
| helmet 3 MHz (`4aa5e8d7fe47`) | 6.12 (5.94–6.26) | 8.67 | 0.72 µm (0.63–0.82) | 4.1 µm |
| helmet 1 MHz deep (`8d08d95a56bd`) | 6.04 (5.91–6.18) | 8.62 | 2.14 µm (1.87–2.46) | 11.7 µm |

Every floor is five to six times finer than quoted at the assumed γ, for the reason the patch
floor is: a level costs 6 dB, not 12. These ladders are not exhausted, so the floors are
measurements, not bounds. The three claims read "refuted at the assumed γ" in the ledger.

**Conditions the harness idealised**

- **Drift of the sources during the acquisition (`b90065e27b73`).** Harmless up to 100 µm in
  all at 48.3 dB and 30 µm at 72 dB; beyond that the smear the estimator does not model is
  fitted as features: 1.8 false per seed at 300 µm (48.3 dB), 2.7 at 100 µm and 5.8 at 300 µm
  (72 dB), depth 2.67 and 0.42 at 600 µm. "Irrelevant for p = 1" holds for the mean position
  and below about a tenth of the width.
- **Clutter that changes between blocks (`de387b429b12`).** The harness holds the 8 nm field
  fixed for the whole 600 s; E.1 treats 8 nm as a per-block floor. With ε = 1.9e-3 and no leak
  projection at 48.3 dB the depth is 2.21 (leak 34.9 dB) for a fixed field, 3.21 / 4.42 / 5.83
  for coherence times of 60 / 6 / 0.6 s and 6.00 with no false feature (leak −6.6 dB) when the
  field is new in every 20 ms block. The leak falls 10 dB per decade of coherence time. Whether
  ε = 1.9e-3 is enough is therefore a statement about the clutter's coherence, by 40 dB.
- **A null with the wrong band limit (`25c6f7a1d978`).** One mode pair short (0.15 for 0.18
  cycles/mm): depth 0.75, leak 45.5 dB. 0.17 is the same null as 0.18. One to five pairs
  generous: no change in depth, 0.13 to 0.70 dB more loss on the level-0 source.
- **Clutter that is not periodic over the ROI (`297e95672e44`, 48.3 dB).** The harness draws the
  clutter from modes that are periodic over the ROI and builds the null from the same modes:
  exact by construction. The 21 mode responses span only about a dozen directions the array
  senses (low frequencies are seen under the aperture only; singular values fall to 2e-5 by the
  nineteenth), so clutter band-limited on a domain 1.37, 2 or 3.3 ROI lengths long leaks only
  5e-4 of its amplitude through that null, and that is still 54-56 dB: depth 0.25-0.38 with 5-7
  false features per seed. The leak projection does not help (it is built for gain errors:
  0.38-0.46). A null from the modes of a domain twice as long (30 columns for 21, 0.4 dB more
  loss on the level-0 source) restores 5.79-5.88 levels for all three, with the leak 68-86 dB
  under the noise; one of four times as long (31 columns) the same.
- **False alarms with everything switched on (`fc8e156f1f58`).** Refit, kind re-selection, guard
  and leak projection behind a screen off by 1.9e-3: no feature in 200 empty scenes at the
  14 dB gate (upper bound 0.018 per scene), 0.005 at 10 dB, 0.74 at 8 dB (0.44 for Algorithm 1
  as written).

**Calibration: what the pilot leaves, and what the clutter itself can fix**

- **The false features left at ε = 1e-2 are clutter leak, not template mismatch**: they sit
  3–8 mm from every source. Two leak-projection steps leave 12–20 dB of leak at 72 dB there
  and 31 dB at 3e-2.
- **Self-calibration on the clutter (`calibration/selfcal.py`, `estimator.clutter_selfcal`).**
  The leak is linear in the per-element gain errors, with regressors the data supply (rows
  and columns of the data's own clutter estimate), and the clutter is 2,500 times the level-0
  source: the errors can be solved instead of only nulled. A Gauss–Newton iteration with a
  shrunk (empirical-Bayes) solve converges in two steps from a 10 % error, infers the error
  scale itself (2.0e-3, 1.1e-2, 3.1e-2, 1.0e-1 for 1.9e-3, 1e-2, 3e-2, 1e-1), moves a perfect
  screen by 5e-6 (a plain least-squares step moved it by 3e-3), and improves the source model
  10–18 times. The sources bias it: an image of them 30–45 dB under the brightest is left,
  which one leak-projection step removes. Six seeds, depth of 6 / false features per seed /
  clutter leak:

  | ε_cal, SNR | two leak steps | self-calibration and one leak step |
  | --- | --- | --- |
  | 1e-2, 48.3 dB | 6.00 / 0.00 / −11 dB | 6.00 / 0.00 / −37 dB |
  | 3e-2, 48.3 dB | 6.00 / 0.17 / 7.5 dB | 6.00 / 0.00 / −34 dB |
  | 1e-2, 72 dB | 6.00 / 0.50 / 12 dB | 6.00 / 0.00 / −14 dB |
  | 3e-2, 72 dB | 5.83 / 6.17 / 31 dB | 6.00 / 0.00 / −11 dB |

  with half the null columns (275 against 530). It assumes one gain per element over the ROI
  and clutter that is band-limited the way the null says.
- **The chain on one acquisition (E10 `c83435116b61`, 16 seeds; 48.3 dB at 600 s).** Each
  seed solves its screen from its own pilot blocks and peels its own ladder. With one screen
  over the ROI and one on-axis pilot the pilot delivers ε = 2.0e-2 (6.1e-2 at 60 s). Pilot
  alone: 0.06 of 6 levels and 11 false features. Pilot and two leak steps: 5.81 at 600 s
  (0.12 false), 3.88 at 60 s (0.88 false). Pilot, self-calibration and one leak step: **5.75
  and 4.25, the depths the true screen gives on the same data** (0.19 and 0.06 false, as the
  oracle), with the screen error brought to 2.1e-3 and 5.3e-3.
- *[Half tested, see Corrections (third session): in the five-pilot cells the self-calibration
  recipe did nothing, so only the pilot alone and the leak projection were tested there.]*
  **It fails as soon as the screen error varies with position.** Five pilots across the ROI
  joined by interpolation, on the same flat screen: each patch's solve carries its own noise,
  the estimated screen varies by 2–3e-2 from patch to patch, and no recipe recovers (0.2–0.6
  levels, 11 false features). A screen that truly varies across the ROI (two modes, 10 %):
  one pilot is off by 0.19 away from itself, five by 4–6e-2, and nothing recovers either;
  the true screen gives 5.88. The leak projection and the self-calibration both describe ONE
  error per element. A per-patch (field) self-calibration is the missing piece; it is not
  built.
- **The harmonic remedy (E2_harmonic `5a3011a2256e`).** With an 8 nm clutter harmonic at 0.72
  or 1.44 Hz, commensurate with the pilot visits, the screen solved from the pilot pairs is
  useless (ε 2.1–6.4; leak +45 to +85 dB even with the leak projection) unless the jitter
  spans the cycle. Fitting the harmonic on the pilot-free blocks and subtracting what it
  leaves in the pair difference returns ε = 1.9e-2 in every cell (three frequencies, three
  jitters, with and without drift), the value with no harmonic at all, and −54 dB of leak
  with the projection. The frequency is taken as known.
- **E2_calibration, rerun (`541c3d382b8b`).** The numbers of `69fb89ab6b81`; it no longer
  lists `C3-eps-cal-p1`, which it had judged by a proxy (the leak against the source).

**A wave simulation through a skull (E13 `7e980b49c0fd`; 2-D, fluid, synthetic layered skull)**

`docs/fullwave_design.md`. A finite-difference Helmholtz solver (reciprocity 3e-15; phase
velocity within 9.5e-4; the free-space Green's function, a Born inclusion and, at 50 µm, slab
transmission within their bars; slab transmission at 100 µm misses its 1 % bar by 0.1–0.3 %)
gives every element's field through a three-layer skull, and a per-element complex gain is
fitted per patch of the ROI.

- **The screen error grows in proportion to the patch**: 0.070 / 0.082 / 0.119 per mm for a
  rough skull of 2.5 / 4 / 6.5 mm, 0.033–0.098 for a smooth one, 0.026–0.061 for a flat slab.
  It crosses the 2e-2 the pilot loop delivers at **0.31 / 0.26 / under 0.2 mm** (rough), 0.63 /
  0.39 / 0.21 mm (smooth) and 0.79 / 0.53 / 0.36 mm (slab), against a two-way width of 1.08 mm,
  and the 1.9e-3 of C.3.3 below the smallest patch measured (0.2 mm) in every cell.
- The flat slab's error is the plate's apparent depth and a position fit absorbs it (2e-2 at
  2.5–3.4 mm); a random skull's is not absorbed by a free amplitude or position.
- **Reverberation**: the second singular value of a point target's gated matrix is above 1.9e-3
  of the first for every gate shorter than about 13 µs (9.5e-3 to 2.3e-2 at 2 µs, 1.4e-3 at
  16 µs).
- One screen per isoplanatic patch therefore holds over less than a third of a resolution cell
  in this model. It is two-dimensional, has no shear waves, and its thickness variation and
  roughness are assumptions: roughness carries 18–54 % of the error.

**Size, volume scaling, clutter level, and the end-of-session check**

- **What can be said about size (E9_width `615aecd4d5b9`).** The bound on a blob's width, with
  position and complex amplitude unknown, at the blob's own 48.3 dB on axis: 11.7 µm for a
  50 µm blob (23 %), 5.9 µm for 100 µm, 2.4 µm for 300 µm, 9 µm for 2 mm. At 36 dB a 50 µm
  blob is not a size (96 %) and a 100 µm one barely (24 %). An edge's σ at 48.3 dB: 14.8 µm
  at 50 µm (30 %), 7.6 µm at 100 µm. The bound falls as 1/ρ. I had expected widths below the
  resolution to be unmeasurable; at these SNRs they are not.
- **Volume-scaled amplitudes (E3_physical `dcdf7e0552b2`).** Incoherent scaling (implied γ
  0.354): 4.21 / 5.92 / 6.00 levels at 48.3 / 62.8 / 72 dB; coherent (0.125): 2.12 / 3.00 /
  4.00. These are the two ends of the range the ledger attaches to every γ-dependent claim.
- **Clutter level (E3_clutter_level `6fd1a199693e`).** Without the leak projection the leak
  follows the clutter rms one for one: at ε = 1.9e-3 and 48.3 dB the depth is 5.12 / 3.46 /
  2.21 / 0.54 / 0.00 for 0.8 / 2.5 / 8 / 25 / 80 nm. With it the ladder is complete at every
  level for ε = 1.9e-3; at ε = 1e-2 it holds up to 8 nm at 48.3 dB (0.9 false features per
  seed at 80 nm) and at 72 dB already gives 1.4 false features per seed at 8 nm and 5.8 at
  25 nm.
- **End-of-session scorecard (`b6daabf621d4`)**: identical to `98ff90dca805` in all fifteen
  cases after every merge. E0 on the merged tree (`d4d54069b325`): 458 tests pass.

**The first independent data path: time-domain channel data (E11, E12)**

`docs/measurement_chain.md` derives how a displacement becomes a change in a received echo; a
time-domain full-matrix-capture synthesiser (`asterism.synth`, which imports nothing from
`asterism.forward`) and a front end (`asterism.acquisition`) produce the Tx–Rx matrix the
estimator then sees.

- **Plumbing passes (E11 `b82013dc3e46`).** A static scatterer through synthesiser and front end
  equals `Operator.K` to 1e-13 (tolerance 1e-9; 1e-6 through a range gate that holds the echo
  centre by six pulse widths); a 12 nm axial shift equals the displacement kernel to 9e-10 of
  the change; the two-way width through the channel path is 1083.8 µm (E1: 1083.8); a 6-level
  centroid ladder through it peels in the same order in 24 of 24 seeds, positions within 5e-7
  CRB of the direct path.
- **A displaced scatterer is not `A·E(x)` (E12 `bcb8581cb3a5`).** The echo change is a derivative
  kernel; the point template misses 1.06 / 2.78 / 4.63 % of it at 0 / 10 / 20 mm. At 48.3 dB
  the residue peaks at 1.2 / 4.0 / 7.7 σ against the 5 σ gate: over the gate at 20 mm in every
  seed, and from 60 / 50 / 44.5 dB upward at the three positions. With the displacement
  template the residue is 2e-4 σ. The fitted position moves by under 0.08 CRB. What is fitted
  is the displacement along the line of sight.
- **Clutter carried by speckle is not removed by the null.** An 8 nm band-limited clutter
  displacement of a uniform sheet is rejected by 41.8 dB (CI 41.1–42.6) by the existing null; of
  diffuse scatterers by **1.24 dB (0.97–1.50)**. The product of a random reflectivity and a
  smooth displacement is not band-limited in the matrix. For a fixed set of scatterers the
  clutter still fills only 21 dimensions, but a different 21 for every set. A null built from
  the measured rest-frame matrix as carrier removes 23.5 dB (22.1–24.9) by least squares and
  9.7 dB by delay-and-sum; with the scatterers known 90.9 dB; learned from 42 other clutter
  fields on the same scatterers 87.3 dB (86.4–88.2). Checked three ways: a second data path
  (agreement to 8e-9 dB), the closed form for a white reflectivity (1.000, CI 0.88–1.12), and
  counting (21 of 89 significant directions is 1.17 dB). Limits: scatterers on one line at the
  focal depth; a noise-free rest frame and exact gains for the carrier nulls.
- **A 12-bit converter** recovers a 12 nm shift undithered until the echo is under half a
  step (72 dB of backoff), but its error does not average; with half a step of dither the
  recovered gain is 1.000 / 1.000 / 0.999 / 0.987 at 0 / 24 / 48 / 72 dB of backoff.

**Two lateral dimensions, stage 1: centroids on a 20 × 20 mm patch (E14 `fccf003cc6cc`)**

- **`D1-null-cost-patch`: refuted at the tolerance fixed in advance.** The 2-D clutter null
  (37 modes) costs a point source 0.376 dB averaged over the patch (CI 0.373–0.379 over 24
  aperture draws; 0.88 dB on axis, 0.12–0.23 dB at the corners) against the quoted 0.238 ± 0.1.
  The mode count alone gives 0.216–0.238. The cost is 1.7–1.8 times the mode-count formula
  across k_c, falls with the patch size (0.57 / 0.48 / 0.38 / 0.33 / 0.32 dB at 10 / 15 / 20 /
  30 / 40 mm) and with the element count (0.69 / 0.43 / 0.38 / 0.36 at 32 / 64 / 128 / 256).
- **A level costs 6 dB in 2-D too**: a 5-level ladder reaches 1.50 / 2.38 / 3.50 / 4.25 levels
  at 20 / 26 / 32 / 38 dB (8 seeds): 6.4 dB per level (CI 5.8–8.0).
- A one-row grid behind a collinear aperture reproduces the 1-D harness bit for bit (K, the
  null, the evidence map, the peel). Edges of finite length and depth are not built: they need
  a definition of an edge in 2-D and of its SNR (`docs/two_d_design.md`).
- In 2-D the clutter is 140 dB above the level-0 source in the raw matrix (68 dB in 1-D): it
  is a density integrated over an area while a centroid is a strength. With an exact null that
  costs round-off; with any calibration error it decides everything.

**γ**

- "Lefebvre" and "Blodgett" in the appendix are one paper (Sci. Rep. 14, 24756 (2024)). Its
  deposit is the journal supplement: seven RMS-velocity maps of 91–95 pixels of 30 µm, every
  pixel an average over a 0.5 mm disc. They cannot give the contrast decay per level
  (`docs/gamma_data_search.md`); `metrics/gamma.py` (octave-band contrast, per-octave ratio,
  refusal off a power law; recovers 2^-H within 0.6 % on synthetic fields) refuses all seven.
  `measured_from_spectrum` stays null and every γ-dependent claim stays unresolved.
- The appendix's 12 nm median is not in that paper (6.7 nm in its text, 8.03 nm in its table).
- A spectrum gives an RMS ratio per octave. That is `scene.gamma` only for a space-filling
  texture: one compact feature per level reads γ/√2 in a profile, and edges read 0.707
  whatever their amplitudes. If the appendix's 0.5 is a local contrast ratio and a level halves
  in one lateral dimension, `scene.gamma` is 0.25 and the measured 6 dB-per-level law gives
  12.04 dB (an inference, not a measurement).

**Questions only the owner of the claims can answer**

1. In which data is the 8 nm clutter a smooth band-limited field: the raw echo-difference
   matrix (true for a uniform reflector only), the same with the rest-frame echo as carrier, or
   a displacement map formed after focusing? The null works only in the first; speckle makes it
   the second or third.
2. Is the clutter one field for the whole acquisition or new in every block? The ε_cal verdict
   moves by 40 dB between the two.
3. Is "12 nm at level ℓ" a strength, or a height over an extent that halves with the level?
   The clutter-to-signal ratio (2,500 in amplitude in 1-D, 1e7 in 2-D) follows from the answer.
4. Is the phase of a source's amplitude known? If it is, positions off axis are 7–15 dB more
   precise than the harness reports.
5. Is the displacement axial or a vector, and is the lock-in one-sided or symmetric?
6. Is the null a model or learned from the data (D.1 says "adaptive")? A learned null survives
   speckle (87 dB); the modelled one does not (1.2 dB).
7. What is γ measured on: a spectrum (RMS ratio) or feature amplitudes (`scene.gamma`)?
8. What is an edge in two dimensions, and what is its SNR?

**Ledger now** (`python -m asterism.report.claims`)

| claim | resolves to |
| --- | --- |
| `C1-w-patch`, `D2-helmet-2mhz-w` | refuted: 1,084 and 437 µm against 654 and 231 |
| `C2-arfi-rho-pilot` | supported: 78.66 dB against 78.8 |
| `C2-residue-removed` | refuted as stated; restored by pilot plus leak projection |
| `C3-parity-zero-cost` | supported for real contrast and width (0.012 dB); 7–15 dB off axis for an unknown phase |
| `C3-eps-cal-p1` | supported with the leak projection (0.07 µm); 33 µm without it |
| `C3-octave-rate` | refuted at the assumed γ: 6.02 dB per level at four operating points |
| `C4-centroid-precision` | refuted as a number: 0.88 µm on axis, 1.8–2.0 µm off |
| `C4-discovery-floor`, three helmet floors | refuted at the assumed γ, finer than quoted (18 µm or less; 1.2 / 0.7 / 2.1 µm) |
| `D1-null-cost-patch` | refuted: 0.376 dB against 0.238 ± 0.1 |
| `E7-rank1`, `E7-phase-dilution`, `S5-false-feature-rate` | supported |
| `S4-refit-gain` | no verdict: no depth gap to close |
| `C4-boundary-precision` | not judged: needs an edge of finite length in two dimensions |
| `E8-floor3-deformation` | an input, not a claim |

Every γ-dependent row stays "unsupported (γ unmeasured)" in the ledger itself, with the runs
that agree or disagree at the assumed γ named beside it.

**Not done**

- Edges of finite length and depth in two dimensions (`C4-boundary-precision`); a 2-D run with
  a calibration error; a ladder peeled on displaced scatterers or on speckle; a volume of
  scatterers; an estimator on full-wave data; self-calibration of a screen that varies across
  the ROI; a real-amplitude (known-phase) fit; a physical amplitude convention for edges.
- The two optimisations the profile points to, and the worker-scaling benchmark.

### Measured at asterism 0.5.0 and 0.5.1 (2026-11-17, third session): toward tissue

The second session ended with eight questions the appendix leaves open. This session adopts
working answers to them ([`ASSUMPTIONS.md`](ASSUMPTIONS.md), "the tissue reading") and builds
what they call for. Runs made under them carry `reading: tissue` and resolve in their own
column of the ledger; nothing below changes a verdict as written. The scorecard on 0.5.0
(`bd2ef847ce27`) equals `b6daabf621d4` in all fifteen cases, and `tests/test_run.py` now holds
every key that a run from 0.4.0 on was made from.

**Inputs (as written)**

- **The displacement the ladder starts from.** The appendix's 48.3 dB is 12 nm against an 8 nm
  per-block floor over 30,000 blocks. The paper it cites gives 8.03 nm (its table) and 6.7 nm
  (its text): 44.8 and 43.2 dB at the patch, 59.3 and 57.7 dB at the helmets
  (`data/derived/displacement_inputs.json`). The existing ladders there:

  | point | depth at the appendix's SNR | at 8.03 nm | at 6.7 nm |
  | --- | --- | --- | --- |
  | patch, centroids (`24c83808b268`) | 5.92 of 6 | 5.54 | 5.21 |
  | patch, mixed kinds | 5.12 of 6 | 4.71 | 4.46 |
  | helmet 2 MHz (`e48763f5181a`) | 8.54 of 12 | 8.00 | 7.83 |
  | helmet 3 MHz (`37d53501442f`) | 8.67 of 12 | 8.00 | 8.00 |
  | helmet 1 MHz deep (`689edae98740`) | 8.62 of 12 | 8.04 | 7.92 |

  The loss is what 6 dB per level predicts (0.58 and 0.84 of a level; measured 0.54-0.67 and
  0.67-0.71).
- **A paper noise budget ([`noise_budget.md`](noise_budget.md); nothing measured, several
  inputs unsourced).** Every run takes its SNR as an input. From published skull loss,
  attenuation, amplifier noise and the exposure limits, the electronic noise of a 128-element
  array at 2 MHz, NA 0.30 and 40 mm comes out ABOVE the 8 nm per block the appendix assumes:
  at the central estimate through 2.5 mm of skull, 62 nm per block with transmit coding at the
  I_SPTA.3 limit (range 12-330 nm) and 1.05 um firing one element at a time at the MI limit
  (0.19-5.8 um); 313 nm and 4.6 um with coding at 4 and 6.5 mm. 8 nm needs 83.7 dB of focused
  echo SNR per frame and cell against an estimated 65.9 dB (coded) or 41.3 dB. For 12 nm over
  30,000 blocks that is 30.5 dB of aggregate SNR at 2.5 mm (16-45) where the appendix has 48.3.
  The skull's insertion loss dominates the range, then the receive efficiency (unsourced), then
  brain backscatter. A bench measurement of the noise per block replaces all of it
  ([`protocols/`](protocols/README.md)).

**Calibration, corrected**

- **E10 rerun (`cc707c1a5d7d`).** With the self-calibration now acting on a screen interpolated
  from pilots, the five-pilot cells are the only ones that move, and not for the better: the
  calibration error goes from 0.034 to 0.038 at 600 s (0.111 to 0.123 at 60 s), the depth stays
  0.62 of 6 and 0.00, with 11 false features per seed. "Nothing recovers when the screen error
  varies with position" now stands for all three recipes: one correction per element cannot
  repair an error that differs from pilot to pilot.
- **E4 rerun (`3acbc7b85b4d`).** The numbers of `62a902982caf` under the config as it resolves
  today.

**The feature in tissue (E17 `eb705fcc4f5d`, 48 seeds; reading: tissue)**

A feature is now a patch of a speckle medium, `extent` across, displaced by a height
(`asterism.tissue`). One patch, behind the clutter null built from the known scatterers, at a
stated realised SNR, fitted with every template a receiver could form.

- **Gate G2 failed, both classes.** The resting echo's reflectivity as carrier, with a real
  amplitude, locates patches of half a cell and more in at least 92 % of seeds at 48.3 dB but
  leaves a residue above the gate in every seed: it holds 0.87-0.92 of a patch one or two cells
  across (0.82-0.85 at half a cell, 0.60-0.71 at four cells). The displaced point with a free
  amplitude locates patches of a quarter cell and less at 20 dB in 71-100 % of seeds where the
  gate asked for 80 %.
- **Below a cell the displacement's sign is not recoverable.** The carrier's fitted height has
  the right sign in 100 % of seeds for patches of a cell and more, 94-96 % at half a cell, 85 %
  at a quarter, and 62-73 % below: chance. Assumption 4 (a known phase) holds for the coarsest
  level only.
- **A patch is not one point.** Its energy among the local modes at its centre (the point term
  and the first three lateral derivatives of the kernel): 0.54-0.61 / 0.27-0.29 / 0.09-0.12 /
  0.03-0.04 at one cell, 0.77-0.85 / 0.13-0.19 at half a cell, 0.91-0.95 / 0.05-0.09 at a
  quarter, 0.99 at a sixteenth. With those modes fitted the residue is under the gate at
  48.3 dB in at least 94 % of seeds for a quarter cell and less, 69-81 % at half a cell, 2-6 %
  at one cell.
- **What the null costs a patch**: 25.7 dB at four cells, 9.2 dB at two, 3.9-4.4 dB at one,
  2.3 dB at a half, 1.8-1.9 dB below.
- By the rule fixed beforehand the ladder therefore runs on the fallback: every feature is
  peeled as displaced points with free complex amplitudes, and a cluster of them is one
  feature (`metrics/tissue_depth.py`).

**A clutter null learned from the recording (E16 `c0b78fa63e22`, 24 seeds; reading: tissue)**

The tissue ladder (patches of speckle, the peel on the displacement kernel, a cluster of peels
counted as one feature) behind four nulls, with an 8 nm clutter that is new every block or held
for 30 blocks (0.6 s), and a share of it (0 or 10 %) locked to the stimulus.

- **Gate G1 failed on one of its four conditions.** For clutter new every block the null learned
  from 15,000 stimulus-off blocks leaves the clutter at least 6 dB under the noise in 24 of 24
  seeds (worst -17 dB), costs a patch nothing more than the known-scatterer null (-0.02 dB), and
  gives the same depth (3.17 of 6 levels, summed located fraction) with fewer false features
  (1.08 against 1.29 per seed). For clutter held 30 blocks it leaves the clutter 6 dB under the
  noise in only 11 of 24 seeds (worst -2.9 dB; 500 independent draws to learn 21 directions from)
  while depth (3.25) and false features (1.21) still match the known null. By the rule fixed
  beforehand the named fallback was run (below).
- **The harness's modelled null fails on speckle**, as E12 predicted: 14-19 false features per
  seed and 2.4-2.7 levels where the clutter is held or locked at 48.3 dB, 13.7-19.3 false features
  at 62.8 dB. The resting echo as carrier is between the two: as good as the known null for
  clutter new every block at 48.3 dB, 5.5-11.6 false features per seed at 62.8 dB.
- **Clutter locked to the stimulus at 10 %** comes through the learned null at the level of the
  noise (-0.1 to -3.2 dB), under the 14 dB gate: depth and false features do not move.
- **The false features left are the template's, not the null's.** Behind the known-scatterer
  null the ladder still gives 1.29 false features per seed at 48.3 dB and 4.46 at 62.8 dB: peels
  more than 1.5 widths from any patch, around the coarse patches that a set of displaced points
  explains only in part (E17).
- **Depth on tissue.** Located in at least half the seeds: levels 0-2 at 48.3 dB (fractions
  0.88 / 0.96 / 0.88 / 0.42 / 0.04 / 0) and all six at 62.8 dB (0.88 / 0.96 / 0.92 / 0.79 / 0.67 /
  0.46). Level 0, a patch one width across, is missed in 12 % of seeds at every SNR: its cluster's
  nearest peel lies more than half its extent from its centre.

**The ladder on tissue (E18 `10aa589f2aac`, 24 seeds; reading: tissue)**

Six patches of a speckle medium (and of the harness's uniform sheet, for contrast), level l
w / 2^l across and displaced by 12 nm x 0.5^l, behind the known-scatterer and the learned null.

- **Both costs of a level predicted beforehand hold.** On speckle the rms amplitude of a patch
  falls 8.62 dB per level before the null (95 % interval 8.18-9.15; predicted 9.03 +- 0.75: a
  halving of the height and the square root of a halving of the extent); on the sheet 11.68 dB
  from the third level down (11.16-12.23; predicted 12.04 +- 0.75: the height and the whole
  extent, once a patch is well under a cell). After the null, on speckle: 8.32 dB.
- **Depth on speckle**, levels located in at least half the seeds: 3 of 6 at 43.2, 44.8 and
  48.3 dB (summed located fraction 2.75 / 2.92 / 3.17), 5 at 62.8 dB (4.67), all 6 at 72 dB
  (4.92). The learned null gives the same depth within 0.05 level in every cell.
- **False features grow with the SNR**: 0.67 / 0.92 / 1.29 / 4.46 / 7.62 per seed from 43.2 to
  72 dB, the residues of the coarse patches that displaced points explain only in part (E17).
- **Judged under the tissue reading, both refuted at the assumed γ**: `C3-octave-rate` (8.32 dB
  per level, interval 7.80-8.88, against 12.04) and `C4-discovery-floor` (1,084 um over 2^3.17
  located levels at 48.3 dB: 121 um, interval 101-144, against 41). The appendix's 12.04 dB is
  what a sheet gives; speckle gives 8.3-8.6, and the strength reading 6.02. The floor is coarser
  than quoted because fewer levels clear the gate, not finer as under the strength reading.

**What was built (0.5.0, 0.5.1)**

- `report/claims.py`: a run whose metrics carry `reading: tissue` resolves in a second column
  of the ledger; runs without it are `as_written` and their verdicts cannot move
  (`tests/test_judges.py`). `experiments/run.py` copies a config's `reading` into its metrics.
- `asterism.tissue`: a medium of scatterers with its steering cached (`scene.Tissue`), patches
  displaced by a height over an extent (`scene.Patch`), the quadratic term of a displacement
  (`Tissue.curvature`), frames over blocks as an exact interpolant in the bulk motion plus small
  fields to first order (`frames`), the displacement kernel as the peel's template with the
  point operator for detection (`operator.TissueOperator`), and the speckle nulls of E12 moved
  out of experiment code (`nulls`, `medium`, `fields`).
- `estimator/learn.py`: the range every template lives in (a randomised range finder, fixed
  seed, never formed) and a clutter null learned from blocks inside it, its rank set by the
  Marchenko-Pastur edge of the noise.
- `acquisition/schedule.py` and `lockin.py`: jittered stimulus epochs with a first-order
  response, rhythms whose rate wanders, the lock-in as a regression with nuisance courses and
  the noise of its coefficient in closed form.
- `metrics/tissue_depth.py`: a cluster of peels within 1.5 widths of a patch is one feature; a
  patch is located when one of its peels is within max(w / 10, extent / 2) of its centre; depth
  is the number of levels located in at least half the seeds. Fixed before any tissue ladder ran.
- From the tracks: `forward/transfer.py` (the true hardware as a tabulated transfer over the
  nominal steering) and `experiments/mismatch_data.py`; `fullwave/tabulate.py` (a skull as a
  transfer table) and `calibration/fieldfit.py` (a gain field fitted to pilots, shrunk, not
  interpolated); `forward/border2d.py`, `metrics/crb_real.py`, `estimator/fit_border.py` (one
  side of a known region in two dimensions); `forward/operator_xz.py` (depth as the second axis
  of the patch operator); `asterism.io` (raw channel recordings and the one matrix format the
  analysis reads); `metrics/budget.py` (a link budget, each factor a tested function).
- `calibration/selfcal.py` corrects a field interpolated from pilots through its samples
  (0.5.0); `skull.GainField.d_dx` is zero where the field holds its value (0.5.1).
- Experiments are registered from `experiments/bodies_<track>.py`; `library.py` no longer
  changes for a new one. `tests/test_run.py` holds every key a 0.4.0+ run was made from.

**Gate G1's fallback (E16_fallback `b38680d92ed4`, E16_fallback_empty `91ce88a45275`)**

- The null learned from the stimulus-off blocks extended with the one built from the resting echo
  (42 directions) meets all five conditions of G1: clutter left 6 dB under the noise in 24 of 24
  seeds when it is new every block (worst -21.3 dB) and in 23 of 24 when it is held 30 blocks
  (worst -5.5 dB; 23 needed); 0.6 dB more cost on a patch than the known-scatterer null; the same
  depth and no more false features at 48.3 dB; no false feature in 48 empty scenes. Not gated: at
  62.8 dB it reaches 0.4 level less than the known null (4.29 against 4.67). The tissue track
  stands on it.

**Plumbing of the tissue model (E15 `176733ce46ed`)**: the reduced frames against frames built from
the scatterers (1.3e-13 with up to 25 um of bulk motion; 2.5e-8 with the nanometre fields, tolerance
5e-8), through the time-domain synthesiser and gated front end (1e-13), and the lock-in on courses
against an explicit regression (1.4e-12; the coefficient's noise within 0.4 % of its closed form).
A level-0 patch is 2.81e-5 of the resting matrix (the design pass said 3.07e-5): 48.3 dB of aggregate
SNR needs 58.4 dB of echo SNR per matrix entry and block.

**Time: heartbeat and breathing (E19 `072107eabc9d`, 24 seeds; motion sizes assumed: 5 um rms
cardiac at 1.1 Hz and 10 um rms respiratory at 0.25 Hz, rates wandering 5 %)**

| case | levels located (summed) | false features per seed |
| --- | --- | --- |
| no motion (reference) | 3.00 | 1.12 |
| regression lock-in, null learned from stimulus-off blocks (baseline) | 3.00 | 1.12 |
| plain on/off difference, learned null | 2.96 | 1.00 |
| regression lock-in, null of the medium at rest | 2.79 | 3.42 |
| plain on/off difference, null of the medium at rest | 2.29 | 14.96 |
| 3 times the motion (33 um rms) | 2.96 | 1.58 |
| 1 % of the heartbeat locked to the stimulus; a pulsing vessel; periodic stimulus | 2.92-3.00 | 1.00-1.29 |

- It is the null learned from the stimulus-off blocks that removes the motion: it learns the
  motion's own directions. The regression on the frames' bulk course adds little on top of it.
- The height of the level-0 patch is read 0.5-0.8 nm off its 12 nm (its noise: 0.13 nm), with or
  without motion: a bias of about 5 %, from the template, not the motion.

**A border in two dimensions (E26 `626afbd1cf5e`): `C4-boundary-precision` refuted.** One side of a
known rectangular region, phase unknown, through the 2-D modelled null, at 48.3 dB per resolution
cell (w = 1,323 um): 1.03 um at L = 10 mm (95 % interval 0.98-1.09) against the quoted 0.32 um, and
an exponent in L of -0.389 (-0.424 to -0.356; the bound's -0.388) against -0.5 +- 0.05. The design
pass had predicted about -0.37: a uniformly displaced border is a coherent line, each element pair
sees it near the pair's midpoint, and the midpoints thin out toward the aperture's edge. The fits
attain the bound in all 168 cells (0.97-1.02).

**Depth (E25 `5b9e84762b3a`; marked as not passed)**

- A source off the focal plane, peeled by the focal-plane estimator: its residue crosses the 14 dB
  gate 0.24 mm off the plane on axis at 48.3 dB (the design pass's 0.22), 0.62 mm at 10 mm off axis,
  0.04 and 0.12 mm at 62.8 dB. At 10 mm off axis every millimetre off the plane moves the reported
  lateral position by 251 um (3.8 um per mm on axis).
- A fit with depth as a coordinate attains its bound (rms / CRB <= 1.10) in 44 of 48 ratios; the four
  that do not are the two cells of a 10 mm source behind the focal-sheet null, where the 2-D fit's
  bracket leaves the truth outside and the fit ends unconverged (a defect recorded as a strict
  xfail, `tests/test_depth_experiment.py`). Over converged fits all 48 are within 1.09. The
  axial width is 11.5 lateral widths. The time-domain path matches the x-z operator to 1e-13.

**The skull, wave-simulated (E20 `1ce79de810a0`, E22 `48e98b9df8b8`, E23 `3e8dfbdc960a`)**

- How many unknowns a calibration model needs (oracle fits, two-way error after registration
  under 3.8e-2 / under 2.5e-3): a rough skull, a cubic spline in x per element with knots every
  1 mm (3,968 unknowns) / 0.5 mm (7,552); a smooth one, 2 mm (2,176) / 1 mm; the flat slab, one thin
  screen on the nominal plate (104) for both. One screen per element never holds a random skull,
  nor do one to three thin screens.
- The estimator on data generated through the skull, given those models, behind a data-given null:
  on the rough 4 mm skull the 1 mm and 0.5 mm splines give the whole 4-level ladder with no false
  feature from 48 to 72 dB, the 2 mm spline at 48.3 dB only (1.4 and 4.0 false features per seed at
  60 and 72 dB), every coarser or thin-screen model 0.25-3.9 levels with 4-6.6 false features per
  seed: E20's bars hold. Behind the modelled null 104 of the 117 cells below the true table fail;
  the 13 that hold are the flat slab's. The fixed mark on a lone source with the true table missed:
  rms error over CRB 1.15 (288 draws; worst cell 1.23) against 1.10, every source located, no false
  feature.
- A field fitted to five pilots (E23; pass mark missed): on E10's flat screen behind a data-given
  null every route reaches the true field's depth (5.75 of 6, 0.19 false per seed); behind the
  modelled null the five-pilot fits fail as in E10 (0.6-2.4 levels, 9-11 false). On the rough 4 mm
  skull no route from five pilots reaches the true field's 4.0 levels and 0 false features: one
  thin screen on the plate 3.06 / 4.3, a spline per element 1.56 / 5.3, interpolation 2.19 / 5.4, one
  pilot 0.06 / 7.6. Five pilots are three orders of magnitude short of the unknowns E20 asks for.
  The named fallback (a field from the resting echo) is not built.

**Public recordings (E31-E35; development runs, `docs/public_recordings.md`)** Stanford phantoms and
rat liver (Figshare+, Apache 2.0) and the ESPCI pork and head-phantom set (Zenodo, CC BY 4.0), read
through `asterism.io`. A point target's matrix is rank one on all three probes; the real two-way
width is 10-42 % wider than the model of the same array; frame-to-frame noise is white and Gaussian
and gives no feature in 200 matrices at the gate; real speckle fills fewer directions than a volume
of point scatterers but 4-6 times more than the harness's line; a null learned from repeated
frames of a breathing rat removes nothing (0.17 dB), because its frames are nearly uncorrelated.
None of these recordings holds a displacement, bone at 2 MHz, or the instrument's geometry.

**Operator errors and hardware tolerances (E21 `5355e708e501`, E24 `4435919126f0`, 16 seeds; `docs/tolerances.md`)**

- E21's first prediction fails in all 18 rows: under a data-given null false features start where
  the nulled template residue times the amplitude SNR is 27-85, not 5-12.5, so the null tolerates two to
  seven times the operator error the first-order argument allowed. The second holds in 13 of 18 rows:
  at 0.008 nm of clutter the two nulls fail at nearly the same error; at 8 nm the data-given null
  tolerates about 860 times the modelled one's error, not 3,600-5,300. The third holds: the level-0
  bias is the noise-free shift of the fit in 96 % of the 432 cells, under every null.
- E24, one property wrong at a time at 48.3 dB under a data-given null, the value that costs one
  ladder level: sound speed dc/c 2.7e-3; element position 95 um rms laterally (54 um after one
  screen fitted on axis) and 13 um axially (451 um after one screen: a pilot's screen absorbs an
  axial position error, not a lateral one). The level-0 position moves by one CRB at under 5e-4 in
  sound speed and at 11 um of lateral position error. The 0.1-false-feature thresholds fall below
  the smallest values run for most properties. Timing jitter and drift between blocks are listed as
  pending.
- E10 rerun at 0.5.1 (`4c631052a0a5`): every depth as in `cc707c1a5d7d`; six five-pilot cells change
  their false features slightly. Calibration with several pilots still fails.

**The blind rehearsal (P08)**

- The generator (`asterism.rehearsal`) was written from a physics brief by an author who did not
  see the estimator; the analysis (`experiments/recording_analysis.py`) by another who did not see
  the generator. Both kept their rule.
- The open set (E30 `274c3e81863e`, six scenarios, public seed): mark 1 fails (18 false validated
  features, 2 of them in empty or artefact scenarios), mark 4 fails (the noise read 27.7 times the
  truth in one scenario), mark 3 holds (1 miss in 8), mark 2's reference share is 4 of 7. The
  failing scenarios carry the largest element-position errors the brief allows (96 um rms
  axially), which the analysis does not solve; it was frozen unchanged (`docs/protocols/P08_seal.md`,
  commit `0618921`). The sealed set's hashes are committed (`dacae12`), its answers (E36
  `8bfaf5be81a3`, commit `8da7bf8`) before the reveal (`a23a2da`); the truth's and the nonce's hashes
  match, and the truth's seed is SHA-256(nonce || the freeze commit).
- **The sealed set (twelve scenarios: eight with patches, three empty, one artefact)**: mark 1 fails
  (28 false validated features: none in the three empty scenarios, three in the artefact one, the
  rest around true patches in every scenario that has them, including two with only 10-14 um of
  element jitter: the shoulders of bright patches that the analysis's author named in advance);
  mark 2 holds (8 of the 16 patches with at least 26 dB found, 5 needed from the open set's 4 of 7);
  mark 3 holds (2 of 19 stated 95 % intervals miss, 3 allowed); mark 4 fails (the noise estimate is off
  by more than 10 % in 6 of 12 scenarios: 20 times in an empty one, 31 times in the artefact one, 1.1-3
  times in four others; cause not established). On data it did not write, the pipeline finds half the
  patches with honest uncertainties and puts no feature in an empty scene, but it also maps false
  features next to real ones and does not know its own noise. The open set's diagnosis (element
  position errors) explains the noise failures in part and the false features hardly at all.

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
- Width: `estimator.width_nuisance: none` (default) holds a primitive's width at the scene
  value and projects nothing; `subspace` frees it, with search, amplitude, subtraction, score
  and CRB all taken in span{K, ∂K/∂width}. The pre-0.3.0 treatment (width projected out of the
  template but not out of the search objective) is gone. The measured cost of each under a
  wrong width is in the 0.3.0 section.
- E3 primary cells are centroid-only; mixed kinds are a second axis (an edge's null loss
  would otherwise bend the octave fit).

## Checklist

### Step 1 remainder

- [x] `geometry/isoplanatic.py` — `tile`, `patch_index`, `operator_support`
- [x] `geometry/array.py::optimised_sparse` — best of `array.optimise_draws` random layouts
- [x] `geometry/array.py::helmet_shell` — 1-D arc on a circle, inward normals
- [x] `forward/skull.py::two_way_loss_db` = 24.0·(f/2)^1.1·(t/2.5) (D.3 within 0.1 dB)
- [x] E1: `w_profile` at ±10/20/30 mm and `sensitivity_db`

### Step 2 — one correct peel

- [x] `forward/operator.py::Operator` — `focal_depth`, `roi`, `spacing`, gains, cached grid /
      steering / Gram, `response(field)`, `with_gains()` (no prefix cache: a full-grid
      `response` is one 5 ms matmul, fast enough)
- [x] `Operator.K` / `dK_dx` — centroid, analytic (`∂a_m/∂x = a_m·(x−x_m)/d_m·(−ik − 2/d_m)`)
- [x] `Operator.K` / `dK_dx` / `dK_dwidth` — blob (support ±5·width); `dK_dwidth` carries the
      dc/dwidth term of the amplitude convention (the derivative of the model as parameterised)
- [x] `Operator.K` / `dK_dx0` — boundary on the **fixed ROI grid**, untruncated derivatives
- [x] `Operator.nuisance_basis` — amplitude (+ width); no DC, no gain columns
- [x] `tests/test_operator.py` — analytic vs FD 1e-6; unit norms; parity on a `filled`
      symmetric aperture (< 1e-3 dB); spacing guard
- [x] `forward/clutter.py` — `sample_field` (DFT-exact modes on the operator grid, AR(1)
      blocks), `above_band_power_db`, `mode_count_1d`
- [x] flip `test_inv7` (+ random-scatterer negative case in `tests/test_clutter.py`)
- [x] `estimator/whiten.py::clutter_basis`, `build_whitener`
- [x] `forward/primitives.py::generate_scene` — local-w sequential sampler; ladder | physical;
      `allow_violation` fence; `assert_separation(w_profile=...)`; `WProfile`
- [x] flip `test_generated_scenes_never_violate` (+ `n_levels 0`; ROI-too-small raises; E8 fence)
- [x] `estimator/detect.py` — rank-1 point evidence, exact nulled-Gram denominators,
      `strongest_isolated` with the 1.5–3 w annulus and `Candidate.isolated`, `residual_snr_db`
- [x] `tests/test_detect.py` — evidence at truth = ρ_agg for every kind; denominators exact
- [x] `estimator/fit.py::profile_likelihood` + `score_orthogonality` + `orthogonality_floor`
- [x] flip `test_inv4` (score at 1e-6; plain measure ≤ 3× floor)
- [x] flip `test_crb` attainment (on-axis centroid, 60 dB, 200 seeds, ratio ≤ 1.10)
- [x] flip `test_single_source_peel_leaves_a_noise_limited_residual` (66 dB through a screen)
- [x] `tests/test_peel.py` — one centroid @ 48 dB → ℓ = 1; ladder @ 72 dB → ℓ = 3; K = 0 → ℓ = 0
- [x] `forward/noise.py::sigma_from_physics` (block budget: 3.5 dB + 20log10 √N_blocks)
- [x] `forward/motion.py::drift`, `nonrigid`, `averaged_K` (block-averaged over `motion.n_samples`)
- [x] `notebooks/02_one_peel_anatomy.ipynb`

### Step 3 — E3 / E4 and the sweep driver

- [x] `experiments/forward_data.py::assemble(cfg, seed)` — fixed draw order (scene → screen →
      ε_cal → clutter → noise); σ from level-0 alone; invariant 6 asserted; PSF cached
- [x] `experiments/ladder.py::run_seed` — the per-seed body (assemble → peel → record)
- [x] `experiments/sweep.py::run_sweep` — cells, resume, `ProcessPoolExecutor`, BLAS threads
      pinned, `metrics.json` last via `os.replace`
- [x] `experiments/run.py` — staging kept for sweeps (resume); `--workers` (unhashed)
- [x] `experiments/library.py::e_ladder_sweep` → E3, E4 bodies; per-seed diagnostics incl.
      `clutter_leak_snr_db`, `ceiling_hit`, realised MF SNR per primitive
- [x] `raw.npz` policy — small arrays + sha256 of Y and the final residual; `save_raw_matrices`
- [x] `metrics/discovery.py::discovery_curve` — ρ₅₀ per level, bootstrap CI, dB/level primary
      (OLS of ρ₅₀ on ℓ, ≥ 3 crossings or *inconclusive*) and secondary (unsaturated cells)
- [x] `configs/experiments/E3_smoke.yaml`; E3 `scene.kinds` axis
- [x] `configs/experiments/E8_separation_violation.yaml` (fenced; no ledger row; body at step 4)
- [x] `report/claims.py` — `refuted (<hash>)` state; E8 runs ignored; metrics `claims{}` format
- [x] `tests/test_sweep.py` — expansion, a real 2-cell run, resume, bitwise reproducibility,
      synthetic-slope recovery (replaces the step-3 xfail)
- [x] Full E3 (`d75fc1a3963c`) and E4 (`62a902982caf`) runs recorded in the evidence section;
      `45d13ed8d43c` is the mixed-kind E4 kept as evidence of the mixed-kind plateau

### Step 4 — refit, split guard, leak projection, smooth screen, calibration (done; runs at 0.1.1)

Design review (measured, 128 elements, level 0 at 72 dB): the "Schur complement on the
operator nuisance" belongs on the clutter side — extending the null with the data's own
leak directions took the ε = 1.9e-3 leak from 59 dB to 1.4 dB at 0.08 dB signal cost —
so the signal-side GLS weighting was dropped (weights ≈ 0.45 at 72 dB for level 0 only,
below the ghost bias). A dx-wide blob is −45 dB from a centroid after the null, so the
guard's single-source model must include the exact centroid. Rank-1 SVD of a pilot block
gives ε_K = √(M+Q)/ρ_pilot per patch (the one-draw review said 0.65·√(2M); the first-order LS
law with constant 1.0 is confirmed to 3 % at 64 and 128 elements, `test_calibration`): 1e-5 needs
~124 dB per patch vs 58.8 dB at the design point, where the solve leaves ε ≈ 1.4e-2 (2.1e-2 with
the differenced pilot's doubled noise and a log-normal screen).

- [x] `whiten.extend_with_leak` — 2 iterations: leak 65 → 9 → −9 dB at ε = 1.9e-3 (noise-only
      map peak 7 dB), 79 → 37 → 20 dB at 1e-2; signal cost 0.14 / 0.25 dB; a third buys
      nothing. Rank-safe increment orthonormalisation (pivoted QR); chunked coefficient product.
- [x] `skull.GainField`, `sample_smooth_screen`; operator gains as fields (flat screen bitwise unchanged);
      `forward_data.assemble` builds `op_true` from the field when `skull.spatial_modes > 0` and the
      estimator's copy from the same field with ε on its base gains (rank-1 preserved; test)
- [x] `refit.joint_refit` — evidence-map search within ±w, joint LS amplitudes, joint concentrated
      CRB. 3-level ladder at 72 dB: greedy errors 6.5 / −4.4 / 1.2 µm → −0.03 / −0.03 / 0.58,
      amplitudes 12.00 / 6.00 / 3.00, residual/noise 0.9999 — identical to the oracle branch.
- [x] `split_guard.check` — nested A ⊂ B, Δd = 3, penalty 1.5·ln(2(MQ−N_c)) ≈ 15.6; residue /
      split / second source / unresolved rival; `on_reject` stop | suppress | absorb; false-split
      rate on lone sources 0/40 after fixing the exact-branch search.
- [x] Peel wiring: rejection policies, rival trigger, `project_accepted_gains` hook
- [x] E5 (patch, helmet-deep, schur) and E8 bodies + configs; oracle variant = `joint_refit` from truth
- [x] Tests: `test_leak_projection`, `test_smooth_screen`, `test_refit`, `test_split_guard`; 129 passed
- [x] One-seed smoke at 72 dB, guard on: greedy finds all 6 levels then accepts 6 false features from
      its own residue (12 peels, ell_max); refit: 6 peels, stop at the gate, every error ≤ 2.9 CRB,
      numerically identical to the oracle. To be confirmed by E5.
      Confirmed by `12584a0bd895` (24 seeds, guard on, 72 dB): greedy 6.00 levels and 3.83 false
      features per seed; refit 6.00 levels, none, every seed stopping at the gate.
- [x] Calibration: `arfi.schedule` (C.2 table within 0.7 dB from the 8 nm floor; the optimum
      emerges) / `inject`; `blocks.PairModel` — N blocks in closed form (no bundling: a block
      mean is the static matrix times the mean screen factor, one (M,n)@(n,Q) product; AR(1)
      drift, cardiac harmonic, pilot visits at rate/n_patches with jitter; on−off differencing
      at block level); `solve.solve_gains` / `solve_operator` (rank-1 SVD of D/(d·K_raw), gauge-
      invariant, exact on a clean block); `residual.model_residue` / `per_patch_residue` /
      `achieved_eps_cal` (‖K̂−K‖/‖K‖ on a reference primitive: gauge-invariant); E2 body with four
      arms sharing each seed's data (no_pilot ε = 1.9e-3 | pilot | pilot+leak | leak only) ×
      T ∈ {3…600 s} × drift {0, 1e-3, 1e-2}, and `E2_harmonic` (0.72 / 1.0 Hz × jitter 0 / 0.1 / 0.5).
      Block noise is fixed by ρ_agg at 600 s through the *true* null, so √N is a prediction.
      Tests: `test_calibration`, `test_blocks`; 144 passed. One-seed smoke at 600 s, drift 0:
      pilot alone ε = 2.1e-2 → leak 50 dB (above the 48 dB level-0 signal); pilot + leak
      projection −7 dB; no_pilot 33 dB; leak only −37 dB.
- [x] A 10 % push-train jitter is no cure for a commensurate harmonic: ±10 % of the 1.39 s
      visit spacing is ±36° of a 0.72 Hz cycle and scales the differencing residue by only
      sin(0.63)/0.63 = 0.94; ±50 % spans the cycle and the residue averages as 1/√n (test).
      `calibration.arfi.jitter` stays 0.1 in `base.yaml`; E2_harmonic sweeps it.
- [x] Runs (2026-11-17, 32 cores, one task per seed, 30 s to 9 min each): E5 patch `12584a0bd895`,
      E5 mixed `0a9926c4b66b`, E8 `97d3e0a73b50`, E3_leak `6d409f420a5f`, E2_harmonic `632276ffb484`,
      E5 helmet-deep `cb0f68686fdd`, E5 schur `919acce1b938` (128 elements; supersedes `9fa299c355f1`),
      E2 `69fb89ab6b81` (0.2.0; supersedes `6769e396713d`). The partial laptop staging was not reused.
- [x] Findings recorded above; ledger: `C2-arfi-rho-pilot` and `C3-eps-cal-p1` supported,
      `C2-residue-removed` refuted, `S4-refit-gain` refuted by E5_mixed on a 0.12-level gap (no
      gap at all on the patch).

### Step 5 — validation, decode (done; version 0.2.0)

- [x] `validate/heldout.py`, `bootstrap.py`, `remount.py`, `falsealarm.py`
- [x] `estimator/decode.py::basis_from_features` (the refit's template, one definition)
- [x] E6, E7 bodies (`experiments/e7_seed.py`); `forward_data.assemble` takes a fixed scene on a
      fresh mount and non-rigid deformation, drawn after everything else (existing runs
      bitwise unchanged: 14 of 14 seeds re-checked). Tests: `test_validate`; 166 passed.
- [x] Runs: E6 `f074681c0d3e`, E7 `f960d844ead8`.

Definitions chosen where the appendix says only "predict held-out physical channels;
null-calibrated bootstrap; remount test" (Algorithm 1 line 10) — each is a harness decision:

- Held-out channels are receive elements (a tenth of them); the clutter null is re-derived on
  each subset; a feature passes if dropping it worsens the held-out prediction. E7 shows this
  rejects nothing at 48 dB.
- A bootstrap resample is Y plus a fresh noise draw (the gate is told √2 σ, so it is 3 dB
  harder), and each feature is re-detected conditionally on the rest of the map — one
  evidence map, not a 25 s re-peel — passing if the evidence within w/10 of it clears the
  gate and is within 1 dB of the strongest within 3 w. Threshold: max(0.5, null rate + 3 se).
- A remount is a fresh screen, clutter and noise for the same scene; a feature passes if it is
  found within w/10 on a majority of `validate.n_remounts` mounts.
- Decoding uses `n_remounts` further mounts; each true validated feature is driven with a
  random sign at `decode.snr_db` for the level-0 primitive, and accuracy is sign agreement.
- Deformation: zero-mean within the acquisition (32 de-meaned blocks stand in for 30,000),
  static per mount between mounts, correlation length 1 mm. `E8-floor3-deformation` is judged
  on the between-mount excess over the 0 µm baseline, which is close to what was put in: it
  shows the map inherits the deformation, not that 7 µm is the right number.

### Step 6 — reporting (done)

- [x] `report/tables.py` (4 tables), `report/figures.py` (5 figures), `metrics/precision.py::precision_table`.
      Tests: `test_report`; 180 passed. Figures are written to `results/figures/` (not committed).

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
