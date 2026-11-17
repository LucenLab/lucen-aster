# asterism-sim — implementation plan and state of evidence

Living document. One checkbox per stub, grouped by the spec §8 build step; a box is
ticked when the stub ships **and** its strict-xfail marker is removed in the same
commit. The evidence section records what the harness has measured, whatever it says.

Companion documents: [`asterism_sim_spec.md`](asterism_sim_spec.md) (design),
[`ASTER_Appendix_C.pdf`](ASTER_Appendix_C.pdf) (claims under test).

## State of evidence (updated 2026-11-17, second session; steps 1–6 built; E0–E8 run; estimator 0.3.0)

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
- **Open at 0.3.0:** a mixed ladder with the refit still accepts 0.3–0.6 false features per
  seed; E7 has not been rerun.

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
