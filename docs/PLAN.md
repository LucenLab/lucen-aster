# Plan

What to do next, the rules the work follows, and the design decisions the code refers to. What has
been measured is in [FINDINGS.md](FINDINGS.md); how the record got here is in
[HISTORY.md](HISTORY.md); terms are in the [GLOSSARY](GLOSSARY.md).

## In plain terms

The simulations say the core of the method works when the data match its model, and they point to
five things that stand between it and real tissue: false features beside bright patches, a noise
estimate that fails on unfamiliar data, a calibration through real bone that needs thousands of
parameters, the precision needed in the hardware, and activity that is not confined to one plane.
Underneath them all sits the signal-to-noise ratio a real array can reach through a skull, which no
one has measured.

The steps below take these in order of evidence. Each says what motivates it, what to build, and how
success will be judged, with the pass mark fixed before any run, as everything in this repository is.

## Where things stand

The six build steps of the spec are done, and three working sessions have added tissue, a learned
null, a time axis, a wave-simulated skull, hardware tolerances, depth, a border in two dimensions, a
loader for real recordings and a blind rehearsal (asterism 0.5.1). On its own model the estimator
works as designed.

What stands between it and real tissue, in the order the evidence ranks it:

- the false features a patch of tissue leaves beside itself (gate G2 failed; P08 mark 1 failed);

- an estimate of the noise that holds on data the estimator did not write (P08 mark 4 failed);

- a calibration with thousands of unknowns, where pilots give a handful (E20, E22, E23);

- the speed of sound and the element positions, which cost a level at 0.27 % and 13 µm (E24);

- depth: a quarter of a millimetre off the focal plane leaves a residue (E25);

- the SNR itself: a paper budget puts it near 30 dB, where no tissue ladder has been run.

---

## Next steps

Each step names the finding that motivates it, what to build, and how it will be judged. Marks are
proposals here; each is written into its experiment's configuration before the first run, and a
failed mark is a result.

0. **Repeat E31-E35 officially.** Five development runs on public recordings are not yet in
   `results/` ([studies/public_recordings.md](studies/public_recordings.md#the-official-runs)). The
   data are on the compute machine's disk.

   *Done when* the five runs are committed and their numbers match the development runs.

1. **Fix the two recorded defects**, each already a strict expected failure:

   - `fit2d` on a depth-and-lateral (x-z) grid off axis stops on the tilted lobe's ridge inside its
     ±2-node bracket and ends unconverged 137 CRB from the truth
     (`tests/test_depth_experiment.py::test_every_xz_fit_converges_off_the_axis_through_the_focal_sheet_null`;
     a 400 µm bracket converges). `peel2d` should also read the fit's converged flag.

   - The peel driver raises on noise-free data, because `detect._check_nulled` judges a round-off
     residual against its own norm
     (`tests/test_depth_experiment.py::test_the_peel_driver_stops_at_the_gate_on_noise_free_data`).

   *Done when* both markers are removed, E25's depth fit attains 1.10 in all 48 ratios, and the S0
   scorecard is unchanged.

2. **A noise estimate that holds on unseen data.** P08's analysis read the noise 20 times too high in
   an empty scenario and 31 times in the artefact one, and missed by more than 10 % in 6 of 12. Real
   noise is white and Gaussian across channels (E32), so the estimate can come from the data
   themselves: frame differences, the reciprocity residual, stimulus-off blocks.

   *Mark (proposed):* within 10 % in at least 90 % of scenarios on the harness's recordings and on
   P08's open set.

   *Why it matters:* every decision the estimator makes is relative to the noise; a map made with
   the wrong noise level is either full of false features or empty.

3. **A feature model for patches of tissue, and a test for shoulders.** A patch is a cluster of
   displaced points that explains it only in part (E17); its leftovers become false features that
   grow with the SNR (E18: 7.6 per seed at 72 dB) and pass validation beside bright patches (P08:
   28). Build a joint model of a patch (its local modes, or an extended template fitted with its
   neighbours) and a validation test that asks whether a feature is explained by a brighter
   neighbour's model error. A regularised displacement-field estimator is the baseline to beat.

   *Mark (proposed):* on E18 at 62.8 dB, false features per seed within 0.5 of the empty-scene rate,
   with no loss of located levels.

   *Why it matters:* without it, the more signal there is, the more invented detail the map contains.

4. **Calibration from the resting speckle echo** (E23's named fallback, not built). A rough skull
   needs a spline per element with knots every millimetre (3,968 unknowns, E20); five pilots supply
   three orders of magnitude fewer, but every block's resting matrix has $`M \times Q`$ entries.

   *Mark (E23's, already fixed):* within one level of the true field's depth, with at most 0.5 false
   features per seed, on the rough 4 mm skull.

   *Why it matters:* this is what would let the instrument work through real, uneven bone.

5. **Speed of sound and element positions from the data.** One level is lost at a 0.27 % sound-speed
   error, 95 µm of lateral or 13 µm of axial element error (E24); the open set's failing scenarios
   carried the largest element errors the brief allows. A pilot's screen absorbs an axial error, not
   a lateral one.

   *Mark (proposed):* the E24 thresholds for these three properties raised at least threefold.

6. **Depth and a volume of tissue.** A source 0.24 mm off the focal plane leaves a residue above the
   gate (E25), and tissue so far is one line of scatterers at the focal depth. Peel with depth as a
   coordinate (`forward/operator_xz.py` exists), then run the tissue ladder on a slab of scatterers
   with clutter in depth.

   *Report* the depth reached against E18.

7. **A new blind rehearsal**, once steps 2-6 are in: a fresh sealed set from the same generator and
   brief, sealed the same way (`tools/seal.py`), with the P08 marks unchanged. This is the decisive
   check of the work above.

**Also open, smaller:** timing jitter and sound-speed drift between blocks in the tolerance table (the
tissue frames now exist); E22's range gates of 4 and 16 µs; E33 with the measured centre frequency;
the two speed-ups the profile found (57 % of a mixed seed is `Operator.response`; 69 % of a
leak-projection seed is one projection).

**For the owner of the claims, not code:** the eight questions in
[FINDINGS §12](FINDINGS.md#questions-only-the-owner-of-the-claims-can-answer), and a bench measurement
of the noise per block through a skull plate ([protocols/P10](protocols/P10_skull_in_path.md)), which
would replace most of the paper noise budget.

---

## Known limits recorded as expected failures

Besides the two defects of step 1, three strict expected failures record measured limits rather than
bugs:

| test | what it records |
| --- | --- |
| `tests/test_gamma.py::test_harness_ladder_stated_interval_holds_scene_gamma` | the $`\gamma`$ estimator's interval on a harness ladder is the spread over the map, not the model's error |
| `tests/test_helmholtz.py` (thin slab at 100 µm) | slab transmission misses its 1 % bar by 0.1-0.3 % at the coarser grid |
| `tests/test_recording_analysis.py::test_each_remount_pose_is_registered_within_a_tenth_of_a_width` | with 400 blocks a remount's pose registers within its stated $`\sigma`$ but not within $`w/10`$ |

---

## Working rules

- **Nothing is tuned to pass.** A gate, mark or prediction is written into the experiment's
  configuration before its first run. A failed gate or a refuted prediction is a result; on a failed
  gate its one named fallback is run and the work continues.

- **Tests first.** A new module starts with its contract test; a defect starts as a failing test,
  marked strict-xfail until the fix lands in the same commit that removes the marker.

- **Results are write-once.** `experiments/run.py` writes `results/<config-hash>/` and refuses an
  existing hash. A run that a later run replaces is listed in `results/SUPERSEDED.yaml` with its
  reason; the ledger, tables and figures ignore it.

- **No result moves silently.** New behaviour arrives behind a switch that is off by default; on
  every new version the S0 scorecard equals `b6daabf621d4` in all fifteen cases
  (`python experiments/compare.py results/b6daabf621d4 results/<new>`). The version is bumped when
  estimator behaviour changes, and every run records it in `env.txt`.

- **Readings are tagged.** A run made under [ASSUMPTIONS.md](ASSUMPTIONS.md) carries
  `reading: tissue` and resolves in the ledger's second column.

- **Official runs** go one at a time from a clean committed tree after `run.py --dry-run`; numerics
  run on the 32-core compute machine with BLAS pinned to one thread. A development run is labelled
  as one until it is repeated officially.

- **Git.** Small commits on `main`. Result commits made on the compute machine come back by
  `git fetch` and `git merge`, never by rebasing over published history.

### How a change is checked

1. `pytest` (868 tests collected; the full suite runs on the compute machine, while
   `tests/test_report.py` and the protocol and ledger tests run anywhere);

2. `ruff check src tests experiments tools`;

3. the S0 scorecard comparison above;

4. `python -m asterism.report.claims`: the as-written column changes only where a new run says so;

5. `python -m asterism.report.figures`, `python tools/check_links.py` and
   `python tools/check_math.py --strict` after any change to results or documents.

---

## Build record

The build order of the spec ([design/lucen_aster_spec.md](design/lucen_aster_spec.md), §8). Every
step shipped with its strict-xfail markers removed in the same commit.

| step | what | version |
| --- | --- | --- |
| 1 | units, constants, geometry (arrays, NA, isoplanatic patches), steering and PSF; E0, E1 | 0.0.x |
| 2 | the forward model (operator, primitives, clutter, skull screen, noise, motion), whitening, detection and the fit: one correct peel (notebook 02) | 0.0.x |
| 3 | the peel, depth and discovery metrics, forward data, the ladder and the sweep driver; E3, E4 | 0.0.3 |
| 4 | joint refit, split guard, leak projection, smooth screen, pilot calibration; E2, E5, E8 | 0.1.1 |
| 5 | held-out, bootstrap and remount validation, false-alarm calibration, the decoder; E6, E7 | 0.2.0 |
| 6 | the appendix tables, the figures, the precision table | 0.2.0 |

What came after the build is in [HISTORY.md](HISTORY.md#versions).

---

## Design decisions

Harness decisions that the appendix does not fix, kept visible in the metrics. Code that cites
"docs/PLAN.md" refers to this section.

### Conventions

- **Amplitude.** A feature's matrix is $`K = A \cdot c_{\mathrm{kind}} \cdot S_{\mathrm{kind}}(\theta)`$,
  with $`c_{\mathrm{kind}}`$ fixing $`\lVert K(x=0, A=1) \rVert_F = \lVert E(0) \rVert_F`$: equal raw
  energy at the on-axis reference. Null loss and off-axis roll-off are physics and are recorded per
  primitive (`null_loss_db`, `nulled_mf_snr_db`).

- **Separation.** $`\mathrm{gap}(i, j) \ge 6 \cdot \max\big(w(x_i), w(x_j)\big)`$, with $`w`$
  interpolated from E1's off-axis profile.

- **Width.** `estimator.width_nuisance: none` (the default) holds a primitive's width at its scene
  value; `subspace` frees it, with search, amplitude, subtraction, score and bound all taken in
  $`\operatorname{span}\{K, \partial K/\partial\,\mathrm{width}\}`$.

- **E3's primary cells are centroid-only**; mixed kinds are a second axis, because an edge's null loss
  would otherwise bend the octave fit.

- **Steps 2-3 use one screen patch** (`isoplanatic.lateral_patches: 1`); a spatially varying screen
  must vary smoothly, not jump.

### The step-4 design review

Measured with 128 elements and level 0 at 72 dB.

- **The operator nuisance belongs on the clutter side.** The "Schur complement on the operator
  nuisance" was tried both ways: extending the null with the data's own leak directions took the
  $`\varepsilon = 1.9\times10^{-3}`$ leak from 59 dB to 1.4 dB at 0.08 dB of signal cost, so the
  $`\varepsilon_{\mathrm{cal}}`$-weighted signal-side weighting was dropped (its weights were about
  0.45 at 72 dB, for level 0 only, below the ghost bias).

- **The split guard needs the exact centroid.** A blob one grid step wide is −45 dB from a centroid
  after the null, so the guard's single-source model must include the exact centroid.

- **What a pilot can deliver.** A rank-1 SVD of a pilot block gives
  $`\varepsilon_K = \sqrt{M+Q}/\rho_{\mathrm{pilot}}`$ per patch (the first-order law with constant
  1.0, confirmed to 3 % at 64 and 128 elements in `tests/test_calibration.py`). The $`10^{-5}`$ the null
  would need takes about 124 dB per patch against 58.8 dB at the design point, where the solve
  leaves $`\varepsilon \approx 1.4\times10^{-2}`$ ($`2.1\times10^{-2}`$ with the differenced pilot's
  doubled noise and a log-normal screen). That gap is why calibration became a clutter problem (E2,
  E3_leak, self-calibration).

### Validation, where the appendix says only "predict held-out physical channels; null-calibrated bootstrap; remount test"

- **Held-out channels** are a tenth of the receive elements. The map is peeled on the other 90 %, the
  clutter null re-derived on each subset, and each feature scored on the held-out channels with a
  $`z`$ that is $`\mathcal{N}(0, 1)`$ for a feature that is not there.

- **A bootstrap resample** is the data plus a fresh noise draw (the gate is told $`\sqrt{2}\,\sigma`$,
  so it is 3 dB harder), and each feature is re-detected with the rest of the map subtracted: one
  evidence map, not a re-peel. It passes if the evidence within $`w/10`$ clears the gate and is within
  1 dB of the strongest within $`3w`$; the threshold is $`\max(0.5,\ \text{null rate} + 3\,\mathrm{se})`$.

- **A remount** is a fresh screen, clutter and noise for the same scene at an unknown rigid offset of
  up to 300 µm, registered from the feature lists. A feature passes if it is found within $`w/10`$ on
  a majority of `validate.n_remounts` mounts.

- **Decoding** uses further mounts: each true validated feature is driven with a random sign at
  `decode.snr_db` for level 0, and accuracy is sign agreement.

- **Deformation** is zero-mean within an acquisition (32 de-meaned blocks stand in for 30,000),
  static per mount between mounts, with a 1 mm correlation length. `E8-floor3-deformation` is
  judged on the between-mount excess, which shows that the map inherits the deformation, not that
  7 µm is the right number.
