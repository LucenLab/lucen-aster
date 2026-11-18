# History

How the harness and its record developed. What is measured now is in [FINDINGS.md](FINDINGS.md);
this file keeps what was concluded at each stage, what was later corrected and why, and which runs
replaced which. It merges the three session summaries of 17-18 November 2026, which remain in the
git history (`docs/SUMMARY_2026-11-17.md`, `...b.md` and `...c.md` at commit `09c5a0c`).

## In plain terms

The harness was built and run over three working sessions on 17-18 November 2026. The first finished
the estimator and its tests; the second corrected the record and audited the estimator; the third
moved toward real tissue. Along the way some conclusions turned out to be wrong and were corrected,
and some runs were replaced by better ones. This file keeps that record, so that any number quoted
elsewhere can be traced to where it came from and why it changed.

## Versions

| version | what changed | session |
| --- | --- | --- |
| 0.0.1-0.0.3 | build steps 1-3: geometry, the forward model, one correct peel, the E3 / E4 sweep driver; 0.0.3 fixed two detector defects (edge templates at the field's edge; cross-kind rivals) | before the sessions below |
| 0.1.0, 0.1.1 | step 4: joint refit, split guard, leak projection, smooth screen, pilot calibration; sweep and judging fixes | 1 |
| 0.2.0 | step 5: held-out, bootstrap and remount validation, the decoder; the E2 schedule claim judged at its 600 s cell | 1 |
| 0.3.0 | the position fit of edges and blobs corrected; width as an optional nuisance | 2 |
| 0.4.0 | a feature's kind as a coordinate of the refit; an honest held-out test; remount pose; self-calibration on the clutter; the harmonic remedy; the time-domain channel path, the full-wave solver, two lateral dimensions, the $`\gamma`$ estimator | 2 |
| 0.5.0 | the tissue reading: a second ledger column, `asterism.tissue`, the learned null, the stimulus schedule and lock-in, tissue scoring; merged tracks (true hardware as a transfer, skull transfer tables, field fit, a border in 2-D, the x-z operator, `asterism.io`, the noise budget, the blind-rehearsal generator); the self-calibration fix for fields built from pilots | 3 |
| 0.5.1 | `GainField.d_dx` is zero where a sampled field holds its value | 3 |

## Session 1 (17 November 2026): steps 4-6 of the build

Steps 4, 5 and 6 of the build order were finished and every experiment from E2 to E8 got a run.

- **Built.** One pool task per (cell, seed) with spawned workers and BLAS pinned to one thread
  (pooled and serial runs byte-identical); the step-4 estimator (refit, guard, leak projection,
  smooth screen, pilot calibration and its closed-form block model); `validate/` and the decoder
  (0.2.0); the precision table, four appendix tables and five figures (step 6). Tests went from
  146 to 180.

- **Measured** (numbers now in FINDINGS): refit removes the greedy peel's false features but adds
  no depth at 128 elements (E5); the leak projection removes the $`\varepsilon_{\mathrm{cal}}`$ plateau (E3_leak); the pilot
  alone does not restore $`\sqrt{N}`$ averaging, pilot plus leak projection does (E2); a commensurate
  harmonic defeats the pilot unless the jitter spans its cycle (E2_harmonic); ladders down to one
  width of separation still reach 5.9-6.0 levels (E8); no false feature in 200 empty scenes (E6).

- **Harness defects found and fixed (0.1.1):** the sweep pool forked on Linux so the BLAS pin never
  reached the workers; `run.py` pinned BLAS after numpy had loaded; E5_schur's greedy cells
  inherited `refit: true`; `residue_redetection_rate` could not be non-zero under the suppress
  policy; bodies judged claims their config did not list; a child config inherited its parent's
  sweep axes (E2_harmonic resolved to 216 cells instead of 12); `env.txt` called every run dirty.

- **Judgment calls**, each recorded where it applies: the bootstrap is a conditional re-detection,
  not a re-peel (a full mixed re-peel took about 25 s); a child config's `sweep:` replaces its
  parent's; `residue_redetection_rate` was redefined; two superseded runs were kept on disk.

- **Four statements of this session were wrong** (corrections 1-4 below): the mixed-shape plateau,
  the two width claims, "every experiment has a run" (E0 had none), and the reading of E7's false
  survivors.

- Instance time: about 2 hours.

## Session 2 (17 November 2026): correcting the record, auditing the estimator, independent data paths

The follow-up list: correct the record, audit the estimator, judge every claim that can be judged,
test the calibration chain end to end, and build the first data paths that do not share the
estimator's own forward model. Five parallel tracks (housekeeping, $`\gamma`$, two dimensions, channel data,
full-wave) were merged, and their experiments rerun officially; their development numbers were
reproduced in every case checked.

What changed in the picture:

1. **Mixed shapes work.** The two-level ceiling was a defect in the position fit (0.3.0); the last
   false features came from a blob named an edge (0.4.0). A six-level mixed ladder is recovered in
   full at 72 dB with no false feature.

2. **A level costs 6 dB everywhere it was measured**: the patch, three helmet points with
   twelve-level ladders, and two lateral dimensions. At the assumed $`\gamma`$ every floor is finer than
   quoted.

3. **Calibration is a clutter problem, and the clutter can calibrate.** Solving the gain errors from
   the clutter's own leak gives full depth even at a 3 % error, and the whole chain on one
   acquisition reaches the true screen's depth.

4. **But only for one screen.** As soon as the screen error varies with position nothing recovers
   the ladder, and a wave simulation through a layered skull says one screen is good to 2 % over a
   quarter of a millimetre. *(Corrected in session 3: in the five-pilot cells the self-calibration
   did nothing because of a defect; correction 8.)*

5. **Speckle breaks the modelled clutter null** (1.2 dB against 42 dB on a uniform reflector); a
   null learned from other blocks recovers 87 dB.

6. **Several verdicts rest on conventions the appendix does not state.** Eight questions were
   written down for the owner of the claims ([FINDINGS §12](FINDINGS.md#questions-only-the-owner-of-the-claims-can-answer)).

- **Judgment calls:** a primitive's width is held at its scene value by default; a feature changes
  kind when the joint fit gains 6 in log-likelihood (derived, not tuned); the held-out test needs
  the map made without the held-out channels, so E7 uses 90 % of the receive channels; remounts sit
  at an unknown rigid offset of up to 300 µm, registered without fiducials; each claim's judging
  rule was written before its run; a floor better than quoted is still "refuted"; the clutter
  self-calibration, the wider null and the harmonic remedy are switches, off by default, so every
  earlier run is bitwise what it was.

- **Not done then** (most done in session 3): edges of finite length and depth in 2-D; a
  self-calibration that solves a position-dependent screen; a ladder on speckle; scatterers in a
  volume; an estimator on full-wave data; a fit that trusts the calibrated phase; the two speed-ups
  the profile points to (57 % of a mixed seed is one function, 69 % of a leak-projection seed one
  projection).

- Instance time: about 6.2 hours.

## Session 3 (17-18 November 2026): toward tissue

The session took the eight open questions, adopted working answers to them (the tissue reading,
[ASSUMPTIONS.md](ASSUMPTIONS.md)) and built what those answers call for: tissue as scatterers that
are displaced, a clutter null learned from the recording, a time axis with heartbeat and breathing,
a wave-simulated skull under the estimator, hardware tolerances, depth, a border in two
dimensions, a loader for real recordings, and a blind rehearsal on data the estimator did not
write. Decisions by the repository owner: public recordings only; tissue-reading verdicts beside
the existing ones; on a failed gate, one named fallback and then continue.

What changed in the picture (details in FINDINGS):

1. The ladder starts lower than the appendix says: the cited paper gives 8.03 nm or 6.7 nm, not 12.

2. On paper the electronics, not the clutter, set the floor: about 30 dB of aggregate SNR through
   2.5 mm of skull, not 48.3.

3. On tissue a feature is a cluster, and its sign is lost below half a cell (gate G2 failed).

4. A clutter null learned from stimulus-off blocks works; for clutter held 0.6 s it needs the
   resting echo's null added (gate G1 passed on its fallback).

5. A level costs 8.3-8.6 dB on tissue; the octave rate and the discovery floor are refuted under
   the tissue reading at the assumed $`\gamma`$.

6. Heartbeat and breathing are removed by the learned null, not by the lock-in.

7. A skull needs thousands of calibration unknowns; five pilots cannot supply them.

8. The border claim is refuted: 1.03 µm for a 10 mm border, and precision grows as $`L^{-0.39}`$.

9. Depth matters at 0.24 mm.

10. One level is lost at 2.7e-3 in sound speed, 95 µm lateral or 13 µm axial element error.

11. Public recordings: point targets are rank one, arrays 10-42 % wider than modelled, noise
    white and Gaussian.

12. The blind rehearsal: half the patches found with honest uncertainties and nothing in empty
    scenes, but 28 false features beside real ones and the noise misread in half the scenarios.

- **Judgment calls:** the eight working answers, each with the branch also simulated; on a failed
  gate its one named fallback was run and the track continued; the rehearsal's analysis was frozen
  unchanged after the open set failed two marks, because the cause found was a missing capability,
  not plumbing; of three defects found in existing code one was fixed (0.5.1) and two recorded as
  strict expected failures (the 2-D fit's bracket off the focal plane; the peel on noise-free data).

- **Not done:** a field calibration from the resting echo (E23's named fallback); element positions
  or sound speed solved from the data; the rehearsal's shoulder false features and its noise
  estimator; timing jitter and drift between blocks in the tolerance table; clutter in depth,
  scatterers off the focal line, speckle that decorrelates, a 3-D skull, shear waves; the range
  gates of E22; the official runs of E31-E35. These are the starting points of [PLAN.md](PLAN.md).

- Instance time: about 22 hours, of which about 14.7 were idle: a remote wait loop matched its own
  command line, never ended, and kept the idle watchdog's heartbeat fresh. Lesson recorded: never
  touch a heartbeat inside a wait loop, and never match a pattern that appears in the same command
  line.

## Corrections log

Statements that were wrong when made, and what replaced them. Every replaced run stays on disk and
is listed under [Superseded runs](#superseded-runs).

| # | found | the statement | what is true, and the run that shows it |
| --- | --- | --- | --- |
| 1 | session 2 | Mixed-kind ladders plateau at 2.2-2.5 levels, and "the oracle does no better", so the ceiling is physical (E3, E5_mixed, E7). | A defect in the edge and blob position fit: the search maximised an objective whose peak lay 200-300 µm from the truth, and the oracle went through the same fit. Fixed in 0.3.0; mixed refit 4.83 / 5.67 / 5.92 of 6 at 48 / 60 / 72 dB (`8fa6cf38e73d`, `d1c4c8a834b6`). |
| 2 | session 2 | `C1-w-patch` and `D2-helmet-2mhz-w` supported. | Never compared: E1 listed its claims whenever the widths were finite. Measured 1,084 and 437 µm against 654 and 231: refuted (`cda352e0c61c`). |
| 3 | session 2 | Every experiment from E0 to E8 has a run. | E0 had not been run, and its body could not list a claim (now `e8f7a985f119`). |
| 4 | session 2 | E7's validation lets mislocated features through. | Its false survivors were the mislocated edges and blobs of correction 1, not a weakness of the tests (rerun `3abee1cd90ea`). |
| 5 | session 2 | The helmet's width is about 360 µm. | Measured on an arc geometry no config reaches; the helmet configs run a planar line, where E1 measures 437 µm. |
| 6 | session 2 | `S4-refit-gain` refuted (E5_mixed). | The verdict rested on a 0.12-level gap inside the seed scatter; the rule now asks for a gap of at least 0.5 levels and two standard errors, and gives no verdict (gap $`0.46 \pm 0.16`$). |
| 7 | session 2 | The held-out test passes 100 % of features. | It tested features on the noise they were selected on; the map is now made without the held-out channels and the test is calibrated (z is N(0, 1) for a feature that is not there). |
| 8 | session 3 | In E10 no recipe recovers when several pilots are joined. | The self-calibration rescaled base gains that a field built from samples ignores, so it did nothing in the five-pilot cells. Fixed in 0.5.0 (`tests/test_selfcal.py`); rerun `cc707c1a5d7d`: the conclusion stands for all three recipes. |
| 9 | session 3 | (code) A gain field built from pilots is correct beyond its outer samples. | `GainField.d_dx` returned the spline's slope where the field holds its value, so the fit's dK/dx carried a slope K did not have. Fixed in 0.5.1; E10 rerun `4c631052a0a5`, depths identical. |
| 10 | session 3 | E4's run matches its config. | Its only run (0.0.3) was made with `split_guard: true`; the config resolves to false. Rerun at 0.5.0 (`3acbc7b85b4d`), same numbers; `tests/test_run.py` now holds every key of a 0.4.0+ run fixed. |
| 11 | session 3 | (document) The P08 generator brief describes the SNR as scaled by $`\sqrt{M \cdot M}`$. | The generator used the norm over $`\sigma`$, which is what P08 defines; no number changes. The brief is a frozen record and is left as written. |

## Superseded runs

From `results/SUPERSEDED.yaml`; the ledger, the tables and the figures ignore the left column.

| run | replaced by | why |
| --- | --- | --- |
| `0a9926c4b66b` | `8b5fe9399ec3` | E5_mixed: the pre-0.3.0 edge and blob fit |
| `8b5fe9399ec3` | `d1c4c8a834b6` | E5_mixed at 0.3.0, before a feature's kind became a coordinate of the refit |
| `2602cda7a077` | `d4d54069b325` | E0: the suite and the two E.7 numbers on the merged 0.4.0 tree |
| `d4d54069b325` | `e8f7a985f119` | E0 on the 0.5.0 tree |
| `45d13ed8d43c` | none | E4 with mixed kinds: its plateau came from the pre-0.3.0 fit |
| `48280b233328` | `cda352e0c61c` | E1: the two quoted widths were listed as supported without being compared |
| `62a902982caf` | `3acbc7b85b4d` | E4: made with `split_guard: true`; rerun at 0.5.0, same numbers |
| `632276ffb484` | `5a3011a2256e` | E2_harmonic: rerun with the harmonic remedy, a second frequency and drift |
| `6769e396713d` | `69fb89ab6b81` | E2_calibration: the 600 s schedule figure was judged at the 3 s cell |
| `69fb89ab6b81` | `541c3d382b8b` | E2_calibration: it listed `C3-eps-cal-p1` on a proxy; E9_eps_floor judges that claim |
| `9fa299c355f1` | `919acce1b938` | E5_schur: the greedy cells ran the refit |
| `c83435116b61` | `cc707c1a5d7d` | E10: the self-calibration did nothing in the five-pilot cells (correction 8) |
| `cc707c1a5d7d` | `4c631052a0a5` | E10 at 0.5.1 after the gain-field slope fix; depths identical |
| `d75fc1a3963c` | `8fa6cf38e73d` | E3: the pre-0.3.0 fit in the mixed-kind cells; centroid cells unchanged |
| `f074681c0d3e` | `c2cbebd53dc6` | E6: the pre-0.3.0 fit (the detector tries every kind) |
| `f960d844ead8` | `3abee1cd90ea` | E7: the pre-0.3.0 fit; held-out test on a map made from every channel; no pose |
