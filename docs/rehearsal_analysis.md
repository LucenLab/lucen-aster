# The analysis of a recording (P08's estimator side)

`experiments/recording_analysis.py`: `analyse_mount(recording, calibration, cfg)`,
`analyse_scenario(folder, cfg)`, and
`python -m experiments.recording_analysis <folder> --config <yaml> --out <answers.json>`.
Settings: `configs/experiments/E30_rehearsal_open.yaml` (the same in E36). It reads nothing but the
recordings and calibration files, and imports nothing from `asterism.rehearsal`.

## Step by step, and why

1. **Operator.** Uses the header's nominal element positions, f0 and c, and a line at 40 mm over ±30 mm
   (50 µm quadrature). The gains come from `calibration_mount<k>.json`. Dead elements are dropped from
   the matrices and from the operator. The peel runs on `TissueOperator`: displacement kernels, with
   point evidence maps.
2. **Reference.** `block_state` through a first-order lag of the assumed 0.05 s, with no latency. The
   true lag (30–80 ms) and latency (0–40 ms) are hidden. A wrong reference scales the strength. It
   does not move the position.
3. **Lock-in.** Every entry of the frames is regressed on [1, reference, u, u²]. Here u is the phase
   of each frame against the mean frame (`lockin.bulk_course`), i.e. the motion of the whole medium.
   The stimulus coefficient is the map's data. Its noise per entry is `coefficient_sigma` of the noise
   per block.
4. **Noise and null.** These use the clean stimulus-off blocks: off for at least 5 × 0.05 s (the
   recording's start counts as an end), taken about their mean.
   - **Noise per entry and block.** It is read OUTSIDE the template range (`learn.signal_range`;
     150 / 166 directions at 32 / 64 elements). I take up to 512 evenly spaced blocks and form the
     Gram of their out-of-range part. σ² is the median eigenvalue over the Marchenko–Pastur median,
     after setting aside the eigenvalues above the noise edge. This is chosen over the plain mean
     because a surprise outside the range (a second layer, a drifting gain) is low-rank structure
     there. With 4 strong directions the plain mean read +20 % or more, while the median stayed
     within 2 % (unit test).
   - **Bulk motion outside the range.** Measured by probe: 3e-6 of the resting echo at 20 µm and
     1.9e-5 at 50 µm. At the noise levels tried this is under 1 % of the noise power.
   - **Convention.** E|n|² = σ², per complex entry, which is the harness's `forward.noise` convention.
   - **Null.** Inside the range, the same blocks give `learn_null`, told that σ.
5. **Peel and features.**
   - **Peel.** The tissue ladder's estimator block: refit, split guard, `on_reject: suppress`,
     30 peels, 14 dB gate, centroid kernels. It runs on the training receive channels.
   - **Clustering.** First, peels within 3 w (the peel's isolation window) of a candidate the split
     guard suppressed are one feature. I added this rule after one development scenario: a level-2
     patch was rejected as unresolved, masked, then peeled from its shoulders 2 w out, giving two
     false validated features. Then peels within 1.5 w of the strongest unassigned peel form a feature
     (P08's attribution radius).
   - **Position.** The strength-weighted mean of the peels.
   - **Strength.** The root sum square of the peels' amplitudes (reflectivity × nm).
   - **Stated σ.** σ² = σ_fit² + (0.466 L)².
     - σ_fit is the peels' CRBs through the weighted mean (1–30 µm here).
     - The second term is where the brightness of a patch sits relative to its centre. To first order,
       an unresolved speckle patch is fitted at Re(N1/N2): N2 = Σχp, N1 = Σχp(x − centre). That is
       0.300 L · T₂/√2 for a Gaussian profile of FWHM L. Its 95 % interval is ±0.914 L, and 0.466 L
       is the σ whose ±1.96σ equals it.
     - L is at least one width, because an extent below the resolution cannot be told from a point.
       It is larger when the peels themselves spread further (rms spread / 0.300).
     - E17's single-peel errors (sd 0.27–0.41 L for L ≤ w) are consistent with this.
     - In practice σ ≈ 505 µm, so the 95 % interval is about ±1 mm.
6. **Validation.**
   - **Held-out.** 10 % of the live receive channels never reach the map. On them a null is re-learned
     from the same clean-off blocks. Each feature's peels, at their mapped amplitudes, predict those
     channels. The statistic is z = √2 Re⟨P, r + P⟩ / (‖P‖σ), with r the held-out data less every
     prediction. The feature passes if z > 2.33.
   - **Bootstrap.** `validate.bootstrap.survival` on the training map with 200 resamples. The
     feature's strongest peel must reach the null-calibrated threshold.
   - **Remount.** Mounts 1–3 are mapped the same way on all channels and registered to mount 0 by
     `remount.register`, which searches ±(600 µm + tolerance) with tolerance w/2. The feature must be
     found within w/2 on at least 2 of 3 remounts. I chose w/2 rather than E7's w/10 because cluster
     means move ~150 µm between mounts as weak peels come and go.
   - **Validated** means all three pass. A test that cannot run (no remounts) gives null, and the
     feature is not validated.

## Measured on the harness's own tissue recordings (not the rehearsal's)

`experiments/tissue_recording.py` is the tissue simulator driven as the brief describes: bulk motion
of 5 + 10 µm rms, 8 nm clutter held for 0.2 s, a lagged response, a skull screen, a calibration
error of 5e-3, a dead receive element, and remount poses of up to 200 µm. It adds no element jitter
and no sound-speed error.

**Development batch:** 32 elements, mounts of 2,400 / 1,000 blocks, ρ = 55 dB, 8 scenarios with a
level 0–1–2 ladder plus 4 empty scenarios, scored with P08's marks.

- **Noise:** within 0.5 % in all 12 scenarios (mark 4).
- **Found:** 21 of 23 eligible patches.
- **Mark 3:** 0 of 23 intervals miss; the largest error is 445 µm.
- **Empty scenes:** no feature at all.
- **Mark 1:** fails. There are 3 false validated features, 1.5–3.6 w from a level-0 or level-1 patch:
  shoulders of real patches, which pass all three tests because they are real signal.

**Test recordings** (32 elements, 1,200 / 400 blocks): both patches are validated within tolerance, and
the empty scene validates nothing. The 400-block remounts carry 7–14 ghost features each: about 160
clean-off blocks are too few for a range of 150. That weakens the remount test. At 1,000 blocks the
ghosts are gone.

**Time per mount:** 7–13 s for a 2,400-block, 32-element mapping mount and 1–12 s per remount.
**At P08's size** (64 elements, 6,000 / 1,500 blocks, ρ = 50 dB, a level 0–1–2 ladder, one
scenario, 200 resamples):

| | Mapping mount | Each remount |
| --- | --- | --- |
| Time (shared 32-core box, one thread) | 34.8 s, of which about 31 s is the template range, computed once per array | 2.3 s |
| Clean-off blocks | 2,339 | — |

- All three patches are validated, with errors of 183, −63 and 48 µm against a stated σ of 505 µm.
- There are no false features.
- The noise reads 0.999–1.001 of the truth in every mount.
- The null has rank 22 in a range of 168 directions.

A sealed set of 12 scenarios should take a few minutes.

## What it cannot do (and what would break it)

- **Calibration.** The calibration is used as given. Element jitter (up to 100 µm in z is about
  0.8 rad per element) and a sound-speed offset are not solved. They cost a patch up to about 5 dB
  and leave a residue that becomes extra peels near it. P08's generator has both; my test recordings
  have neither.
- **Response timing.** No latency or lag is estimated.
- **Sign.** The sign of a displacement is not recovered. A feature is a cluster with a complex
  amplitude.
- **Shoulder features.** False features at 1.5–4 w from bright patches survive validation (above).
  This is the mark this analysis is most likely to fail.
- **Too few clean-off blocks.** The null and the remount maps need clean-off blocks well above the
  range dimension (about 160 for 150 was not enough). Clutter held longer than the clean-off segments
  sample leaves directions unlearned.
- **Unresolved patches.** Positions are stated against a patch up to one width wide, so intervals are
  about ±1 mm whatever the patch's size.
- **Things that break it:** a recording without `block_state` / `block_s`; fewer than 20 clean-off
  blocks; noise that is not white outside the range (correlated across channels); a medium off the
  40 mm line, or patches nearer than 3 w to each other (they merge).
