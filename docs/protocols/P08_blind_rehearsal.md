# P08: a blind rehearsal of the whole pipeline on simulated recordings

Status: frozen before any sealed scenario exists. This document, the generator brief
(`P08_generator_brief.md`), the analysis code at the tagged commit and the scoring rules below
are what "frozen" means.

## What it is for

Every other run in this repository draws its data from code written by the same hand as the
estimator, with the truth in view. This rehearsal removes both. Recordings are produced by a
generator written from a physics brief by an author who has not seen the estimator; the scene
of each recording is hidden until the estimator's answers are committed; the estimator runs
once, with only what an experiment would know. It can show that the pipeline fails on data it
did not write. It cannot show that the pipeline works on tissue: generator and estimator still
share the physics of the brief (two dimensions, single scattering, one complex gain per
element).

## What a scenario is

One mapping mount of 6,000 blocks (120 s) and three remounts of 1,500 blocks (30 s) of the same
scene, each a `MatrixRecording` (`asterism.io.recording`) of a 64-element array, with a
calibration file per mount (per-element gains as a calibrated instrument would hold them, with
an error the generator chose). A scenario holds no patch (empty), one to four displaced
patches, or a stimulus-locked change that is not a displacement (artefact).

**Told to the estimator:** nominal element positions, centre frequency, nominal sound speed,
block times, the commanded stimulus per block, the calibration file, that a skull is present.

**Hidden:** whether the scenario is empty; the patches (number, position, extent, height,
profile); the scatterers; the true element positions and sound speed; the screen and the size
of the calibration error; heartbeat and breathing; the clutter and how long it holds; the
response lag and latency; each remount's pose; the noise level.

## Sealing

Four pushed commits, in this order:

1. **Freeze.** This file, the generator brief, the analysis at its commit, the scoring code, and
   the SHA-256 of a 32-byte nonce held outside the repository.
2. **Generation.** The generator's seed is SHA-256(nonce ‖ the hash of the freeze commit), so the
   draw could not be chosen after the analysis was fixed and cannot be repeated until it suits.
   The commit holds the SHA-256 of every recording and of the truth file; the truth file itself
   stays outside the repository.
3. **Answers.** The feature lists with their stated uncertainties and the validation verdicts,
   from one run of the analysis. A crash is the answer.
4. **Reveal.** The nonce, the truth and the score.

The sealed set is 12 scenarios, order hidden: 8 with patches, 3 empty, 1 artefact. An open set
of 6 scenarios with public seeds (E30) is where the plumbing is fixed beforehand; nothing in the
analysis changes after the freeze. If the sealed run crashes on plumbing, a reserve set B may
be run after the fix; set A is reported as it fell.

## What the estimator returns per scenario

A list of features, each a position with a stated standard deviation, a strength, and three
verdicts: held-out receive channels (the map is made without them and each feature is scored on
them), bootstrap, remount (found again on a majority of the remounts after registering the
pose). A feature is VALIDATED when it passes all three. Also returned: the estimated noise per
block.

## Scoring, fixed now

A validated feature is true when it lies within 1.5 widths of a patch's centre and false
otherwise; a patch is found when a validated feature lies within max(w / 10, extent / 2) of its
centre (the rules of `asterism.metrics.tissue_depth`, w = 1,084 um).

| # | Mark | Comes from |
| --- | --- | --- |
| 1 | No validated feature in any empty or artefact scenario, and at most one false validated feature in the whole set | E6 `fc8e156f1f58` (none in 200 empty scenes at the gate); E7 `3abee1cd90ea` (no false feature survives the three tests) |
| 2 | Of the patches whose own SNR in the mapping mount is at least 26 dB (the generator records it: the norm of the patch's change over the noise of the on-minus-off matrix; 26 dB leaves 6 dB for the null and the lock-in above the 20 dB at which E17 locates a small patch), the share found is not below the 2.5 % binomial quantile of the open set's share | E30; E17 `eb705fcc4f5d` |
| 3 | The stated 95 % intervals on position miss the patch centre no more often than the 97.5 % quantile of Binomial(n, 0.05) | E5_mixed `d1c4c8a834b6` (errors 0.82-1.23 of their bound) |
| 4 | The estimated noise per block is within 10 % of the truth in every scenario | — |

Reported without a mark: every mapped feature with its three verdicts against the truth; the
depth reached against E18's for the same realised SNRs; what the hidden hardware errors were.

What a pass means: the pipeline, frozen, returned no false map and honest uncertainties on
recordings it did not write. What a fail means is read off the mark that failed, and is a
result.
