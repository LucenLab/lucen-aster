# Findings

What the harness has measured about the Asterism recursive p = 1 estimator and the claims of
[Appendix C](ASTER_Appendix_C.pdf), by topic. State of evidence on 18 November 2026: asterism
0.5.1, experiments E0-E26 and E30-E36, 64 current runs.

> **Everything here is simulation unless a section says otherwise.** Each number comes from a
> run folder `results/<hash>/` named beside it, or from a study in [`studies/`](studies/). The
> figures are drawn from those folders by `python -m asterism.report.figures`, the claim ledger
> by `python -m asterism.report.claims`. Runs that a later run replaces are listed in
> `results/SUPERSEDED.yaml` and are not quoted. How the record changed, including statements
> that were later corrected, is in [HISTORY.md](HISTORY.md); what comes next is in
> [PLAN.md](PLAN.md).

## How to read this document

- **Two readings of the appendix.** *As written* (the strength reading): a feature's 12 nm is a
  source strength and the 8 nm clutter is a band-limited field in the raw matrix, which is what
  the harness first modelled. *The tissue reading*: the eight working answers in
  [ASSUMPTIONS.md](ASSUMPTIONS.md), in which a feature is a patch of tissue displaced by a height,
  the clutter rides on the tissue's speckle, and the null is learned from the recording. Runs
  made under the second carry `reading: tissue` and resolve in their own column of the ledger;
  neither reading moves a verdict made under the other.
- **Units.** dB is amplitude (20 log10). "SNR" is the aggregate SNR of the level-0 feature over
  the whole acquisition (30,000 blocks of 20 ms) unless stated. *w* is the measured two-way
  FWHM, 1,084 µm at the patch point. Level ℓ of a ladder has γ^ℓ of level 0's contrast (and is
  w/2^ℓ wide under the tissue reading); *depth* is the number of levels the peel locates. γ =
  0.5 is assumed throughout and is not measured.
- **Operating points.** The patch: 2 MHz, NA 0.30, 128 elements, focus at 40 mm, a 60 mm field.
  Three helmets: 2 MHz and 3 MHz at NA 0.85, and 1 MHz at NA 0.90 deeper.
- **Verdicts** compare numbers: a floor finer than quoted is still *refuted*. A claim that
  depends on γ never gets a scalar verdict; the ledger says "γ unmeasured" and names the runs
  that disagree at the assumed γ.

## Contents

1. [Summary](#1-summary)
2. [Resolution: the two-way width](#2-resolution-the-two-way-width)
3. [Depth: what a level costs](#3-depth-what-a-level-costs)
4. [The estimator on its own model](#4-the-estimator-on-its-own-model)
5. [Clutter and the null](#5-clutter-and-the-null)
6. [A feature in tissue](#6-a-feature-in-tissue)
7. [Calibration and the skull](#7-calibration-and-the-skull)
8. [Hardware tolerances](#8-hardware-tolerances)
9. [Geometry: depth and borders](#9-geometry-depth-and-borders)
10. [Real recordings](#10-real-recordings)
11. [The blind rehearsal](#11-the-blind-rehearsal)
12. [Open questions, derived results and limits](#12-open-questions-derived-results-and-limits)
13. [Appendix: run index](#13-appendix-run-index)

## 1. Summary

### In brief

1. **The width the appendix uses is 1.7-1.9 times too narrow.** It is the paraxial formula; the
   measured two-way width is 1,084 µm at the patch point, not 654. [§2](#2-resolution-the-two-way-width)
2. **A level of depth does not cost the appendix's 12.04 dB.** It costs 6.02 dB when a level is a
   source strength (four operating points and two dimensions agree), 8.3-8.6 dB on speckle
   when a level is a displaced patch, and 11.7 dB only on a uniformly reflecting sheet.
   [§3](#3-depth-what-a-level-costs)
3. **The ladder starts from less SNR than the appendix says.** Its source paper gives 8.03 nm
   (44.8 dB), not 12 nm (48.3 dB); a paper noise budget through 2.5 mm of skull puts the
   central estimate at 30.5 dB (range 16-45), with the electronics, not the clutter, setting the
   floor. [§3.3](#33-the-snr-the-ladder-starts-from)
4. **Every discovery floor hangs on γ, which is unmeasured.** At the assumed γ the floors come out
   finer than quoted under the strength reading (≤ 18 µm against 41) and coarser on tissue
   (121 µm). The deposited maps cannot give γ. [§3.4](#34-discovery-floors-and-γ)
5. **On its own model the estimator works as designed.** A peel reaches its Cramér-Rao bound,
   the joint refit removes the greedy peel's false features, 200 empty scenes give no feature,
   and mixed shapes are recovered in full once two fit defects were fixed. [§4](#4-the-estimator-on-its-own-model)
6. **The clutter null decides most outcomes.** A 0.19 % gain error leaks the clutter at four times
   the level-0 source unless the clutter changes every block or the leak is projected out. On
   speckle the modelled null removes 1.2 dB of clutter; a null learned from the recording
   removes 87 dB, passes gate G1 with its fallback, and removes heartbeat and breathing.
   [§5](#5-clutter-and-the-null)
7. **A displaced patch is not a point.** Below half a resolution cell its sign is lost; at a cell
   and above no template explains it (gate G2 failed), so the tissue ladder counts clusters of
   displaced points. [§6](#6-a-feature-in-tissue)
8. **One gain per element calibrates, but a skull needs thousands.** Pilots plus self-calibration
   reach the true screen's depth while one screen describes the skull; through a rough skull one
   screen holds over a quarter of a millimetre, a model needs about 4,000 unknowns, and five
   pilots supply three orders of magnitude fewer. [§7](#7-calibration-and-the-skull)
9. **Geometry and hardware are tight.** A source 0.24 mm off the focal plane leaves a residue above
   the gate; a 10 mm border is located to 1.03 µm, not 0.32 (refuted); one level is lost at a
   0.27 % sound-speed error or 13 µm of axial element error. [§8](#8-hardware-tolerances), [§9](#9-geometry-depth-and-borders)
10. **Real data and a blind test.** Public recordings confirm rank-one point targets and white
    Gaussian noise, and show arrays 10-42 % wider than modelled. On recordings it did not write,
    the frozen pipeline found half the patches with honest intervals and nothing in empty scenes,
    but mapped 28 false features beside real ones and misread its noise in 6 of 12 scenarios.
    [§10](#10-real-recordings), [§11](#11-the-blind-rehearsal)

### Claim ledger

`python -m asterism.report.claims` resolves every quantitative claim of the appendix to the run
that judges it. Quoted values are the appendix's; measured values are at the operating point
the claim names.

| Claim | Quoted | Measured | As written | Under the tissue reading |
| --- | --- | --- | --- | --- |
| `C1-w-patch` two-way width, patch | 654 µm | 1,084 µm | **refuted** `cda352e0c61c` | not judged |
| `D2-helmet-2mhz-w` width, helmet 2 MHz | 231 µm | 437 µm | **refuted** `cda352e0c61c` | not judged |
| `C2-arfi-rho-pilot` pilot SNR | 78.8 dB | 78.66 dB | **supported** `541c3d382b8b` | not judged |
| `C2-residue-removed` √N restored by the pilot loop | 0.0 dB | 43.8 dB above (0.0 dB with the leak projection) | **refuted** as stated `541c3d382b8b` | not judged |
| `C3-parity-zero-cost` unknown width and contrast | 0.0 dB | ≤ 0.012 dB (7-15 dB off axis if the phase is unknown) | **supported** `6a6170ade804` | not judged |
| `C3-eps-cal-p1` gain error allowed for 5 µm | ε_cal 1.9e-3 | at 1.9e-3: 0.07 µm with the leak projection, 33 µm without | **supported** `8845d613625f` | not judged |
| `C3-octave-rate` dB per level, γ 0.5 | 12.04 dB | 6.02 dB (5.66-6.36); tissue 8.32 dB (7.80-8.88) | γ unmeasured; **refuted at the assumed γ** `8fa6cf38e73d` | γ unmeasured; **refuted at the assumed γ** `10aa589f2aac` |
| `C4-discovery-floor` patch, ℓ = 4 | 41 µm | ≤ 18 µm; tissue 121 µm (101-144) | γ unmeasured; **refuted at the assumed γ** `8fa6cf38e73d` | γ unmeasured; **refuted at the assumed γ** `10aa589f2aac` |
| `C4-centroid-precision` isolated source | 1.57 µm | 0.88 µm on axis, 1.8-2.0 µm off | **refuted** `a1e737b52dcc` | not judged |
| `C4-boundary-precision` 10 mm border | 0.32 µm | 1.03 µm (0.98-1.09), L^-0.39 | unsupported (needs answer 8) | **refuted** `626afbd1cf5e` |
| `D1-null-cost-patch` 2-D null cost | 0.238 dB | 0.376 dB (0.373-0.379) | **refuted** `fccf003cc6cc` | not judged |
| `D2-helmet-{2mhz,3mhz,1mhz}-floor` | 6.2 / 4.1 / 11.7 µm | 1.17 / 0.72 / 2.14 µm | γ unmeasured; **refuted at the assumed γ** `aa098606b3db` `4aa5e8d7fe47` `8d08d95a56bd` | not judged |
| `E7-rank1` point source through a screen | s₂/s₁ 1e-16 | 2.1e-16 | **supported** `e8f7a985f119` | not judged |
| `E7-phase-dilution` 2° phase error | 42.1 dB | 42.03 dB (41.77-42.31) | **supported** `e8f7a985f119` | not judged |
| `S4-refit-gain` refit depth at 72 dB | 7 → 9 levels | no gap to close (0.46 ± 0.16 levels) | no verdict `d1c4c8a834b6` | not judged |
| `S5-false-feature-rate` at the 14 dB gate | 0 per scene | 0 in 200 scenes (≤ 0.018, 95 %) | **supported** `c2cbebd53dc6` | not judged |
| `E8-floor3-deformation` | 7.0 µm | an input, not a claim | input | input |

## 2. Resolution: the two-way width

**The width the appendix uses is the paraxial formula; the measured two-way width is 1.66-1.94
times larger at every operating point.** (E1 `cda352e0c61c`; `C1-w-patch` and `D2-helmet-2mhz-w`
refuted.)

![Measured two-way width against the paraxial figure at four operating points](figures/psf_profiles.png)

| operating point | measured w | paraxial | ratio | sidelobe floor |
| --- | --- | --- | --- | --- |
| patch: 2 MHz, NA 0.30 | 1,084 µm | 654 µm | 1.66 | −30.5 dB |
| helmet: 2 MHz, NA 0.85 | 437 µm | 231 µm | 1.89 | −39.6 dB |
| helmet: 3 MHz, NA 0.85 | 291 µm | 154 µm | 1.89 | −39.5 dB |
| helmet: 1 MHz, NA 0.90, deep | 845 µm | 436 µm | 1.94 | −35.7 dB |

- The measurement is right: an unapodised line aperture gives 0.886 λz/D = 1,083 µm at the patch
  point. The appendix's 0.51 λ/(2NA) is the figure that is off.
- At the patch point the width grows off axis: 1,421 / 1,477 µm at ∓20 mm and 1,925 / 2,020 µm at
  ∓30 mm, with sensitivity −3.5 / −2.9 and −7.1 / −6.3 dB (the random layout is asymmetric). The
  helmet points are flat across the field (2 MHz: 435-454 µm), because their apertures are
  128-329 mm wide.
- 128 elements over 25 mm is a λ/4 pitch: dense, not sparse. The spec's −12 dB sidelobes belong to
  about 32 elements (an optimised 32-element layout gives −25 dB).

## 3. Depth: what a level costs

The appendix's octave law, ℓ_max = ln ρ / [(2p − 1) ln 2 + ln(1/γ)], gives 12.04 dB of SNR per
level at γ = 0.5. What a level costs depends on what a level is.

### 3.1 Strength reading: 6.02 dB per level

**Each level costs exactly its contrast step, 20 log₁₀(1/γ) = 6.02 dB at γ = 0.5; the (2p − 1) ln 2
term of the appendix is absent.** (E3 `8fa6cf38e73d`, 198 cells, 24 seeds each.)

![Mean depth against SNR for three contrast decays, with the 6.02 and 12.04 dB per level lines](figures/depth_vs_snr.png)

| γ | measured, dB per level (95 %) | predicted without the ln 2 term | the appendix |
| --- | --- | --- | --- |
| 0.35 | 9.09 (8.51-11.97) | 9.12 | 15.14 |
| 0.5 | 6.02 (5.66-6.36) | 6.02 | 12.04 |
| 0.7 | too few crossings to fit (bootstrap 2.34-4.06) | 3.10 | 9.12 |

The same rate wherever it was measured:

| ladder | dB per level (95 %) | depth at 62.8 dB | run |
| --- | --- | --- | --- |
| patch, centroids, 6 levels | 6.02 (5.66-6.36) | 6 of 6 (saturated) | `8fa6cf38e73d` |
| helmet 2 MHz, 12 levels | 6.08 (5.93-6.24) | 8.54 | `aa098606b3db` |
| helmet 3 MHz, 12 levels | 6.12 (5.94-6.26) | 8.67 | `4aa5e8d7fe47` |
| helmet 1 MHz deep, 12 levels | 6.04 (5.91-6.18) | 8.62 | `8d08d95a56bd` |
| two lateral dimensions, 5 levels | 6.4 (5.8-8.0) | — | `fccf003cc6cc` |
| patch, mixed centroids, edges and blobs | 7.5-8.2 (wide: an edge sits 17.6 dB lower after the null) | — | `8fa6cf38e73d` |

The six-level patch ladder saturates above about 44 dB at γ = 0.5, so floors measured on it there
are bounds.

### 3.2 Tissue reading: 8.6 dB per level on speckle

**When level ℓ is a patch w/2^ℓ wide and 12 nm × 0.5^ℓ high, a level costs 8.6 dB on speckle and
11.7 dB on a uniform sheet; both predictions fixed before the run hold.** (E18 `10aa589f2aac`,
24 seeds; `C3-octave-rate` and `C4-discovery-floor` refuted at the assumed γ under this reading.)

![The ladder on tissue: amplitude per level, located fraction per level, false features](figures/tissue_ladder.png)

| medium | dB per level before the null (95 %) | predicted | after the null |
| --- | --- | --- | --- |
| speckle | 8.62 (8.18-9.15) | 9.03 ± 0.75: the height halves, and the root of the extent's halving | 8.32 (7.80-8.88) |
| uniform sheet, from level 2 | 11.68 (11.16-12.23) | 12.04 ± 0.75: height and extent both, once a patch is well under a cell | — |

| SNR (speckle, known-scatterer null) | levels located in half the seeds | located fraction, summed | false features per seed |
| --- | --- | --- | --- |
| 43.2 dB (the paper's text, 6.7 nm) | 3 | 2.75 | 0.67 |
| 44.8 dB (the paper's table, 8.03 nm) | 3 | 2.92 | 0.92 |
| 48.3 dB (the appendix) | 3 | 3.17 | 1.29 |
| 62.8 dB | 5 | 4.67 | 4.46 |
| 72 dB | 6 | 4.92 | 7.62 |

- The learned null gives the same depth within 0.05 level in every cell.
- The appendix's 12.04 dB is what a sheet gives; speckle gives 8.3-8.6 dB and the strength reading
  6.02 dB.
- False features grow with the SNR: they are residues of the coarse patches, which a set of
  displaced points explains only in part ([§6](#6-a-feature-in-tissue)).

### 3.3 The SNR the ladder starts from

**The appendix's 48.3 dB rests on a 12 nm displacement its own source paper does not report, and on
an 8 nm per-block floor that a paper noise budget does not reach through a skull.**

![The aggregate SNR from the appendix, its source paper and a paper noise budget, above the depth the tissue ladder reaches](figures/snr_budget.png)

| level-0 displacement | patch | helmets | source |
| --- | --- | --- | --- |
| 12 nm, over an 8 nm per-block floor and 30,000 blocks | 48.3 dB | 62.8 dB | the appendix (not in the paper it cites) |
| 8.03 nm | 44.8 dB | 59.3 dB | the paper's table (Sci. Rep. 14, 24756, Fig. 5) |
| 6.7 nm | 43.2 dB | 57.7 dB | the paper's text |

At the paper's displacements the existing ladders lose what 6 dB per level predicts (0.58 and 0.84
of a level):

| ladder (strength reading) | at the appendix's SNR | at 8.03 nm | at 6.7 nm | run |
| --- | --- | --- | --- | --- |
| patch, centroids | 5.92 of 6 | 5.54 | 5.21 | `24c83808b268` |
| patch, mixed kinds | 5.12 of 6 | 4.71 | 4.46 | `24c83808b268` |
| helmet 2 MHz | 8.54 of 12 | 8.00 | 7.83 | `e48763f5181a` |
| helmet 3 MHz | 8.67 of 12 | 8.00 | 8.00 | `37d53501442f` |
| helmet 1 MHz deep | 8.62 of 12 | 8.04 | 7.92 | `689edae98740` |

A paper noise budget ([studies/noise_budget.md](studies/noise_budget.md); nothing measured, several
inputs unsourced) puts the electronic noise above the 8 nm the appendix assumes:

| skull | noise per block and cell, best transmit coding (range) | aggregate SNR for 12 nm (range) |
| --- | --- | --- |
| 2.5 mm | 62 nm (12-330 nm) | 30.5 dB (16-45) |
| 4 mm | 310 nm (39 nm-2.5 µm) | 16.5 dB (−2 to 35) |
| 6.5 mm | 4.6 µm (0.25-86 µm) | −6.9 dB (−32 to 18) |
| 2.5 mm, one element fired at a time | 1.05 µm (0.19-5.8 µm) | 5.9 dB (−9 to 21) |
| the appendix assumes | 8 nm | 48.3 dB |

- The range is set by the skull's insertion loss, then the transducer's receive efficiency
  (unsourced), then the backscatter of brain tissue. A bench measurement of the noise per block
  ([protocol P10](protocols/P10_skull_in_path.md)) would replace most of it.
- No tissue ladder has been run below 43.2 dB, so the depth at the budget's central estimate is
  not known.

### 3.4 Discovery floors and γ

| floor | quoted | strength reading (γ 0.5) | tissue reading (γ 0.5) |
| --- | --- | --- | --- |
| patch, `C4-discovery-floor` | 41 µm | ≤ 18 µm (16.6-19.4): the ladder is exhausted, so a bound | 121 µm (101-144) |
| helmet 2 MHz | 6.2 µm | 1.17 µm (1.02-1.35) | not run |
| helmet 3 MHz | 4.1 µm | 0.72 µm (0.63-0.82) | not run |
| helmet 1 MHz deep | 11.7 µm | 2.14 µm (1.87-2.46) | not run |

Under the strength reading the floors are finer than quoted because a level costs 6 dB, not 12;
on tissue the floor is coarser because fewer levels clear the gate.

![The patch floor against γ at two SNRs, with the volume-scaling range of γ](figures/gamma_sensitivity.png)

- **The floor depends on γ more than on anything else measured** (E4 `3acbc7b85b4d`): at 48.3 dB it
  is 271 / 139 / 70 / 60 µm at γ = 0.10 / 0.20 / 0.30 / 0.35 and below 17 µm, unresolved by a 60 mm
  field, from γ = 0.5. Across the volume-scaling range of γ (0.125-0.354) the patch floor is
  about 240-60 µm, under the 450 µm biological independence scale in every case.
- **Volume-scaled amplitudes** (E3_physical `dcdf7e0552b2`): incoherent scaling (γ 0.354) gives
  4.21 / 5.92 / 6.00 levels at 48.3 / 62.8 / 72 dB; coherent scaling (γ 0.125) 2.12 / 3.00 / 4.00.
- **γ is unmeasured and the deposited maps cannot give it** ([studies/gamma_data_search.md](studies/gamma_data_search.md)).
  The appendix's "Lefebvre" and "Blodgett" are one paper (Sci. Rep. 14, 24756 (2024)); its
  deposit is seven RMS-velocity maps of 91-95 pixels of 30 µm, each pixel an average over a 0.5 mm
  disc. `metrics/gamma.py` (which recovers 2^−H within 0.6 % on synthetic fields) refuses all
  seven.
- A spectrum gives an RMS ratio per octave, which equals `scene.gamma` only for a space-filling
  texture: one compact feature per level reads γ/√2, and edges read 0.707 whatever their
  amplitudes.

## 4. The estimator on its own model

### 4.1 One peel

**A lone source is found, located at its Cramér-Rao bound and subtracted down to the noise.**

![One peel, stage by stage: the evidence map before and after each subtraction](figures/one_peel_anatomy.png)

- A lone centroid at 48.3 dB through a screen is found at evidence 260 (equal to the SNR, by its
  definition), fitted 0.75 µm from the truth against a bound of 0.94 µm, amplitude 12.02 nm,
  residual over noise 0.9999. Over 200 seeds at 60 dB the RMS error is within 1.10 of the bound,
  with no bias.
- The null turns the point response into a "Mexican hat" with −3 dB shoulders about one width
  out, so a rival peak counts only in the annulus 1.5-3 w.
- **The ladder bias.** In a three-level ladder at 72 dB the greedy level-0 fit is off by 5.6 µm
  (120 times its bound): each other source's low-frequency energy is spread over the field by the
  global-mode null as a smooth ghost whose gradient shifts the fit. The residues that remain end
  the recursion (the figure's last panel). The joint refit removes both.
- Template norms need the nulled Gram matrix: an edge template is 99.7 % inside the clutter span.

### 4.2 Greedy peel against joint refit

**The greedy peel re-detects its own residues as features; the joint refit does not, and adds depth
where there is a gap to close.**

![Greedy, refit and refit-from-truth peels: depth and false features against SNR](figures/algorithm_variants.png)

| ladder | greedy peel | joint refit | refit started from the truth | run |
| --- | --- | --- | --- | --- |
| 128 elements, centroids, 60 / 72 / 84 dB | 6.00 levels; 1.67 / 3.83 / 5.67 false per seed | 6.00; none | 6.00; none | `12584a0bd895` |
| 32 elements, centroids | stalls at 5.3-5.7 levels | closes 80-100 % of the gap | — | `12584a0bd895` |
| mixed kinds, 48 / 60 / 72 dB | 5.08 / 5.62 / 5.54 levels; 2.2 / 3.6 / 5.1 false | 5.00 / 5.88 / 6.00; 0.17 / 0.04 / 0.00 | 4.67 / 5.83 / 6.00 | `d1c4c8a834b6` |
| helmet, 12 levels, 60-96 dB | peaks at 10.6 (84 dB), falls to 8.0 at 96 dB; 2.3-2.9 false | 8.0 / 10.1 / 12.0 / 12.0 / 12.0 | as the refit | `cb0f68686fdd` |

- `S4-refit-gain` (7 → 9 levels at 72 dB) gets no verdict: the greedy-to-truth gap at 72 dB is
  0.46 ± 0.16 levels, under the 0.5 the rule asks for.
- **Mixed shapes work.** The two-level plateau reported in the first session was a defect in the
  position fit of edges and blobs (fixed in 0.3.0); the last false features came from a blob
  taken for an edge (fixed in 0.4.0: a feature's kind is a coordinate of the joint refit). On the
  fixed scorecard (S0, 15 cases, 12 seeds) the mixed refit case at 72 dB went from 1.83 to 5.83 to
  6.00 of 6 levels, and from 7.3 to 0.58 to 0.00 false features per seed, across 0.2.0, 0.3.0 and
  0.4.0, with every point-source case unchanged. The scorecard at 0.5.0 and 0.5.1 equals
  `b6daabf621d4` in all fifteen cases.
- The accepted-gain projection is not needed where the refit works and does not help where it is
  needed: at ε_cal = 1e-2 nothing removes the 5-6 false features per seed (`919acce1b938`).

### 4.3 False alarms and separation

- **No feature in empty scenes at the operating gate** (E6 `c2cbebd53dc6`, `S5-false-feature-rate`
  supported): 0 in 200 scenes at 14 dB (95 % upper bound 0.018 per scene); 0.44 per scene at 8 dB,
  0.010 at 10 dB, none from 12 dB. The noise-only map peaks at 7.4 dB on average and 11.0 dB at
  worst.
- With every switch on (refit, kind re-selection, guard, leak projection, a 1.9e-3 screen error;
  `fc8e156f1f58`): none in 200 at 14 dB, 0.005 per scene at 10 dB, 0.74 at 8 dB.
- **The separation rule does not limit depth** (E8 `97d3e0a73b50`): with refit and guard, ladders
  spaced 6, 3, 2 and 1 widths apart reach 5.92-6.00 levels at 48.3 dB with at most 0.01 false
  features per seed and under 4 µm of bias.

### 4.4 One feature alone: precision

| quantity | measured | quoted | run |
| --- | --- | --- | --- |
| centroid on axis, 48.3 dB, 200 seeds | 0.88 µm (0.80-0.96), at its bound | 1.57 µm: `C4-centroid-precision` refuted | `a1e737b52dcc` |
| centroid 10 / 20 mm off axis | 2.01 / 1.84 µm | — | `a1e737b52dcc` |
| isolated edge / blob on axis | 1.18 / 0.97 µm (2.1-2.9 µm off axis) | — | `a1e737b52dcc` |
| cost of an unknown real contrast and width on an edge's position | ≤ 0.012 dB anywhere | 0.0 dB: `C3-parity-zero-cost` supported | `6a6170ade804` |
| the same cost with an unknown phase (complex amplitude) | 0.2 dB on axis, 7-9 dB at 5-10 mm, 12 dB at 20 mm, 15 dB at 25 mm | — | `6a6170ade804` |
| position error at ε_cal 1.9e-3, 84 dB, 8 nm clutter | 0.070 µm with the leak projection, 33 µm without | 5 µm: `C3-eps-cal-p1` supported | `8845d613625f` |
| bound on a blob's width at its own 48.3 dB | 11.7 µm at 50 µm wide, 5.9 at 100, 2.4 at 300 | — | `615aecd4d5b9` |

- An edge that is found is located at its bound: 30.2 µm RMS against a bound of 29.6 µm for 50 µm
  edges in a mixed ladder at 48 dB.
- A fit that trusted the calibrated phase would be 7-15 dB more precise off axis; a phase error of
  1 mrad would then bias the position by about 0.14 µm at 20 mm.
- Sizes below the resolution are measurable at these SNRs; the bound falls as 1/ρ.

### 4.5 Validation and decoding

**After held-out channels, a bootstrap and a remount, the refit map keeps 4.8 true features per seed
and no false one.** (E7 `3abee1cd90ea`, 24 seeds, mixed kinds, 48.3 dB.)

- The refit maps 5.17 features per seed, 5.00 true. True features pass the held-out test 97.5 % of
  the time (its own power is 98 %), the bootstrap 97.5 % and the remount 98.3 %. The greedy peel
  maps 6.67, 1.67 of them false; 37.5 % of those pass the held-out test (they are residues of real
  sources), 15 % the bootstrap and 0-2.5 % the remount: **the remount is what removes ghosts.**
- A decoder on mounts the map never saw, 6 dB per decision: 0.789 accuracy (0.752-0.826), 1.00 at
  level 0 falling to 0.62 at level 5.
- Remounts carry an unknown rigid offset of up to 300 µm, registered to 1.8 µm RMS without
  fiducials.
- A 7 µm static deformation between mounts raises the between-mount scatter of well-located
  features from 1.79 to 5.44 µm; within one acquisition, 7 µm of zero-mean motion adds 1.05 µm.
  `E8-floor3-deformation` is an input, not a tested claim.
- The cheap bootstrap (each feature re-detected with the rest of the map subtracted) gives the
  verdict of a full re-peel for 42 of 42 features (`15591e6e74d3`).

## 5. Clutter and the null

In the raw matrix the 8 nm clutter is about 2,500 times the level-0 source in amplitude (in one
lateral dimension; 10^7 in two). What the null leaves of it decides depth and false features. The
null also costs the features themselves. Through the 21 modes of the 1-D null over a 60 mm field:

| feature | loss through the null |
| --- | --- |
| centroid on axis | 3.4 dB (the two-way transfer function is triangular: 54 % of a point's energy lies below the clutter band edge) |
| centroid 20 mm off axis | 0.1 dB |
| blob | about 5 dB |
| edge | 17-25 dB (a step's energy is low in spatial frequency) |

An edge that is found is nevertheless located as precisely as a centroid, because ∂K/∂x₀ of an edge
is point-like: peeling depth limits discovery, not precision.

### 5.1 What the modelled null assumes

**The harness's modelled null removes the clutter exactly because the clutter is drawn from the
same band-limited modes. Each idealisation was relaxed in turn, and each matters.**

![Depth and clutter leak against the clutter's coherence time](figures/clutter_coherence.png)

| idealisation | relaxed (48.3 dB unless stated) | run |
| --- | --- | --- |
| one clutter field for the whole 600 s | with ε_cal 1.9e-3 and no leak projection: 2.21 levels for a fixed field, 3.21 / 4.42 / 5.83 for coherence times of 60 / 6 / 0.6 s, 6.00 with no false feature when the field is new every 20 ms block; the leak falls 10 dB per decade of coherence time | `de387b429b12` |
| a null with the clutter's exact band limit | one mode pair short: 0.75 levels, leak 45.5 dB; one to five pairs generous: no loss of depth, 0.13-0.70 dB more cost on level 0 | `25c6f7a1d978` |
| clutter periodic over the field | band-limited on a domain 1.37-3.3 field lengths long: 0.25-0.38 levels and 5-7 false features per seed; a null from the modes of a domain twice as long (30 columns for 21) restores 5.79-5.88 | `297e95672e44` |
| clutter of 8 nm | without the leak projection the cost of a calibration error follows the clutter one for one: 5.12 / 3.46 / 2.21 / 0.54 / 0.00 levels at 0.8 / 2.5 / 8 / 25 / 80 nm | `6fd1a199693e` |
| sources that do not drift | harmless up to 100 µm of drift at 48.3 dB (30 µm at 72 dB); 1.8 false features per seed at 300 µm | `b90065e27b73` |

Whether a calibration error of 1.9e-3 is tolerable is therefore a statement about how fast the
clutter changes, by 40 dB.

### 5.2 Speckle breaks the modelled null

**Carried by diffuse scatterers, the 8 nm clutter is rejected by 1.24 dB by the modelled null, against
41.8 dB on a uniform sheet; a null learned from other blocks rejects 87 dB.** (E12 `bcb8581cb3a5`,
noise-free, exact gains.)

![Clutter removed by each null, uniform sheet against speckle](figures/speckle_null.png)

- The product of a random reflectivity and a smooth displacement is not band-limited in the
  matrix. For a fixed set of scatterers the clutter still fills only 21 dimensions, but a
  different 21 for every set: a null learned from 42 other clutter fields on the same scatterers
  removes 87.3 dB (86.4-88.2); one built from the resting matrix as carrier 23.5 dB (22.1-24.9) by
  least squares and 9.7 dB by delay-and-sum; with the scatterers known, 90.9 dB.
- Checked three ways: a second data path (agreement to 8e-9 dB), the closed form for a white
  reflectivity (1.000, 0.88-1.12), and counting (21 of 89 significant directions is 1.17 dB).
- **A displaced scatterer is not a point source.** Its echo change is a derivative kernel: the point
  template misses 1.06 / 2.78 / 4.63 % of it at 0 / 10 / 20 mm, which at 48.3 dB leaves a residue
  over the gate 20 mm off axis in every seed. With the displacement template the residue is
  2e-4 σ. The time-domain channel path that shows this (E11 `b82013dc3e46`) reproduces the
  estimator's operator to 1e-13.
- A 12-bit converter recovers a 12 nm shift with half a step of dither (gain 1.000 / 0.999 /
  0.987 at 24 / 48 / 72 dB of backoff).

### 5.3 A null learned from the recording

**A null learned from stimulus-off blocks gives the same depth and false features as one built from
the true scatterers. For clutter that persists 0.6 s it needs the resting echo's null added, and
with that it passes gate G1.** (E16 `c0b78fa63e22`, fallback `b38680d92ed4`; tissue reading.)

![Clutter left per seed by each null against gate G1, and false features per null](figures/learned_null.png)

| null (48.3 dB) | clutter new every block: seeds at or under −6 dB (worst) | held 30 blocks: seeds at or under −6 dB (worst) | extra cost on a patch | false features per seed, held 30 blocks, 48.3 / 62.8 dB |
| --- | --- | --- | --- | --- |
| known scatterers (oracle) | 24 of 24 (round-off) | 24 of 24 (round-off) | — | 1.29 / 4.46 |
| learned from stimulus-off blocks | 24 of 24 (−17.0 dB) | **11 of 24 (−2.9 dB)** | −0.02 dB | 1.21 / 4.29 |
| learned + resting echo (the fallback) | 24 of 24 (−21.3 dB) | 23 of 24 (−5.5 dB) | +0.6 dB | 1.25 / 4.67 |
| resting echo as carrier | 22 of 24 | 1 of 24 | — | 1.25 / 9.17 |
| modelled (the harness's null) | 0 of 24 | 0 of 24 | — | 14.58 / 18.92 |

- **Gate G1**, fixed before the run: clutter at or under −6 dB in 23 of 24 seeds, at most 1 dB of
  extra cost on a patch, a located shortfall of at most 0.25 level, at most 0.2 extra false
  features per seed, and at most 0.5 false features per empty scene. The learned null failed the
  first condition for clutter held 30 blocks; by the rule fixed beforehand its named fallback was
  run, and it meets all five. The tissue track stands on it.
- **Empty scenes**: no false feature in 48 per cell with either null (`305f004a8bee`, `91ce88a45275`).
- **How many blocks the null needs** (`4db80fe8efee`, clutter held 30 blocks): 210 stimulus-off
  blocks find 11 of the 21 directions (12.3 false features per seed), 600 find 14.5 (6.0), 2,000
  find 20 (0.9), 6,000 or more all 21 (about 1.0, as the known null).
- Clutter locked to the stimulus at 10 % comes through the learned null at the level of the noise
  (−0.1 to −3.2 dB), under the 14 dB gate: depth and false features do not move.
- Not gated: at 62.8 dB the fallback reaches 0.4 level less than the known null (4.29 against
  4.67).

### 5.4 Heartbeat and breathing

**Micrometres of cardiac and respiratory motion are removed by the learned null, which learns the
motion's directions, not by the lock-in.** (E19 `072107eabc9d`, tissue reading.)

![Depth and false features per case when the tissue moves with heart and breath](figures/physiology.png)

- The motion sizes are assumptions: 5 µm rms with the heart at 1.1 Hz and 10 µm rms with breathing
  at 0.25 Hz, rates wandering 5 %; the stimulus is jittered on/off epochs over 30,000 blocks.
- With the learned null every case stays within 0.1 level and 0.5 false features per seed of no
  motion (3.00 levels, 1.12 false), including three times the motion, 1 % of the heartbeat locked
  to the stimulus, a pulsing vessel and an unjittered stimulus. With the null of the medium at
  rest, the regression lock-in leaves 3.42 false features per seed and the plain on/off
  difference 14.96.
- The level-0 height is read 0.5-0.8 nm off its 12 nm (its noise: 0.13 nm), with or without
  motion: a bias of about 5 % from the template, not the motion.
- The tissue model's plumbing (E15 `176733ce46ed`): reduced frames agree with frames built from
  the scatterers to 1.3e-13 (2.5e-8 with the nanometre fields, tolerance 5e-8). A level-0 patch is
  2.81e-5 of the resting matrix, so 48.3 dB of aggregate SNR needs 58.4 dB of echo SNR per matrix
  entry and block.

### 5.5 The null in two dimensions

- **`D1-null-cost-patch` refuted** (E14 `fccf003cc6cc`): the 2-D clutter null (37 modes) costs a
  point source 0.376 dB averaged over a 20 × 20 mm patch (0.373-0.379 over 24 aperture draws;
  0.88 dB on axis) against the quoted 0.238 ± 0.1. That is 1.7-1.8 times the mode-count formula;
  the cost falls with the patch size (0.57 dB at 10 mm, 0.32 at 40 mm) and the element count
  (0.69 dB at 32, 0.36 at 256).
- A one-row grid behind a collinear aperture reproduces the 1-D harness bit for bit.

## 6. A feature in tissue

**A displaced patch of speckle is not one point: below half a resolution cell its sign is lost, and
at a cell and above no template explains it.** (E17 `eb705fcc4f5d`, 48 seeds; gate G2 failed in
both classes.)

![Sign, residue and location of one displaced patch by its extent, per template](figures/tissue_feature.png)

- **The resting echo as carrier** (a height with a real amplitude) locates patches of half a cell
  and more in at least 92 % of seeds at 48.3 dB, but leaves a residue above the gate in every seed:
  it explains 0.87-0.92 of a patch one or two cells across.
- **The sign of the height** is right in 100 % of seeds for patches of a cell and more, 94-96 % at
  half a cell, 85 % at a quarter and 62-73 % below: chance. Working answer 4 (a known phase) holds
  for the coarsest level only.
- **A patch spreads over local modes.** Its energy in the point term and the first three lateral
  derivatives of the kernel is 0.54-0.61 / 0.27-0.29 / 0.09-0.12 / 0.03-0.04 at one cell and 0.99
  in the point term at a sixteenth. With those modes fitted the residue is under the gate in at
  least 94 % of seeds for a quarter cell and less, 69-81 % at half a cell, 2-6 % at one cell.
- **A displaced point with a free amplitude** at 20 dB locates patches of a quarter cell and less in
  71-100 % of seeds, where G2 asked 80 %.
- What the null costs a patch: 25.7 dB at four cells, 9.2 dB at two, 3.9-4.4 dB at one, 2.3 dB at a
  half, 1.8-1.9 dB below.
- By the rule fixed beforehand the tissue ladder therefore peels every feature as displaced
  points with free complex amplitudes, and counts a cluster of peels within 1.5 widths of a patch
  as one feature (`metrics/tissue_depth.py`).

## 7. Calibration and the skull

### 7.1 A gain error binds through the null, not the model

**A 0.19 % gain error costs 0.07 µm through the source model and about 33 µm through the clutter
null: it leaks the clutter at about four times the level-0 source.**

- With ε_cal = 1.9e-3, the appendix's own requirement (C.3.3), the centroid ladder plateaus at 1.5 /
  1.9 / 3.1 levels (γ 0.35 / 0.5 / 0.7) at every SNR from 24 to 84 dB; at 1e-2 it reaches about 0.2
  (E3 `8fa6cf38e73d`). The appendix derives ε_cal from the signal model alone; the null needs
  about a hundred times more.
- **The leak projection removes the plateau**: two iterations reach 6.0 levels from 54 dB at
  ε_cal = 1.9e-3 and at 1e-2, at 5.73 dB per level (E3_leak `6d409f420a5f`).
- **Pilot calibration** (E2 `541c3d382b8b`): `C2-arfi-rho-pilot` supported (78.66 dB against 78.8).
  `C2-residue-removed` refuted as stated: the pilot alone leaves ε = 1.9e-2 at 600 s and a residue
  43.8 dB above the noise-only map; pilot plus leak projection restores the √N averaging (0.0 dB
  of deviation at 600 s).
- A clutter harmonic commensurate with the pilot visits (0.72 or 1.44 Hz) ruins the pilot solve
  (ε 2.1-6.4) unless the jitter spans its cycle; fitting the harmonic on the pilot-free blocks
  restores ε = 1.9e-2 in every case (E2_harmonic `5a3011a2256e`; the frequency taken as known).
- **Self-calibration on the clutter.** The leak is linear in the per-element gain errors, with
  regressors the data supply, and the clutter is 2,500 times the level-0 source, so the errors can
  be solved rather than only nulled. A shrunk Gauss-Newton solve converges in two steps and
  infers the error scale itself. Six seeds, depth of 6 / false features per seed / clutter leak:

  | ε_cal, SNR | two leak-projection steps | self-calibration and one leak step |
  | --- | --- | --- |
  | 1e-2, 48.3 dB | 6.00 / 0.00 / −11 dB | 6.00 / 0.00 / −37 dB |
  | 3e-2, 48.3 dB | 6.00 / 0.17 / 7.5 dB | 6.00 / 0.00 / −34 dB |
  | 1e-2, 72 dB | 6.00 / 0.50 / 12 dB | 6.00 / 0.00 / −14 dB |
  | 3e-2, 72 dB | 5.83 / 6.17 / 31 dB | 6.00 / 0.00 / −11 dB |

  It assumes one gain per element over the field.

### 7.2 The chain on one acquisition

**Pilots, screen, null and peel on one acquisition reach the true screen's depth while one gain per
element describes the skull; an error that varies with position defeats every recipe.** (E10
`4c631052a0a5`, 16 seeds.)

![Depth and false features per calibration recipe, against the true screen](figures/calibration_chain.png)

| 600 s at 48.3 dB: levels of 6 (false features per seed) | one screen, one pilot | one screen, five pilots | screen that varies, one pilot | screen that varies, five pilots |
| --- | --- | --- | --- | --- |
| the true screen | 5.75 (0.19) | 5.75 (0.19) | 5.88 (0.12) | 5.88 (0.12) |
| pilot alone | 0.06 (11.4) | 0.19 (11.3) | 0.00 (11.7) | 0.00 (11.5) |
| pilot + two leak-projection steps | 5.81 (0.12) | 0.44 (10.9) | 0.00 (11.8) | 0.06 (11.8) |
| pilot + self-calibration + one leak step | 5.75 (0.19) | 0.62 (10.7) | 0.00 (11.8) | 0.00 (11.8) |

- At 60 s the self-calibrated chain reaches 4.25 levels, as the true screen does.
- Each pilot's solve carries its own noise, so five pilots joined by interpolation disagree by
  2-3e-2 from patch to patch; one pilot on a screen that truly varies is off by 0.19 away from
  itself. Every recipe describes one error per element.

### 7.3 One screen per element through a wave-simulated skull

**One complex gain per element, fitted over a patch of the field, holds to the 2 % the pilot loop
delivers only over 0.26-0.31 mm of a rough skull: a quarter of a resolution cell.** (E13
`7e980b49c0fd`; a 2-D fluid Helmholtz solver through synthetic three-layer skulls.)

![Error of one screen per element against the patch it is fitted over, three skulls](figures/skull_screen.png)

| skull | error per mm of patch (2.5 / 4 / 6.5 mm thick) | patch at which the error reaches 2e-2 |
| --- | --- | --- |
| rough | 0.070 / 0.082 / 0.119 | 0.31 / 0.26 / under 0.2 mm |
| smooth | 0.033-0.098 | 0.63 / 0.39 / 0.21 mm |
| flat slab | 0.026-0.061 | 0.79 / 0.53 / 0.36 mm |

- C.3.3's 1.9e-3 lies below the smallest patch measured (0.2 mm) for every skull.
- The slab's error is the plate's apparent depth, which a position fit absorbs; a random skull's
  is absorbed by neither a free amplitude nor a free position.
- Reverberation: the second singular value of a point target's gated matrix is above 1.9e-3 of the
  first for every gate shorter than about 13 µs.
- The solver is two-dimensional and has no shear waves; thickness variation and roughness are
  assumptions (roughness carries 18-54 % of the error). Design and validation:
  [design/fullwave_design.md](design/fullwave_design.md).

### 7.4 How many unknowns a skull needs

**A rough skull needs a spline per element with knots every millimetre, about 4,000 calibration
unknowns; five pilots supply three orders of magnitude fewer.** (E20 `1ce79de810a0`, E22
`48e98b9df8b8`, E23 `3e8dfbdc960a`.)

![False features against the calibration model the estimator is given, three skulls, three SNRs](figures/skull_unknowns.png)

- **Oracle fits (E20).** For the two-way error to fall under 3.8e-2 / 2.5e-3: a rough skull needs a
  cubic spline in x per element with knots every 1 mm (3,968 unknowns) / 0.5 mm (7,552); a smooth
  one 2 mm (2,176) / 1 mm; the flat slab one thin screen on the nominal plate (104) for both. One
  screen per element never holds a random skull, nor do one to three thin screens.
- **The estimator on data through the skull** (E22, data-given null, four-level ladder). On the
  rough 4 mm skull the 1 mm and 0.5 mm splines give the whole ladder with no false feature from 48
  to 72 dB; the 2 mm spline holds at 48.3 dB only (1.4 and 4.0 false features per seed at 60 and 72
  dB); one screen per element leaves 7 false features per seed at every SNR. Behind the modelled
  null 104 of the 117 cells below the true table fail; the 13 that hold are the flat slab's. The
  mark fixed for a lone source with the true table was missed narrowly: RMS error over the bound
  1.15 (288 draws; worst cell 1.23) against 1.10, every source located.
- **Five pilots** (E23, pass mark missed). On E10's flat screen behind a data-given null every route
  reaches the true field's depth (5.75 of 6, 0.19 false features). On the rough 4 mm skull none
  does:

  | route from five pilots, rough 4 mm skull | levels of 4 | false features per seed |
  | --- | --- | --- |
  | the true field | 4.0 | 0 |
  | one thin screen on the plate | 3.06 | 4.3 |
  | interpolation between pilots | 2.19 | 5.4 |
  | a spline per element | 1.56 | 5.3 |
  | one pilot | 0.06 | 7.6 |

  The named fallback, a field solved from the tissue's resting echo, is not built.

## 8. Hardware tolerances

**One ladder level is lost at a 0.27 % sound-speed error, 95 µm of lateral or 13 µm of axial element
error; behind a data-given null the operator may be two to seven times worse than first-order
arithmetic allows.** (E21 `5355e708e501`, E24 `4435919126f0`, 16 seeds; tissue reading.)

| property wrong, all else exact (48.3 dB, data-given null) | costs one level | after one screen fitted on axis | moves level 0 by one CRB |
| --- | --- | --- | --- |
| sound speed, dc/c | 2.7e-3 | 2.7e-3 | < 5e-4 |
| centre frequency, df/f | 2.6e-3 | 2.6e-3 | < 5e-4 |
| focal depth | 117 µm | 114 µm | < 20 µm |
| element position, lateral (rms) | 95 µm | 54 µm | 11 µm |
| element position, axial (rms) | 13 µm | 451 µm | < 10.7 µm |
| element width | 0.69 λ | 0.69 λ | 1.08 λ |
| unmodelled attenuation | 4.5 dB/cm | 3.8 dB/cm | 8.4 dB/cm |

- A pilot's screen absorbs an axial position error, not a lateral one. The 0.1-false-feature
  thresholds fall below the smallest values run for most properties. The full tables, the modelled
  null, 72 dB and the band-limited properties are in [studies/tolerances.md](studies/tolerances.md).
- **E21's first prediction fails in all 18 rows**: behind a data-given null, false features start
  where the nulled template residue times the amplitude SNR is 27-85, not 5-12.5. The second holds
  in 13 of 18 rows (at 8 nm of clutter the data-given null tolerates about 860 times the modelled
  one's error, not 3,600-5,300). The third holds: the level-0 bias is the noise-free shift of the fit
  in 96 % of the 432 cells.
- Not simulated: timing jitter and sound-speed drift between blocks (1 ps of two-way delay is
  0.77 nm; a drift of 3e-7 between on and off blocks equals 12 nm at 40 mm).

## 9. Geometry: depth and borders

### 9.1 A source off the focal plane

**A quarter of a millimetre off the focal plane is enough for the focal-plane estimator to leave a
residue above the gate; a fit with depth as a coordinate attains its bound where it converges.**
(E25 `5b9e84762b3a`, marked as not passed.)

![Residue and lateral error of a source off the focal plane](figures/depth_offset.png)

| | on axis | 10 mm off axis |
| --- | --- | --- |
| residue crosses the 14 dB gate, 48.3 dB | 0.24 mm off the plane | 0.62 mm |
| the same at 62.8 dB | 0.04 mm | 0.12 mm |
| lateral position moved per mm off the plane | 3.8 µm | 251 µm |

- A fit with depth as a coordinate keeps the RMS error within 1.10 of its bound in 44 of 48 ratios.
  The four that miss are a 10 mm source behind the focal-sheet null, where the 2-D fit's bracket
  leaves the truth outside and the fit ends unconverged: a defect recorded as a strict expected
  failure (`tests/test_depth_experiment.py`).
- The axial width is 11.5 lateral widths. The time-domain path matches the x-z operator to 1e-13.

### 9.2 One side of a region in two dimensions

**A 10 mm border is located to 1.03 µm (0.98-1.09), not 0.32 µm, and the error shrinks as L^−0.39,
not L^−0.5: `C4-boundary-precision` refuted.** (E26 `626afbd1cf5e`, phase unknown, behind the 2-D
modelled null, 48.3 dB per resolution cell; tissue reading, answer 8.)

![RMS position error of a border against its length, with the bound and the appendix's figure](figures/border_precision.png)

- The exponent is −0.389 (−0.424 to −0.356; the bound's −0.388) against −0.5 ± 0.05. The design
  pass had predicted about −0.37: a uniformly displaced border is a coherent line that each
  element pair sees near the pair's midpoint, and the midpoints thin out toward the aperture's
  edge.
- The fits attain the bound in all 168 cells (0.97-1.02). With the SNR fixed for the whole border
  instead of per cell, the exponent is −0.31 behind the null and about 0 without it.

## 10. Real recordings

**Public channel recordings confirm two assumptions and correct one: point targets are rank one and
the noise is white and Gaussian, but real arrays are 10-42 % wider than their model.** (E31-E35,
development runs that have not yet been repeated officially; [studies/public_recordings.md](studies/public_recordings.md).)

| check | result | marks met |
| --- | --- | --- |
| E31, a wire target on three probes | rank one down to the speckle on all three; two-way width over the model by 42 % (C5-2v), 10 % (L12-3v) and 34 % (L12-5); the time-zero mark is ill-posed on two probes | 4 of 9 |
| E32, noise (C5-2v) | frame-difference noise white across channels (correlation 0.0054 against 0.0052 for independence) and close to Gaussian (excess kurtosis 0.12); no feature in 200 matrices at the gate. Hadamard-encoded data are not Gaussian | 6 of 8 |
| E33, speckle | real speckle fills 14-36 % fewer directions than a volume of point scatterers, and 4-6 times more than the harness's line | 6 of 8 |
| E34, a null learned from resting frames (rat liver in vivo) | removes 0.17 dB: the frames are nearly uncorrelated (0.01-0.23) | 1 of 2, vacuously |
| E35, one screen across the field | under a pork layer no wire is in focus; with no layer, wires' phases differ by 0.23 rad, the method's floor | descriptive |

- The deposits are the Stanford phantoms and rat liver (Figshare+, Apache 2.0) and the ESPCI pork
  and head-phantom set (Zenodo, CC BY 4.0).
- None of these recordings holds a displacement, bone at 2 MHz, or the instrument's geometry: they
  can refute assumptions about arrays, noise and speckle, not confirm detection.

## 11. The blind rehearsal

**On recordings it did not write, the frozen pipeline found half the eligible patches with honest
uncertainties and nothing in empty scenes, but mapped 28 false features beside real ones and
misread its own noise in 6 of 12 scenarios.** (P08; E30 `274c3e81863e` on the open set, E36
`8bfaf5be81a3` on the sealed set.)

![Per scenario of the sealed set: noise read against truth, validated features, element error](figures/rehearsal.png)

How it was kept blind: the generator (`asterism.rehearsal`) was written from a physics brief by an
author who did not see the estimator, and the analysis ([protocols/P08_analysis.md](protocols/P08_analysis.md))
by another who did not see the generator. The analysis was frozen after the open set; the sealed
set's hashes were committed before the analysis ran on it, and its answers before the reveal.
The truth's seed is SHA-256(nonce ‖ the freeze commit) ([protocols/P08_blind_rehearsal.md](protocols/P08_blind_rehearsal.md)).

| mark, fixed in advance | open set: 6 scenarios | sealed set: 12 scenarios (8 with patches, 3 empty, 1 artefact) |
| --- | --- | --- |
| 1. no validated feature in an empty or artefact scenario, and at most one false validated feature in the set | **failed**: 18 false validated, 2 of them in empty or artefact scenarios | **failed**: 28 false validated; none in the empty scenarios, 3 in the artefact one |
| 2. of the patches with at least 26 dB of their own, a share found no lower than the open set's allows | sets the reference share: 4 of 7 | **held**: 8 of 16 found (5 needed) |
| 3. the stated 95 % position intervals miss no more often than Binomial(n, 0.05) allows | **held**: 1 miss in 8 | **held**: 2 of 19 miss (3 allowed) |
| 4. the noise per block estimated within 10 % in every scenario | **failed**: read 27.7 times the truth in one scenario | **failed** in 6 of 12: 20 times in an empty one, 31 times in the artefact one, 1.1-3 times in four others |

- The false features sit around true patches in every scenario that has patches, including two
  with only 10-14 µm of element jitter: the shoulders of bright patches, which the analysis's
  author named as a limit in advance. The open set's diagnosis, element-position errors up to
  96 µm rms axially that the analysis does not solve, explains the noise failures in part and the
  false features hardly at all. The cause of the noise failures is not established.

## 12. Open questions, derived results and limits

### Questions only the owner of the claims can answer

The appendix leaves these open. The harness works under the answers in
[ASSUMPTIONS.md](ASSUMPTIONS.md) and simulates the other branch where the tissue decides.

1. In which data is the 8 nm clutter a smooth band-limited field: the raw echo-difference matrix
   (true for a uniform reflector only), that matrix with the rest-frame echo as carrier, or a
   displacement map formed after focusing? The modelled null works only in the first.
2. Is the clutter one field for the whole acquisition, or new in every block? The cost of a
   calibration error moves by 40 dB between the two.
3. Is "12 nm at level ℓ" a strength, or a height over an extent that halves with the level? The
   clutter-to-signal ratio (2,500 in amplitude in one dimension, 10^7 in two) follows from the
   answer.
4. Is the phase of a source's amplitude known? If it is, positions off axis are 7-15 dB more
   precise than the harness reports.
5. Is the displacement along the line of sight or a vector, and is the lock-in one-sided or
   balanced?
6. Is the null a model or learned from the data (D.1 says "adaptive")? A learned null survives
   speckle (87 dB); the modelled one does not (1.2 dB).
7. What is γ measured on: a spectrum (an RMS ratio) or feature amplitudes?
8. What is an edge in two dimensions, and what is its SNR?

### Derived, not measured

- **Operator nuisance is not projectable.** For a rank-1 K, dK/dx = diag(s)K + K·diag(t) lies in
  the span of the per-element gain directions, so projecting those out removes the position
  information. It enters as an ε_cal-weighted term instead, which is what the appendix says.
- **Residue orthogonality.** A complex-amplitude fit zeroes only Re(conj(Â)⟨dK, r⟩); the full
  |⟨dK, r⟩| measure floors at 1/√(2(MQ − N_c)) ≈ 5.5e-3, while the score reaches 1e-6.
- **The ARFI budget.** ρ_pilot = 20 log10(d_ARFI / 8 nm) + 20 log10(√(rate · T)) reproduces the C.2
  table within about 1 dB (78.6 against 78.8; 92.7 against 93.5) from the 8 nm floor alone.
- **γ from volume scaling.** 0.2-0.4 nm per neuron and about 3.5e4 neurons per mm³ give γ between
  0.125 (coherent) and 0.354 (incoherent): 24.1-15.0 dB per octave by the appendix's formula.

### What the harness still takes on trust

- **Dimensions and depth.** Tissue is one line of scatterers at the focal depth, frozen during an
  acquisition, moving along the line of sight; 2-D exists for centroids and one border, depth for
  one source.
- **The skull.** A per-element screen in the main harness; the wave-solved skull is 2-D, fluid and
  synthetic.
- **Physiology.** The sizes of the cardiac and respiratory motion are assumptions.
- **γ** is unmeasured.
- **Noise.** The noise per block of a real array through a skull is a paper estimate; only public
  recordings without a displacement have been read.

What is planned about each is in [PLAN.md](PLAN.md).

## 13. Appendix: run index

The 64 current runs, by experiment. Each folder `results/<run>/` holds `config.yaml`, `seeds.json`,
`metrics.json`, `env.txt` and per-cell results; superseded runs are listed in
`results/SUPERSEDED.yaml` and in [HISTORY.md](HISTORY.md#superseded-runs).

| experiment | config | run | asterism | reading | section |
| --- | --- | --- | --- | --- | --- |
| E0 | `E0_invariants` | `e8f7a985f119` | 0.5.0 | as written | [ledger](#claim-ledger) |
| E1 | `E1_psf_metrology` | `cda352e0c61c` | 0.3.0 | as written | [§2](#2-resolution-the-two-way-width) |
| E2 | `E2_calibration` | `541c3d382b8b` | 0.4.0 | as written | [§7.1](#71-a-gain-error-binds-through-the-null-not-the-model) |
| E2 | `E2_harmonic` | `5a3011a2256e` | 0.4.0 | as written | [§7.1](#71-a-gain-error-binds-through-the-null-not-the-model) |
| E3 | `E3_depth_vs_snr` | `8fa6cf38e73d` | 0.3.0 | as written | [§3.1](#31-strength-reading-602-db-per-level) |
| E3 | `E3_helmet_2mhz` | `aa098606b3db` | 0.4.0 | as written | [§3.1](#31-strength-reading-602-db-per-level) |
| E3 | `E3_helmet_3mhz` | `4aa5e8d7fe47` | 0.4.0 | as written | [§3.1](#31-strength-reading-602-db-per-level) |
| E3 | `E3_helmet_1mhz_deep` | `8d08d95a56bd` | 0.4.0 | as written | [§3.1](#31-strength-reading-602-db-per-level) |
| E3 | `E3_leak` | `6d409f420a5f` | 0.1.1 | as written | [§7.1](#71-a-gain-error-binds-through-the-null-not-the-model) |
| E3 | `E3_smoke` | `b1f0029142a0`, `8366ee2685c3` | 0.0.1, 0.1.0 | as written | the first, four-seed estimate |
| E3 | `E3_inputs_patch` | `24c83808b268` | 0.5.0 | as written | [§3.3](#33-the-snr-the-ladder-starts-from) |
| E3 | `E3_inputs_helmet_2mhz` | `e48763f5181a` | 0.5.0 | as written | [§3.3](#33-the-snr-the-ladder-starts-from) |
| E3 | `E3_inputs_helmet_3mhz` | `37d53501442f` | 0.5.0 | as written | [§3.3](#33-the-snr-the-ladder-starts-from) |
| E3 | `E3_inputs_helmet_1mhz_deep` | `689edae98740` | 0.5.0 | as written | [§3.3](#33-the-snr-the-ladder-starts-from) |
| E3 | `E3_physical` | `dcdf7e0552b2` | 0.4.0 | as written | [§3.4](#34-discovery-floors-and-γ) |
| E3 | `E3_clutter_coherence` | `de387b429b12` | 0.4.0 | as written | [§5.1](#51-what-the-modelled-null-assumes) |
| E3 | `E3_band_limit` | `25c6f7a1d978` | 0.4.0 | as written | [§5.1](#51-what-the-modelled-null-assumes) |
| E3 | `E3_nonperiodic` | `297e95672e44` | 0.4.0 | as written | [§5.1](#51-what-the-modelled-null-assumes) |
| E3 | `E3_clutter_level` | `6fd1a199693e` | 0.4.0 | as written | [§5.1](#51-what-the-modelled-null-assumes) |
| E3 | `E3_drift` | `b90065e27b73` | 0.4.0 | as written | [§5.1](#51-what-the-modelled-null-assumes) |
| E4 | `E4_gamma_sensitivity` | `3acbc7b85b4d` | 0.5.0 | as written | [§3.4](#34-discovery-floors-and-γ) |
| E5 | `E5_algorithm_variants` | `12584a0bd895` | 0.1.1 | as written | [§4.2](#42-greedy-peel-against-joint-refit) |
| E5 | `E5_mixed` | `d1c4c8a834b6` | 0.4.0 | as written | [§4.2](#42-greedy-peel-against-joint-refit) |
| E5 | `E5_helmet_deep` | `cb0f68686fdd` | 0.1.1 | as written | [§4.2](#42-greedy-peel-against-joint-refit) |
| E5 | `E5_schur` | `919acce1b938` | 0.1.1 | as written | [§4.2](#42-greedy-peel-against-joint-refit) |
| E6 | `E6_false_alarm` | `c2cbebd53dc6` | 0.3.0 | as written | [§4.3](#43-false-alarms-and-separation) |
| E6 | `E6_estimator` | `fc8e156f1f58` | 0.4.0 | as written | [§4.3](#43-false-alarms-and-separation) |
| E7 | `E7_end_to_end` | `3abee1cd90ea` | 0.4.0 | as written | [§4.5](#45-validation-and-decoding) |
| E7 | `E7_bootstrap` | `15591e6e74d3` | 0.4.0 | as written | [§4.5](#45-validation-and-decoding) |
| E8 | `E8_separation_violation` | `97d3e0a73b50` | 0.1.1 | as written | [§4.3](#43-false-alarms-and-separation) |
| E9 | `E9_centroid` | `a1e737b52dcc` | 0.4.0 | as written | [§4.4](#44-one-feature-alone-precision) |
| E9 | `E9_parity` | `6a6170ade804` | 0.4.0 | as written | [§4.4](#44-one-feature-alone-precision) |
| E9 | `E9_eps_floor` | `8845d613625f` | 0.4.0 | as written | [§4.4](#44-one-feature-alone-precision) |
| E9 | `E9_width` | `615aecd4d5b9` | 0.4.0 | as written | [§4.4](#44-one-feature-alone-precision) |
| E10 | `E10_calibrated_ladder` | `4c631052a0a5` | 0.5.1 | as written | [§7.2](#72-the-chain-on-one-acquisition) |
| E11 | `E11_channel_plumbing` | `b82013dc3e46` | 0.4.0 | as written | [§5.2](#52-speckle-breaks-the-modelled-null) |
| E12 | `E12_speckle` | `bcb8581cb3a5` | 0.4.0 | as written | [§5.2](#52-speckle-breaks-the-modelled-null) |
| E13 | `E13_fullwave_screen` | `7e980b49c0fd` | 0.4.0 | as written | [§7.3](#73-one-screen-per-element-through-a-wave-simulated-skull) |
| E14 | `E14_null_cost_2d` | `fccf003cc6cc` | 0.4.0 | as written | [§5.5](#55-the-null-in-two-dimensions) |
| E15 | `E15_tissue_plumbing` | `176733ce46ed` | 0.5.1 | tissue | [§5.4](#54-heartbeat-and-breathing) |
| E16 | `E16_learned_null` | `c0b78fa63e22` | 0.5.0 | tissue | [§5.3](#53-a-null-learned-from-the-recording) |
| E16 | `E16_empty` | `305f004a8bee` | 0.5.0 | tissue | [§5.3](#53-a-null-learned-from-the-recording) |
| E16 | `E16_learning_curve` | `4db80fe8efee` | 0.5.0 | tissue | [§5.3](#53-a-null-learned-from-the-recording) |
| E16 | `E16_fallback` | `b38680d92ed4` | 0.5.1 | tissue | [§5.3](#53-a-null-learned-from-the-recording) |
| E16 | `E16_fallback_empty` | `91ce88a45275` | 0.5.1 | tissue | [§5.3](#53-a-null-learned-from-the-recording) |
| E17 | `E17_tissue_feature` | `eb705fcc4f5d` | 0.5.0 | tissue | [§6](#6-a-feature-in-tissue) |
| E18 | `E18_tissue_ladder` | `10aa589f2aac` | 0.5.0 | tissue | [§3.2](#32-tissue-reading-86-db-per-level-on-speckle) |
| E19 | `E19_time_axis` | `072107eabc9d` | 0.5.1 | tissue | [§5.4](#54-heartbeat-and-breathing) |
| E20 | `E20_skull_model_order` | `1ce79de810a0` | 0.5.1 | as written | [§7.4](#74-how-many-unknowns-a-skull-needs) |
| E21 | `E21_mismatch_cost` | `5355e708e501` | 0.5.1 | tissue | [§8](#8-hardware-tolerances) |
| E22 | `E22_fullwave_estimator` | `48e98b9df8b8` | 0.5.1 | tissue | [§7.4](#74-how-many-unknowns-a-skull-needs) |
| E23 | `E23_field_calibration` | `3e8dfbdc960a` | 0.5.1 | tissue | [§7.4](#74-how-many-unknowns-a-skull-needs) |
| E24 | `E24_tolerances` | `4435919126f0` | 0.5.1 | tissue | [§8](#8-hardware-tolerances) |
| E25 | `E25_depth` | `5b9e84762b3a` | 0.5.1 | as written | [§9.1](#91-a-source-off-the-focal-plane) |
| E26 | `E26_border_precision` | `626afbd1cf5e` | 0.5.1 | tissue | [§9.2](#92-one-side-of-a-region-in-two-dimensions) |
| E30 | `E30_rehearsal_open` | `274c3e81863e` | 0.5.1 | tissue | [§11](#11-the-blind-rehearsal) |
| E36 | `E36_rehearsal_sealed` | `8bfaf5be81a3` | 0.5.1 | tissue | [§11](#11-the-blind-rehearsal) |
| S0 | `S0_scorecard` | `aa9635e8b79e`, `bf82f880ce22`, `98ff90dca805`, `b6daabf621d4`, `bd2ef847ce27`, `80b0ee68534b` | 0.2.0-0.5.1 | as written | [§4.2](#42-greedy-peel-against-joint-refit) |

E31-E35 (public recordings) have development runs only (`daf666944792`, `7013fa2203cb`,
`fac5eac7e81e`, `a204a1f06a7d`, `8ca211698811`, not in `results/`); the commands for the official
runs are in [studies/public_recordings.md](studies/public_recordings.md#the-official-runs).
