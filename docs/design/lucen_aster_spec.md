# Lucen ASTER — Repository Design and Simulation Specification

**Status:** design document, pre-implementation

**Scope:** a falsification harness for the Asterism recursive $`p = 1`$ estimator and the Aster
claim structure in Appendix C

**Companion spec:** `ASTER_Appendix_C.pdf` §C.3–C.4, §D.2, §E.3–E.8

## In plain terms

Aster's appendix claims that its estimator, Asterism, can map detail finer than the smallest spot
the ultrasound resolves directly, by peeling features out of the data one level at a time, each
level finer and weaker than the one before. This specification, written before any code, lays out
how Lucen ASTER tests that claim in simulation, where the true scene is known: the simulated
physics, the estimator, a ladder of experiments with explicit pass conditions, and the checks that
stop a plausible-looking wrong number from getting through.

The appendix's finest-detail figures all rest on one formula: with the contrast between levels the
appendix assumes, each extra level of detail costs 12.04 dB of signal-to-noise ratio, and every
such figure, from 41 µm at the patch to 4.1 µm at the 3 MHz helmet, is that one rate re-evaluated.
The harness is therefore built to measure whether the rate is real, not to reproduce those figures,
and it reports precision and depth rather than a single "resolution". Even a measured rate settles
only how many levels can be found: the step that turns levels into micrometres is an assumption
taken from the appendix, so any floor quoted from these runs still rests on it.

---

## 0. What this repository is for, and what it is not for

The purpose is to measure, under controlled synthetic conditions, the behaviour of the Asterism
recursion (the [peel](../GLOSSARY.md#peel-greedy-peel): find the strongest feature, fit it, subtract
it, repeat) — and in particular to test the single equation on which every
[discovery-floor](../GLOSSARY.md#discovery-floor) number in the appendix rests:

```math
\begin{aligned}
\ell_{\max} &= \frac{\ln \rho}{(2p-1)\ln 2 + \ln(1/\gamma)} \qquad (p = 1) \\
R_p &= \max\!\left(\frac{w}{2^{\ell_{\max}}},\, L_{\mathrm{indep}}\right)
\end{aligned}
```

Here $`\rho`$ is the [aggregate SNR](../GLOSSARY.md#signal-to-noise-ratio-snr-and-aggregate-snr-ρ),
$`\gamma`$ the [contrast decay per level](../GLOSSARY.md#contrast-decay-per-level-γ),
$`\ell_{\max}`$ the predicted peeling depth, $`w`$ the
[two-way width](../GLOSSARY.md#two-way-width-w-resolution-cell) of the point response, $`R_p`$ the
discovery floor and $`L_{\mathrm{indep}}`$ the size below which brain activity is no longer
independent.

At $`\gamma = 0.5`$ this is exactly **12.04 dB of aggregate SNR per octave of peeling depth**, the
[octave rate](../GLOSSARY.md#octave-rate-db-per-level): the extra SNR each further level costs.
Every quoted floor — 41 µm at the [patch](../GLOSSARY.md#operating-point), 6.2 µm at 2 MHz helmet,
4.1 µm at 3 MHz, 11.7 µm at 1 MHz — is that one rate re-evaluated. The repository exists to find
out whether the rate is real, not to reproduce the numbers.

Three things this repository must **not** do.

It must not tune parameters until a target number appears. If the measured transition is 27 µm or
90 µm, that is the result. Every experiment writes its
[configuration hash](../GLOSSARY.md#run-configuration-and-hash) and
[seed](../GLOSSARY.md#seed-and-cell) alongside its output so that a tuned run is visibly a tuned
run.

It must not test two-source separation below the
[PSF](../GLOSSARY.md#point-spread-function-and-sidelobes) (point-spread function). The design rule
of §C.3 explicitly forbids requiring the instrument to separate two simultaneous coherent sources,
so a sweep that slides a weak source toward a strong one is measuring a capability Aster has
renounced. Scene generators enforce a minimum-separation invariant and the test suite asserts it.

It must not conflate instrument precision with biological resolution. Nothing in this repository outputs a number called "resolution". It outputs boundary precision, centroid precision, and recursion discovery depth, as separate quantities, and the biological cap is applied only in the reporting layer where it is visibly a separate input.

---

## 1. Repository tree

The layout the design called for; the comment on each line says what the file holds.

```text
lucen-aster/
├── README.md                          # 20-line orientation + how to reproduce every figure
├── pyproject.toml                     # pinned deps, package metadata
├── LICENSE
├── CITATION.cff
│
├── src/asterism/
│   ├── __init__.py
│   ├── units.py                       # pint registry; all public APIs take/return quantities
│   ├── constants.py                   # c, tissue params, ISPTA cap, clutter band limit k_c
│   │
│   ├── geometry/
│   │   ├── array.py                   # aperture layouts: filled, random-sparse, optimised-sparse, helmet shell
│   │   ├── na.py                      # NA ↔ aperture ↔ focal depth conversions, non-paraxial
│   │   └── isoplanatic.py             # patch tiling; per-patch operator support
│   │
│   ├── forward/
│   │   ├── steering.py                # element → point steering vectors, exact path length
│   │   ├── psf.py                     # measured PSF: FWHM, sidelobe floor, k-support
│   │   ├── operator.py                # K(θ): rank-1 Tx–Rx model matrices for p=1 primitives
│   │   ├── primitives.py              # centroid, boundary/edge, extended-blob primitives
│   │   ├── skull.py                   # phase screen + gain, spatially varying, isoplanatic patches
│   │   ├── clutter.py                 # band-limited physiological field, k ≤ k_c
│   │   ├── motion.py                  # intra-acquisition drift, non-rigid deformation 0.7–7 µm
│   │   └── noise.py                   # complex sensor noise; thermal floor from element count
│   │
│   ├── calibration/
│   │   ├── arfi.py                    # pilot injection model: d_ARFI, rate, ISPTA budget
│   │   ├── solve.py                   # operator + drift estimation from pilots
│   │   └── residual.py                # ε_cal model; per-patch residue accounting
│   │
│   ├── estimator/
│   │   ├── whiten.py                  # clutter-subspace nulling; projection applied to data AND model
│   │   ├── detect.py                  # normalised matched filter, evidence map, gate z_gate
│   │   ├── fit.py                      # profile likelihood, p=1, nuisance projection Π⊥
│   │   ├── split_guard.py             # one-broadened-source vs two-source rejection test
│   │   ├── refit.py                   # joint re-estimation of accepted features  ← AMENDMENT
│   │   ├── peel.py                    # Algorithm 1 driver
│   │   └── decode.py                  # fixed-basis live decoder ŝ = (ΦᴴR⁻¹Φ)⁻¹ΦᴴR⁻¹y
│   │
│   ├── validate/
│   │   ├── heldout.py                 # predict held-out physical channels
│   │   ├── bootstrap.py               # null-calibrated bootstrap
│   │   ├── remount.py                 # re-randomised skull/pose, same scene
│   │   └── falsealarm.py              # K = 0 scenes; false-feature rate
│   │
│   ├── metrics/
│   │   ├── depth.py                   # ℓ_realised: consecutive correct peels
│   │   ├── precision.py               # centroid and boundary σ vs CRB
│   │   ├── crb.py                     # Cramér–Rao bounds for p=1 centroid and edge
│   │   └── discovery.py               # discovery probability curves, 50% transition + CI
│   │
│   └── report/
│       ├── tables.py                  # regenerate every appendix table from measured data
│       ├── figures.py                 # publication figures, one function per figure
│       └── claims.py                  # claim ledger: each claim → supporting run hash or "unsupported"
│
├── configs/
│   ├── base.yaml                      # defaults; every other config is a diff against this
│   ├── patch_2mhz_na030.yaml          # Appendix C operating point
│   ├── helmet_2mhz_na085.yaml         # Appendix D operating point
│   ├── helmet_3mhz_na085.yaml
│   ├── helmet_1mhz_na090_deep.yaml
│   └── experiments/
│       ├── E0_invariants.yaml
│       ├── E1_psf_metrology.yaml
│       ├── E2_calibration.yaml
│       ├── E3_depth_vs_snr.yaml
│       ├── E4_gamma_sensitivity.yaml
│       ├── E5_algorithm_variants.yaml
│       ├── E6_false_alarm.yaml
│       └── E7_end_to_end.yaml
│
├── experiments/
│   ├── run.py                         # single entry point: run.py configs/experiments/E3...yaml
│   ├── sweep.py                       # parallel driver, checkpointed, resumable
│   └── registry.py                    # config hash → output dir; refuses silent overwrite
│
├── tests/
│   ├── test_invariants.py             # §6 below — the non-negotiable assertions
│   ├── test_units.py
│   ├── test_rank1_annihilation.py     # §E.7: rank-1 to 1e-16 through a phase screen
│   ├── test_projection_consistency.py # data and model nulled identically
│   ├── test_crb.py                    # estimator reaches CRB in the noise-limited regime
│   ├── test_scene_separation.py       # no p=2 configuration is ever generated
│   └── test_reproducibility.py        # same seed + config → bitwise-identical output
│
├── notebooks/
│   ├── 01_psf_and_geometry.ipynb
│   ├── 02_one_peel_anatomy.ipynb      # the single clearest explanatory artefact
│   └── 03_depth_law.ipynb
│
├── data/
│   ├── external/                      # Lefebvre / Blodgett maps (git-lfs or fetch script)
│   └── derived/gamma_estimate.json    # measured contrast decay — the key external input
│
└── results/
    └── <config-hash>/                 # config.yaml, seeds.json, raw.npz, metrics.json, figures/, env.txt
```

---

## 2. The forward model

### 2.1 Coordinates

Work in **raw Tx–Rx matrix coordinates** throughout: the
[transmit-receive matrix](../GLOSSARY.md#transmit-receive-matrix) as recorded, one complex number
per pair of transmitting and receiving elements. This is not a convenience; §E.7 is the reason the
calibration burden is tractable, and a pipeline that beamforms first (combines the channels into a
focused image before anything else) discards the property it depends on. A single point source at
position $`\mathbf{r}`$ produces

```math
Y(\mathbf{r}) = A \cdot a_{\mathrm{tx}}(\mathbf{r})\, a_{\mathrm{rx}}(\mathbf{r})^{\mathsf{T}}
\qquad \text{rank 1, exactly}
```

and remains rank-1 to about $`10^{-16}`$ through arbitrary element gain and phase (rank 1 means the
whole matrix is one transmit pattern times one receive pattern).
`tests/test_rank1_annihilation.py` asserts this every run; if it ever fails, the geometry or the
[screen model](../GLOSSARY.md#skull-screen-per-element-gain) is wrong, not the theory.

### 2.2 Steering and PSF

Steering vectors (each element's response to a given point) use exact path length,
$`r_m = \lVert x_m - \mathbf{r} \rVert`$, with obliquity weighting (a factor for the angle at which
the element sees the point) — **not** a paraxial phase ramp. This matters: at
[NA](../GLOSSARY.md#numerical-aperture-na) 0.85 the
[paraxial expression](../GLOSSARY.md#paraxial-formula) $`w = 0.51\lambda/(2\,\mathrm{NA})`$, with
$`\lambda`$ the [wavelength](../GLOSSARY.md#frequency-and-wavelength), gives 231 µm while the
non-paraxial two-way response measures roughly 380 µm. Every configuration must therefore report a
**measured** $`w_{\mathrm{2way}}`$ from `forward/psf.py`, and the reporting layer must use the
measured value, never the formula. The formula stays in the code only as a cross-check with a
recorded discrepancy.

`psf.py` also reports the **sidelobe floor** (the level of the weaker side peaks around the central
spot) beyond $`3w`$. For a 128-element random sparse aperture this lands near −12 dB, and §5
explains why that number turns out to govern peel depth more tightly than SNR does.

### 2.3 Scene primitives

Three generators of [primitives](../GLOSSARY.md#feature-primitive) (the kinds of feature the
estimator reports), all $`p = 1`$:

- **centroid** — isolated point-like source, the workhorse

- **boundary** — edge
  $`p(x) = A \cdot \operatorname{erf}\big((x - x_0)/(\sqrt{2}\,\sigma)\big) + B`$, which is where
  the parity argument of §C.3.1 lives and where the 0.32 µm / 10.8 nm precision claims should be
  tested

- **extended blob** — finite-width structure, used to exercise the split guard (the step of §4.1
  that rejects a fit if one broadened source beats two)

Scenes are parameterised by a **[level ladder](../GLOSSARY.md#ladder-level-and-depth)**: level
$`\ell`$ has amplitude $`\gamma^{\ell}`$. Positions are drawn with an enforced minimum separation of
$`6 \cdot w_{\mathrm{measured}}`$. The separation invariant is a hard assertion, not a configuration
option.

### 2.4 Skull, clutter, motion, noise

The phase screen is per-element uniform phase plus log-normal gain, spatially varying across
isoplanatic patches (regions within which one correction holds for every target) so that a single
global correction cannot succeed. Patch count defaults to 100, per §C.2.

[Physiological clutter](../GLOSSARY.md#clutter) must be generated as a **smooth field band-limited
to $`k_c \le 0.18`$ cycles/mm**, not as broadband [speckle](../GLOSSARY.md#speckle). This is the
property the whole [nulling](../GLOSSARY.md#clutter-null) argument depends on: clutter occupies a
low-dimensional subspace while the signal reaches $`k_{\max} = 2\mathrm{NA}/\lambda`$, and §D.1's
"nulling costs 0.03 dB" is a statement about the ratio of those mode counts. Generating clutter as
random [scatterers](../GLOSSARY.md#scatterer) gives it full spectral support and makes nulling
impossible, which is a modelling error that looks like a physics result.

Motion is modelled separately as intra-acquisition drift (irrelevant to $`p = 1`$ by §E.8 floor 2,
so this is a check that the claim holds) and non-rigid deformation at 0.7–7 µm.

Sensor noise is complex Gaussian with per-entry $`\sigma`$ derived from element count and
integration time, not set by fiat.

### 2.5 SNR definition — read this before writing any code

$`\rho_{\mathrm{agg}}`$ in the appendix is a **post-integration matched-filter output SNR** (the SNR
once the whole acquisition is averaged and the data are correlated with the pattern the feature is
expected to make), not a Frobenius-norm ratio of the raw Tx–Rx matrix (a ratio of matrix norms, each
the root-sum-square of all the entries). The two differ by roughly the square root of the number of
matrix entries, which is 42 dB at $`128\times128`$. Fixing $`\sigma`$ so that

```math
\lvert \langle u_0, Y_{\mathrm{signal}} \rangle \rvert / \sigma = \rho_{\mathrm{agg}}
\qquad \text{with } u_0 \text{ the unit-norm nulled model at level 0}
```

is the definition every experiment uses, and `configs/base.yaml` documents it in a comment that must
not be deleted. In practice, confusing the two definitions would put every SNR off by about 42 dB
for a 128-element array.

---

## 3. Calibration

`calibration/arfi.py` implements the
[pilot](../GLOSSARY.md#calibration-pilots-and-the-calibration-error) loop of §C.2 (known
displacements made on purpose by pushing the tissue with focused ultrasound, ARFI) under the
intensity cap (the safety limit on ultrasound intensity), so that $`d_{\mathrm{ARFI}} \cdot R`$ is
conserved and the $`\sqrt{T/R}`$ preference for fewer, larger pushes emerges from the model rather
than being asserted. Default design point: 10 µs pushes at ~70/s, 330 nm displacement, distributed
over the patch tiling.

`calibration/solve.py` estimates the per-element complex gain per patch from the pilots.
`residual.py` exposes the calibration error $`\varepsilon_{\mathrm{cal}}`$ as a controllable
relative error so that the §C.3.3 requirement ($`1.9\times10^{-3}`$ at $`p = 1`$ versus
$`1.0\times10^{-5}`$ at $`p = 2`$) can be tested as a dependency rather than trusted as a
derivation. Preliminary evidence suggests $`\varepsilon_{\mathrm{cal}}`$ is not the binding term at
the depths of interest; the experiment that establishes this is E2.

---

## 4. The estimator

### 4.1 Algorithm 1, as specified

```text
whiten (null clutter subspace)
  → detect strongest isolated feature
  → fit p=1 by profile likelihood, projecting out amplitude, width, operator nuisance
  → split guard: reject if one broadened source beats two
  → subtract
  → repeat until below gate or ℓ_max
```

In words: remove the clutter's patterns from the data, then find the strongest feature, fit it,
apply the split guard, subtract it, and repeat until what is left no longer clears the
[gate](../GLOSSARY.md#evidence-map-and-gate) or the depth reaches $`\ell_{\max}`$.

### 4.2 Two implementation contracts that are easy to get wrong

**Projection consistency.** If the clutter subspace is nulled out of the data, the model matrix that gets subtracted must be nulled identically. Subtracting an un-nulled model leaves roughly 8% of each source's energy behind — at 66 dB that residue sits 164× above the noise floor and masquerades as a discovery limit. `tests/test_projection_consistency.py` asserts that a single-source peel at high SNR leaves a residual within a small factor of the noise norm.

**Residue orthogonality.** After a correct $`p = 1`$ fit the residual must be orthogonal to both the
model and its position derivative. A test asserts this; a failure means the position search found a
local maximum rather than the maximum-likelihood (ML) point.

### 4.3 The re-fit amendment

Algorithm 1 as written never revisits an accepted feature. Every fit is therefore
[biased](../GLOSSARY.md#bias) by the sidelobes of every primitive not yet peeled, and that bias is
left in the residual. The observed failure mode at high SNR is that the strongest remaining feature
is the **residue of an already-peeled stronger primitive**, re-detected a few microns from its true
position at tens of $`\sigma`$ while the noise floor sits at $`1\sigma`$. This is a bias ceiling,
not a noise ceiling, and it caps depth well below the SNR-limited ideal. In practice this means the
greedy algorithm, as the appendix specifies it, finds fewer levels than the SNR allows.

`estimator/refit.py` adds one step after each acceptance, a
[joint refit](../GLOSSARY.md#joint-refit): re-estimate all accepted amplitudes jointly by linear
least squares against the original data, then re-refine each position with the others projected
out. Early indications are that this recovers most of the gap ($`\gamma = 0.5`$ at 72 dB:
$`7 \to 9`$ against an ideal of 10). The amendment is implemented as a **switch**, defaulting to
off, so that E5 can report both branches and the appendix can be corrected with evidence rather
than by assertion.

---

## 5. The experiment ladder

Each experiment has an explicit pass condition, and a failed pass is a result to be published internally, not a bug to be fixed.

| ID | Question | Primary output | Pass condition |
| --- | --- | --- | --- |
| **E0** | Do the invariants hold? | assertion report | all of §6 pass |
| **E1** | What is the actual PSF? | measured $`w`$, sidelobe floor, $`k`$-support per config | measured $`w`$ reported for all four operating points; paraxial discrepancy quantified |
| **E2** | Does the ARFI loop remove the non-averaging residue? | aggregate SNR vs integration time, with and without pilot | $`\sqrt{N}`$ scaling restored, or the deviation quantified |
| **E3** | How does peel depth scale with SNR? | $`\ell_{\mathrm{realised}}`$ vs $`\rho_{\mathrm{agg}}`$, $`\ge 24`$ seeds per cell | dB-per-level fitted with CI, compared against 12.04 dB |
| **E4** | How sensitive is everything to $`\gamma`$? | $`\ell_{\max}`$ and implied $`R_p`$ across $`\gamma \in [0.2, 0.8]`$ | sensitivity curve published alongside every discovery-floor claim |
| **E5** | Is the ceiling algorithmic or physical? | greedy vs re-fit vs oracle-position bound | gap to oracle attributed to a named cause |
| **E6** | What is the [false-feature](../GLOSSARY.md#false-feature) rate? | features found on $`K = 0`$ scenes (scenes with no features) vs gate | measured rate at the operating gate |
| **E7** | Does the full chain hold together? | map $`\to`$ validate $`\to`$ decode, with [remount](../GLOSSARY.md#validation-held-out-bootstrap-remount) | decoder accuracy on held-out remounts |

**E3 is the centre of gravity.** Its measured quantity is $`\ell_{\mathrm{realised}}`$, defined as
the number of consecutive correctly-localised peels before the first miss, with "correct" meaning
within $`w/10`$ of a ground-truth position not already claimed. Sweep $`\rho_{\mathrm{agg}}`$ from
24 to 84 dB in 6 dB steps, $`\gamma`$ over $`\{0.35, 0.5, 0.7\}`$, $`\varepsilon_{\mathrm{cal}}`$
over $`\{0, 1.9\times10^{-3}, 10^{-2}\}`$, with at least 24 seeds per cell. Report mean, SD, and the
fitted dB-per-level with confidence intervals.

**E4 is the one that should change the appendix.** $`\gamma`$ is currently an assumption, and §C.7
already names contrast decay per recursion level as the highest-value zero-cost measurement.
`data/derived/gamma_estimate.json` is the slot for the value extracted from the deposited
Lefebvre/Blodgett spatial power spectra; until it is filled, every discovery-floor figure in
`report/claims.py` must be emitted with an explicit $`\gamma`$ dependence attached. In practice,
until $`\gamma`$ is measured, no discovery floor from the harness can be quoted as a single number.

---

## 6. Invariants the test suite enforces

These exist because each one, when violated, produces a plausible-looking number that is wrong.

1. **Rank-1 annihilation** — a single point source is rank-1 to $`\le 10^{-15}`$ through an
   arbitrary phase screen with arbitrary element gains.

2. **Scene separation** — no generated scene contains two primitives closer than
   $`6 \cdot w_{\mathrm{measured}}`$.

3. **Projection consistency** — data and subtracted model are nulled by the same operator.

4. **Residue orthogonality** — post-fit residual $`\perp`$ model and
   $`\perp \partial\,\mathrm{model}/\partial x`$ (orthogonal to the model and to its position
   derivative).

5. **CRB attainment** — in the noise-limited, single-source regime the centroid estimator reaches
   the [Cramér–Rao bound](../GLOSSARY.md#cramér-rao-bound-crb) within 10%.

6. **SNR definition** — the measured matched-filter output SNR of the level-0 primitive equals the
   configured $`\rho_{\mathrm{agg}}`$ within 0.2 dB.

7. **Clutter band limit** — the generated clutter field's power above $`k_c`$ is below −40 dB.

8. **Units** — every public function signature carries pint units (pint is a Python library for
   physical units); a bare float at an interface is a test failure. (The prototype lost an afternoon
   to a sound speed entered in µm/s that was wrong by $`10^3`$, which silently produced a 0.2 µm PSF
   and a superficially sensible-looking peel.)

9. **Determinism** — identical config plus seed reproduces bitwise-identical `raw.npz`.

10. **No tuning path** — `results/<hash>/` is write-once; `registry.py` refuses to overwrite an existing hash.

---

## 7. Configuration, provenance, and output

Every run is fully specified by a YAML config, and the config hash is the results directory name. Each results directory contains the resolved config, the seed list, raw arrays, computed metrics, figures, and an environment dump including package versions and commit SHA. `report/tables.py` regenerates every table in the appendix from these directories, so a table that cannot be regenerated is visibly a table with no run behind it.

`report/claims.py` maintains a **[claim ledger](../GLOSSARY.md#claim-ledger-and-verdicts)**: each
quantitative claim in Appendix C and D is a row, and each row resolves to either a run hash or the
string `unsupported`. This is the artefact that keeps the distinction the project cares about —
specification-derived prediction versus measured result — mechanically enforced rather than
remembered.

---

## 8. Build order

1. `units`, `constants`, `geometry`, `forward/steering`, `forward/psf`, plus E0 and E1. Nothing downstream is trustworthy until the PSF is measured rather than assumed.

2. `forward/clutter`, `forward/skull`, `forward/noise`, `estimator/whiten`, `estimator/detect`, `estimator/fit` — enough to run a single correct peel, with the §6 invariants passing. Notebook 02 is written here and is the main explanatory artefact for anyone new to the method.

3. `estimator/peel`, `metrics/depth`, E3. This is the first result that can falsify anything.

4. `calibration/*` and E2; `estimator/refit`, `split_guard`, and E5.

5. `validate/*`, `estimator/decode`, E6 and E7.

6. `report/*` and the claim ledger.

Steps 1–3 are the minimum that makes the repository worth existing. Everything after step 3 is elaboration on a harness whose core question is already being answered.

---

## 9. Known limitations to state in the README

The harness is lateral-1D in its first form; the extension to 2D lateral plus depth changes clutter
mode counts and should be treated as a separate milestone rather than a parameter. Clutter nulling
assumes exact knowledge of the band limit, though not of the realisation. The mapping from peel
depth to spatial scale, $`R_p = w/2^{\ell}`$, is **not tested by this harness at all** — E3
measures the dynamic-range half of the octave law, and the conversion of dynamic range into spatial
scale remains an assumption inherited from the appendix. Anyone quoting a discovery floor from these
runs is quoting a number that passed through that untested step.
