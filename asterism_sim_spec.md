# `asterism-sim` — Repository Design and Simulation Specification

**Status:** design document, pre-implementation
**Scope:** a falsification harness for the Asterism recursive p=1 estimator and the Aster claim structure in Appendix C
**Companion spec:** `ASTER_Appendix_C.pdf` §C.3–C.4, §D.2, §E.3–E.8

---

## 0. What this repository is for, and what it is not for

The purpose is to measure, under controlled synthetic conditions, the behaviour of the Asterism recursion — and in particular to test the single equation on which every discovery-floor number in the appendix rests:

```
ℓ_max = ln ρ / [ (2p−1) ln 2 + ln(1/γ) ]          (p = 1)
R_p   = max( w / 2^ℓ_max , L_indep )
```

At γ = 0.5 this is exactly **12.04 dB of aggregate SNR per octave of peeling depth**. Every quoted floor — 41 µm at the patch, 6.2 µm at 2 MHz helmet, 4.1 µm at 3 MHz, 11.7 µm at 1 MHz — is that one rate re-evaluated. The repository exists to find out whether the rate is real, not to reproduce the numbers.

Three things this repository must **not** do.

It must not tune parameters until a target number appears. If the measured transition is 27 µm or 90 µm, that is the result. Every experiment writes its configuration hash and seed alongside its output so that a tuned run is visibly a tuned run.

It must not test two-source separation below the PSF. The design rule of §C.3 explicitly forbids requiring the instrument to separate two simultaneous coherent sources, so a sweep that slides a weak source toward a strong one is measuring a capability Aster has renounced. Scene generators enforce a minimum-separation invariant and the test suite asserts it.

It must not conflate instrument precision with biological resolution. Nothing in this repository outputs a number called "resolution". It outputs boundary precision, centroid precision, and recursion discovery depth, as separate quantities, and the biological cap is applied only in the reporting layer where it is visibly a separate input.

---

## 1. Repository tree

```
asterism-sim/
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

Work in **raw Tx–Rx matrix coordinates** throughout. This is not a convenience; §E.7 is the reason the calibration burden is tractable, and a pipeline that beamforms first discards the property it depends on. A single point source at position **r** produces

```
Y(r) = A · a_tx(r) a_rx(r)ᵀ           rank 1, exactly
```

and remains rank-1 to ~1e-16 through arbitrary element gain and phase. `tests/test_rank1_annihilation.py` asserts this every run; if it ever fails, the geometry or the screen model is wrong, not the theory.

### 2.2 Steering and PSF

Steering vectors use exact path length, `r_m = ‖x_m − r‖`, with obliquity weighting — **not** a paraxial phase ramp. This matters: at NA 0.85 the paraxial expression `w = 0.51λ/2NA` gives 231 µm while the non-paraxial two-way response measures roughly 380 µm. Every configuration must therefore report a **measured** `w_2way` from `forward/psf.py`, and the reporting layer must use the measured value, never the formula. The formula stays in the code only as a cross-check with a recorded discrepancy.

`psf.py` also reports the **sidelobe floor** beyond 3w. For a 128-element random sparse aperture this lands near −12 dB, and §5 explains why that number turns out to govern peel depth more tightly than SNR does.

### 2.3 Scene primitives

Three generators, all p=1:

- **centroid** — isolated point-like source, the workhorse
- **boundary** — edge `p(x) = A·erf((x−x₀)/√2σ) + B`, which is where the parity argument of §C.3.1 lives and where the 0.32 µm / 10.8 nm precision claims should be tested
- **extended blob** — finite-width structure, used to exercise the split guard

Scenes are parameterised by a **level ladder**: level ℓ has amplitude γ^ℓ. Positions are drawn with an enforced minimum separation of 6·w_measured. The separation invariant is a hard assertion, not a configuration option.

### 2.4 Skull, clutter, motion, noise

The phase screen is per-element uniform phase plus log-normal gain, spatially varying across isoplanatic patches so that a single global correction cannot succeed. Patch count defaults to 100, per §C.2.

Physiological clutter must be generated as a **smooth field band-limited to k_c ≤ 0.18 cycles/mm**, not as broadband speckle. This is the property the whole nulling argument depends on: clutter occupies a low-dimensional subspace while the signal reaches k_max = 2NA/λ, and §D.1's "nulling costs 0.03 dB" is a statement about the ratio of those mode counts. Generating clutter as random scatterers gives it full spectral support and makes nulling impossible, which is a modelling error that looks like a physics result.

Motion is modelled separately as intra-acquisition drift (irrelevant to p=1 by §E.8 floor 2, so this is a check that the claim holds) and non-rigid deformation at 0.7–7 µm.

Sensor noise is complex Gaussian with per-entry σ derived from element count and integration time, not set by fiat.

### 2.5 SNR definition — read this before writing any code

`ρ_agg` in the appendix is a **post-integration matched-filter output SNR**, not a Frobenius-norm ratio of the raw Tx–Rx matrix. The two differ by roughly the square root of the number of matrix entries, which is 42 dB at 128×128. Fixing σ so that

```
|⟨u₀ , Y_signal⟩| / σ  =  ρ_agg          with u₀ the unit-norm nulled model at level 0
```

is the definition every experiment uses, and `configs/base.yaml` documents it in a comment that must not be deleted.

---

## 3. Calibration

`calibration/arfi.py` implements the pilot loop of §C.2 under the intensity cap, so that `d_ARFI · R` is conserved and the `√(T/R)` preference for fewer, larger pushes emerges from the model rather than being asserted. Default design point: 10 µs pushes at ~70/s, 330 nm displacement, distributed over the patch tiling.

`calibration/solve.py` estimates the per-element complex gain per patch from the pilots. `residual.py` exposes `ε_cal` as a controllable relative error so that the §C.3.3 requirement (1.9 × 10⁻³ at p = 1 versus 1.0 × 10⁻⁵ at p = 2) can be tested as a dependency rather than trusted as a derivation. Preliminary evidence suggests ε_cal is not the binding term at the depths of interest; the experiment that establishes this is E2.

---

## 4. The estimator

### 4.1 Algorithm 1, as specified

```
whiten (null clutter subspace)
  → detect strongest isolated feature
  → fit p=1 by profile likelihood, projecting out amplitude, width, operator nuisance
  → split guard: reject if one broadened source beats two
  → subtract
  → repeat until below gate or ℓ_max
```

### 4.2 Two implementation contracts that are easy to get wrong

**Projection consistency.** If the clutter subspace is nulled out of the data, the model matrix that gets subtracted must be nulled identically. Subtracting an un-nulled model leaves roughly 8% of each source's energy behind — at 66 dB that residue sits 164× above the noise floor and masquerades as a discovery limit. `tests/test_projection_consistency.py` asserts that a single-source peel at high SNR leaves a residual within a small factor of the noise norm.

**Residue orthogonality.** After a correct p=1 fit the residual must be orthogonal to both the model and its position derivative. A test asserts this; a failure means the position search found a local maximum rather than the ML point.

### 4.3 The re-fit amendment

Algorithm 1 as written never revisits an accepted feature. Every fit is therefore biased by the sidelobes of every primitive not yet peeled, and that bias is left in the residual. The observed failure mode at high SNR is that the strongest remaining feature is the **residue of an already-peeled stronger primitive**, re-detected a few microns from its true position at tens of σ while the noise floor sits at 1σ. This is a bias ceiling, not a noise ceiling, and it caps depth well below the SNR-limited ideal.

`estimator/refit.py` adds one step after each acceptance: re-estimate all accepted amplitudes jointly by linear least squares against the original data, then re-refine each position with the others projected out. Early indications are that this recovers most of the gap (γ=0.5 at 72 dB: 7 → 9 against an ideal of 10). The amendment is implemented as a **switch**, defaulting to off, so that E5 can report both branches and the appendix can be corrected with evidence rather than by assertion.

---

## 5. The experiment ladder

Each experiment has an explicit pass condition, and a failed pass is a result to be published internally, not a bug to be fixed.

| ID | Question | Primary output | Pass condition |
|---|---|---|---|
| **E0** | Do the invariants hold? | assertion report | all of §6 pass |
| **E1** | What is the actual PSF? | measured w, sidelobe floor, k-support per config | measured w reported for all four operating points; paraxial discrepancy quantified |
| **E2** | Does the ARFI loop remove the non-averaging residue? | aggregate SNR vs integration time, with and without pilot | √N scaling restored, or the deviation quantified |
| **E3** | How does peel depth scale with SNR? | ℓ_realised vs ρ_agg, ≥ 24 seeds per cell | dB-per-level fitted with CI, compared against 12.04 dB |
| **E4** | How sensitive is everything to γ? | ℓ_max and implied R_p across γ ∈ [0.2, 0.8] | sensitivity curve published alongside every discovery-floor claim |
| **E5** | Is the ceiling algorithmic or physical? | greedy vs re-fit vs oracle-position bound | gap to oracle attributed to a named cause |
| **E6** | What is the false-feature rate? | features found on K = 0 scenes vs gate | measured rate at the operating gate |
| **E7** | Does the full chain hold together? | map → validate → decode, with remount | decoder accuracy on held-out remounts |

**E3 is the centre of gravity.** Its measured quantity is ℓ_realised, defined as the number of consecutive correctly-localised peels before the first miss, with "correct" meaning within w/10 of a ground-truth position not already claimed. Sweep ρ_agg from 24 to 84 dB in 6 dB steps, γ over {0.35, 0.5, 0.7}, ε_cal over {0, 1.9e-3, 1e-2}, with at least 24 seeds per cell. Report mean, SD, and the fitted dB-per-level with confidence intervals.

**E4 is the one that should change the appendix.** γ is currently an assumption, and §C.7 already names contrast decay per recursion level as the highest-value zero-cost measurement. `data/derived/gamma_estimate.json` is the slot for the value extracted from the deposited Lefebvre/Blodgett spatial power spectra; until it is filled, every discovery-floor figure in `report/claims.py` must be emitted with an explicit γ dependence attached.

---

## 6. Invariants the test suite enforces

These exist because each one, when violated, produces a plausible-looking number that is wrong.

1. **Rank-1 annihilation** — a single point source is rank-1 to ≤ 1e-15 through an arbitrary phase screen with arbitrary element gains.
2. **Scene separation** — no generated scene contains two primitives closer than 6·w_measured.
3. **Projection consistency** — data and subtracted model are nulled by the same operator.
4. **Residue orthogonality** — post-fit residual ⊥ model and ⊥ ∂model/∂x.
5. **CRB attainment** — in the noise-limited, single-source regime the centroid estimator reaches the Cramér–Rao bound within 10%.
6. **SNR definition** — the measured matched-filter output SNR of the level-0 primitive equals the configured `ρ_agg` within 0.2 dB.
7. **Clutter band limit** — the generated clutter field's power above k_c is below −40 dB.
8. **Units** — every public function signature carries pint units; a bare float at an interface is a test failure. (The prototype lost an afternoon to a sound speed entered in µm/s that was wrong by 10³, which silently produced a 0.2 µm PSF and a superficially sensible-looking peel.)
9. **Determinism** — identical config plus seed reproduces bitwise-identical `raw.npz`.
10. **No tuning path** — `results/<hash>/` is write-once; `registry.py` refuses to overwrite an existing hash.

---

## 7. Configuration, provenance, and output

Every run is fully specified by a YAML config, and the config hash is the results directory name. Each results directory contains the resolved config, the seed list, raw arrays, computed metrics, figures, and an environment dump including package versions and commit SHA. `report/tables.py` regenerates every table in the appendix from these directories, so a table that cannot be regenerated is visibly a table with no run behind it.

`report/claims.py` maintains a **claim ledger**: each quantitative claim in Appendix C and D is a row, and each row resolves to either a run hash or the string `unsupported`. This is the artefact that keeps the distinction the project cares about — specification-derived prediction versus measured result — mechanically enforced rather than remembered.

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

The harness is lateral-1D in its first form; the extension to 2D lateral plus depth changes clutter mode counts and should be treated as a separate milestone rather than a parameter. Clutter nulling assumes exact knowledge of the band limit, though not of the realisation. The mapping from peel depth to spatial scale, `R_p = w/2^ℓ`, is **not tested by this harness at all** — E3 measures the dynamic-range half of the octave law, and the conversion of dynamic range into spatial scale remains an assumption inherited from the appendix. Anyone quoting a discovery floor from these runs is quoting a number that passed through that untested step.
