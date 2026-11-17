# asterism-sim

A falsification harness for the **Asterism** recursive p=1 estimator and the
**Aster** claim structure in [`docs/ASTER_Appendix_C.pdf`](docs/ASTER_Appendix_C.pdf).
Design document: [`docs/asterism_sim_spec.md`](docs/asterism_sim_spec.md).
Implementation roadmap and state of evidence: [`docs/PLAN.md`](docs/PLAN.md).

The repository exists to test one equation, on which every quoted discovery
floor rests:

    ell_max = ln(rho) / [ (2p-1) ln 2 + ln(1/gamma) ]        (p = 1)
    R_p     = max( w / 2**ell_max , L_indep )

At gamma = 0.5 that is 12.04 dB of aggregate (amplitude) SNR per octave of
peeling depth. The harness measures whether that rate is real. It does not
tune toward a target, never tests two-source separation below the PSF, and
never emits a number called "resolution" (spec §0).

## Layout

    docs/           spec, appendix, PLAN.md (checklist + everything measured so far), SUMMARY_*.md (session summaries),
                    measurement_chain.md, two_d_design.md, gamma_data_search.md, probes/,
                    ASSUMPTIONS.md (the tissue reading), noise_budget.md, tolerances.md, public_recordings.md,
                    rehearsal_analysis.md, protocols/ (bench and in vivo protocols, the blind rehearsal P08, marks.yaml)
    src/asterism/   package: geometry -> forward -> calibration -> estimator -> validate -> metrics -> report,
                    plus synth + acquisition (time-domain channel data, its front end, the stimulus schedule and the
                    lock-in), tissue (speckle, displaced patches, frames over blocks), io (recordings), rehearsal
                    (the blind generator) and the 2-D siblings (*2d.py)
    configs/        base.yaml + operating points + experiments/ (E0..E26, E30..E36, S0 scorecard)
    experiments/    run.py (single entry point), sweep.py, registry.py (write-once results), one module per body,
                    scorecard.py + compare.py (a fixed regression bundle and its paired comparison), probes/
    tests/          the §6 invariants, the estimator contracts, property tests, one file per experiment body
    notebooks/      01 geometry, 02 one-peel anatomy (the explanatory artefact), 03 depth law
    data/           external/fetch.py (the one public deposit), derived/gamma_estimate.json (the key external input)
    results/        <config-hash>/ config.yaml seeds.json raw.npz metrics.json figures/ env.txt; SUPERSEDED.yaml

## Build order (spec §8) and status

Per-stub checklist and measured findings: [`docs/PLAN.md`](docs/PLAN.md).

1. `units`, `constants`, `geometry`, `forward/steering`, `forward/psf`, E0, E1 -- **done**.
2. `forward/{clutter,skull,noise,motion,operator,primitives}`, `estimator/{whiten,detect,fit}` -- one correct peel -- **done** (notebook 02 runs end to end).
3. `estimator/peel`, `metrics/{depth,discovery}`, `experiments/{forward_data,ladder,sweep}`, E3, E4 -- **done**; first measurement in `docs/PLAN.md`.
4. `calibration/*`, `experiments/blocks`, E2; `estimator/{whiten.extend_with_leak,refit,split_guard}`, `skull.GainField`, E5, E8 -- **done** (0.1.0, fixes in 0.1.1); sweeps run, findings in `docs/PLAN.md`.
5. `validate/*`, `estimator/decode.basis_from_features`, E6, E7 -- **done** (0.2.0).
6. `report/{tables,figures}`, `metrics/precision.precision_table` -- **done**.

After the build (0.3.0, 0.4.0; findings in `docs/PLAN.md`):

- the position fit of edges and blobs corrected (`estimator.width_nuisance`), kind as a coordinate of the joint
  refit (`estimator.kind_reselect`), screen self-calibration on the clutter (`estimator.clutter_selfcal`);
- validation: a calibrated held-out z-test on channels the map never saw, remounts at an unknown pose, the
  bootstrap checked against a full re-peel;
- E9 (one primitive alone: precision, the calibration floor, the parity claim, bounds on size), E10 (the chain on
  one acquisition: pilots, screen, null, peel), E11/E12 (time-domain channel data: plumbing, displaced scatterers,
  speckle), E14 (two lateral dimensions, centroids), E3 at the helmet points, and a family of runs that change
  one idealisation each (drift, clutter coherence, band limit, periodicity, clutter level);
- `python experiments/compare.py results/<A> results/<B>` sets two scorecard runs side by side.

Third session (0.5.0, 0.5.1; findings in `docs/PLAN.md`, working assumptions in `docs/ASSUMPTIONS.md`):

- the claim ledger has a second column, the tissue reading; `asterism.tissue` (speckle, patches displaced
  by a height, frames over blocks), a clutter null learned from stimulus-off blocks (`estimator/learn.py`),
  the lock-in as a regression (`acquisition/lockin.py`); E15-E19;
- the true hardware as a transfer over the nominal steering, a skull as a wave-solved transfer table, a
  gain field fitted to pilots; E20-E24 (operator errors, skull model order, the estimator on full-wave
  data, field calibration, hardware tolerances); depth (E25) and a border in two dimensions (E26);
- a loader for public channel recordings and five checks on them (E31-E35); a paper noise budget; bench
  and in vivo protocols with pass marks traced to runs (`python -m asterism.report.protocols`);
- a blind rehearsal (P08: E30 open, E36 sealed), its generator written without sight of the estimator.

## Reproduce

    python -m venv .venv && .venv/Scripts/activate      # or source .venv/bin/activate
    pip install -e ".[dev]"
    pytest                                               # about 400 tests, 3-4 minutes on one core
    python experiments/run.py configs/experiments/E1_psf_metrology.yaml
    python experiments/run.py configs/experiments/E3_depth_vs_snr.yaml --sweep

Every run writes to `results/<config-hash>/` and refuses to overwrite an existing
hash (invariant 10). Sweeps take `--workers N` (one task per seed; results do not depend
on N). `python -m asterism.report.tables` regenerates every appendix
table from those directories; a table with no run behind it prints `unsupported`.
`python -m asterism.report.figures` writes the five figures to `results/figures/`, and
`python -m asterism.report.claims` prints the claim ledger: each quantitative claim of the
appendix resolves to a run that supports it, to one that refutes it, or to `unsupported`,
and a run a later one replaces is listed in `results/SUPERSEDED.yaml` and ignored.
`requirements-lock.txt` is the exact environment of the machine the sweeps ran on.

## Conventions that bite

- **dB is amplitude (20 log10).** 12 nm / 8 nm = +3.5 dB. Pinned in `units.py` and
  `configs/base.yaml`. Using 10 log10 halves every octave count silently.
- **w is measured, never computed.** `w_paraxial` exists only as a cross-check.
- **gamma is an input with provenance.** `data/derived/gamma_estimate.json` carries the
  assumed value (0.5), the volume-scaling range (0.125-0.354), and the spectrum-measured
  value (empty). `report/claims.py` will not emit a scalar floor while the last is empty.

## Known limitations (spec §9)

What the harness still takes on trust, and what it has measured about each:

- **The observable.** The estimator's forward model is a single-frequency matrix in which a
  displacement in nm is a source strength. An independent time-domain path reproduces it for a
  static scatterer (E11) and shows that a displaced scatterer differs from it by 1-5 % and
  that clutter carried by speckle is not removed by the null (E12). Scatterers sit on one line.
- **The clutter.** Band-limited, periodic over the ROI, one field for the whole acquisition,
  and 2,500 times the level-0 source in amplitude: each of these is an input, and each has a
  run that changes it (E3_nonperiodic, E3_band_limit, E3_clutter_coherence, E3_clutter_level).
- **Dimensions.** Centroids exist in two lateral dimensions (E14); edges of finite length and
  depth do not.
- **gamma** is unmeasured, and the public maps cannot give it (`docs/gamma_data_search.md`).
  The step `R_p = w / 2**ell` -- dynamic range into spatial scale -- is not tested: E3 measures
  only the dynamic-range half of the octave law.
- **The skull** is a per-element screen in the main harness; a wave-solved 2-D fluid skull says a
  random skull needs thousands of calibration unknowns (E20, E22) and five pilots do not supply them (E23).
- **Tissue** is one line of point scatterers at the focal depth, frozen during an acquisition, with
  motion along the line of sight; heartbeat and breathing sizes are assumptions (E19).
- **Real data**: only public recordings without a displacement signal have been read (E31-E35); the
  noise per block of a real array through a skull is a paper estimate (`docs/noise_budget.md`).
