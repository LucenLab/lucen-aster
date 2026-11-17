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

    docs/           spec, appendix, PLAN.md (per-stub checklist + what has been measured so far)
    src/asterism/   package: geometry -> forward -> calibration -> estimator -> validate -> metrics -> report
    configs/        base.yaml + operating points + experiments/E0..E8
    experiments/    run.py (single entry point), sweep.py, registry.py (write-once results)
    tests/          the §6 invariants; xfail(strict) until the module they test exists
    notebooks/      01 geometry, 02 one-peel anatomy (the explanatory artefact), 03 depth law
    data/           external maps (fetch), derived/gamma_estimate.json (the key external input)
    results/        <config-hash>/ config.yaml seeds.json raw.npz metrics.json figures/ env.txt

## Build order (spec §8) and status

Per-stub checklist and measured findings: [`docs/PLAN.md`](docs/PLAN.md).

1. `units`, `constants`, `geometry`, `forward/steering`, `forward/psf`, E0, E1 -- **done**.
2. `forward/{clutter,skull,noise,motion,operator,primitives}`, `estimator/{whiten,detect,fit}` -- one correct peel -- **done** (notebook 02 runs end to end).
3. `estimator/peel`, `metrics/{depth,discovery}`, `experiments/{forward_data,ladder,sweep}`, E3, E4 -- **done**; first measurement in `docs/PLAN.md`.
4. `calibration/*`, `experiments/blocks`, E2; `estimator/{whiten.extend_with_leak,refit,split_guard}`, `skull.GainField`, E5, E8 -- **done** (0.1.0, fixes in 0.1.1); sweeps run, findings in `docs/PLAN.md`.
5. `validate/*`, `estimator/decode.basis_from_features`, E6, E7 -- **done** (0.2.0).
6. `report/{tables,figures}`, `metrics/precision.precision_table` -- **done**.

## Reproduce

    python -m venv .venv && .venv/Scripts/activate      # or source .venv/bin/activate
    pip install -e ".[dev]"
    pytest                                               # 180 tests, about 40 s
    python experiments/run.py configs/experiments/E1_psf_metrology.yaml
    python experiments/run.py configs/experiments/E3_depth_vs_snr.yaml --sweep

Every run writes to `results/<config-hash>/` and refuses to overwrite an existing
hash (invariant 10). Sweeps take `--workers N` (one task per seed; results do not depend
on N). `python -m asterism.report.tables` regenerates every appendix
table from those directories; a table with no run behind it prints `unsupported`.
`python -m asterism.report.figures` writes the five figures to `results/figures/`, and
`python -m asterism.report.claims` prints the claim ledger. `requirements-lock.txt` is the
exact environment of the machine the step 4-6 sweeps ran on.

## Conventions that bite

- **dB is amplitude (20 log10).** 12 nm / 8 nm = +3.5 dB. Pinned in `units.py` and
  `configs/base.yaml`. Using 10 log10 halves every octave count silently.
- **w is measured, never computed.** `w_paraxial` exists only as a cross-check.
- **gamma is an input with provenance.** `data/derived/gamma_estimate.json` carries the
  assumed value (0.5), the volume-scaling range (0.125-0.354), and the spectrum-measured
  value (empty). `report/claims.py` will not emit a scalar floor while the last is empty.

## Known limitations (spec §9)

Lateral-1D in this form. Clutter nulling assumes a known band limit. The step
`R_p = w / 2**ell` -- dynamic range into spatial scale -- is **not tested by this
harness**; E3 measures only the dynamic-range half of the octave law.
