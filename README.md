# asterism-sim

A falsification harness for the **Asterism** recursive p = 1 estimator and the **Aster** claims in
[Appendix C](docs/ASTER_Appendix_C.pdf). It exists to test one equation, on which every quoted
discovery floor rests:

    ell_max = ln(rho) / [ (2p-1) ln 2 + ln(1/gamma) ]        (p = 1)
    R_p     = max( w / 2**ell_max , L_indep )

At γ = 0.5 that is 12.04 dB of aggregate (amplitude) SNR per octave of peeling depth. The harness
measures whether that rate, and the claims built on it, hold. It does not tune toward a target,
never tests two-source separation below the point-spread function, and never emits a number called
"resolution".

**Status (18 November 2026):** asterism 0.5.1; experiments E0-E26 and E30-E36; 64 current runs;
868 tests. Everything is simulation except five checks on public recordings.
**Read next:** [docs/FINDINGS.md](docs/FINDINGS.md).

## What it has found

- **The width is 1.7-1.9 times wider than the appendix uses** (1,084 µm at the patch point, not 654):
  the appendix uses the paraxial formula.
- **A level of depth costs 6.02 dB when a level is a source strength, and 8.3-8.6 dB on speckle when
  it is a displaced patch** — not the appendix's 12.04 dB, which only a uniformly reflecting sheet
  gives (11.7 dB).
- **The SNR the ladder starts from is lower than the appendix's 48.3 dB**: its source paper gives
  8.03 nm, not 12 nm (44.8 dB), and a paper noise budget through 2.5 mm of skull puts the central
  estimate near 30 dB, below every tissue run.
- **The clutter null decides most outcomes.** On speckle the modelled null removes 1.2 dB of clutter;
  a null learned from the recording removes 87 dB, passes its gate with a fallback, and removes
  heartbeat and breathing.
- **A skull needs thousands of calibration unknowns**; one gain per element holds over a quarter of a
  millimetre of a rough skull, and five pilots supply three orders of magnitude too few.
- **On a blind rehearsal** the frozen pipeline found half the patches with honest intervals and
  nothing in empty scenes, but mapped false features beside real patches and misread its own noise
  in half the scenarios.

![Mean depth against SNR: 6.02 dB per level against the appendix's 12.04](docs/figures/depth_vs_snr.png)

![The SNR the appendix assumes against its source paper and a noise budget, above the depth the tissue ladder reaches](docs/figures/snr_budget.png)

### The claim ledger in short

`python -m asterism.report.claims` prints the full ledger, with both readings
([FINDINGS §1](docs/FINDINGS.md#claim-ledger)).

| verdict | claims (quoted → measured) |
| --- | --- |
| refuted | `C1-w-patch` (654 → 1,084 µm), `D2-helmet-2mhz-w` (231 → 437 µm), `C2-residue-removed`, `C4-centroid-precision` (1.57 → 0.88 µm), `D1-null-cost-patch` (0.238 → 0.376 dB); under the tissue reading `C4-boundary-precision` (0.32 → 1.03 µm) |
| refuted at the assumed γ = 0.5 (γ itself unmeasured) | `C3-octave-rate` (12.04 → 6.02 dB per level; 8.32 on tissue), `C4-discovery-floor` (41 → ≤ 18 µm; 121 µm on tissue), the three helmet floors |
| supported | `C2-arfi-rho-pilot`, `C3-parity-zero-cost`, `C3-eps-cal-p1`, `E7-rank1`, `E7-phase-dilution`, `S5-false-feature-rate` |
| no verdict | `S4-refit-gain`: no depth gap to close |
| an input, not a claim | `E8-floor3-deformation` |

## Documents

| | |
| --- | --- |
| [docs/FINDINGS.md](docs/FINDINGS.md) | everything measured, by topic, with figures, the ledger and a run index |
| [docs/PLAN.md](docs/PLAN.md) | next steps, working rules, the build record and design decisions |
| [docs/HISTORY.md](docs/HISTORY.md) | sessions, versions, corrections and superseded runs |
| [docs/ASSUMPTIONS.md](docs/ASSUMPTIONS.md) | the tissue reading: working answers to eight open questions |
| [docs/README.md](docs/README.md) | an index of every document: design notes, studies, protocols |

## Layout

    docs/           FINDINGS.md, PLAN.md, HISTORY.md, ASSUMPTIONS.md, README.md (index), figures/,
                    design/ (spec and design notes), studies/, protocols/ (bench, in vivo, blind rehearsal), drafts/
    src/asterism/   geometry -> forward -> calibration -> estimator -> validate -> metrics -> report;
                    synth and acquisition (time-domain channel data, front end, stimulus schedule, lock-in),
                    tissue (speckle, displaced patches, frames over blocks), fullwave (2-D Helmholtz skull),
                    io (recordings), rehearsal (the blind generator), and the 2-D siblings (*2d.py, operator_xz.py)
    configs/        base.yaml, operating points, experiments/ (E0-E26, E30-E36, the S0 scorecard)
    experiments/    run.py (the single entry point), sweep.py, registry.py (write-once results), one body per
                    experiment, scorecard.py and compare.py, probes/
    tests/          the invariants, estimator contracts, property tests, one file per experiment body
    notebooks/      01 geometry, 02 one-peel anatomy, 03 depth law
    data/           derived/ (inputs with provenance: γ, displacement, noise budget), external/ (fetch scripts)
    results/        <config-hash>/ config.yaml seeds.json metrics.json env.txt cells/; SUPERSEDED.yaml
    tools/          seal.py (P08 sealing), check_links.py (document links)

## Reproduce

    python -m venv .venv && .venv/Scripts/activate      # or: source .venv/bin/activate
    pip install -e ".[dev]"
    pytest                                               # 868 tests; the slow ones want a many-core machine
    python experiments/run.py configs/experiments/E1_psf_metrology.yaml
    python experiments/run.py configs/experiments/E3_depth_vs_snr.yaml --sweep --workers 8

    python -m asterism.report.claims                     # the claim ledger, both readings
    python -m asterism.report.tables                     # the appendix tables, measured
    python -m asterism.report.figures                    # every figure, into docs/figures/
    python -m asterism.report.protocols                  # the protocols' pass marks, traced to runs
    python experiments/compare.py results/<A> results/<B>   # two scorecard runs side by side
    python tools/check_links.py                          # every relative link in the documents

Every run writes `results/<config-hash>/` and refuses to overwrite an existing hash. Sweeps take
`--workers N` (one task per seed; results do not depend on N). A table or ledger row with no run
behind it prints `unsupported`; a run a later one replaces is listed in `results/SUPERSEDED.yaml`
and ignored. Raw arrays (`raw.npz`) are not committed; everything the ledger, tables and figures
read is. `requirements-lock.txt` is the exact environment of the machine the sweeps ran on.

## Conventions that bite

- **dB is amplitude (20 log10).** 12 nm / 8 nm = +3.5 dB. Pinned in `units.py` and
  `configs/base.yaml`; using 10 log10 halves every octave count silently.
- **w is measured, never computed.** `w_paraxial` exists only as a cross-check.
- **γ is an input with provenance.** `data/derived/gamma_estimate.json` carries the assumed value
  (0.5), the volume-scaling range (0.125-0.354) and the spectrum-measured value (empty);
  `report/claims.py` will not emit a scalar floor while the last is empty.
- **Two readings.** A run made under the working answers of `docs/ASSUMPTIONS.md` carries
  `reading: tissue` and resolves in the ledger's second column; nothing it finds moves a verdict as
  written.
