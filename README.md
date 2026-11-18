# Lucen ASTER

A simulation harness that tests the claims of **Aster**, a proposed ultrasound method for mapping
brain activity through the skull, and of its estimator **Asterism**, as set out in
[Appendix C](docs/ASTER_Appendix_C.pdf).

**Status (18 November 2026):** asterism 0.5.1; experiments E0-E26 and E30-E36; 64 current runs;
868 tests. Everything is simulation except five checks on public recordings.

**Read next:** [docs/FINDINGS.md](docs/FINDINGS.md), and the [glossary](docs/GLOSSARY.md) for any term.

## In plain terms

When part of the brain becomes active, the tissue there moves by a few nanometres, a few millionths
of a millimetre. Aster proposes to detect that movement with ultrasound, through the skull, and to
map it in finer detail than the ultrasound beam can resolve. It does so by "peeling" features one at
a time, from the strongest to the faintest, after removing the far larger background motion of the
brain.

Its appendix claims how fine that detail can be: 41 µm with a 25 mm patch on the head, and 4-12 µm
with a helmet of transducers.

Lucen ASTER simulates the whole chain (the transducer array, the tissue, the background motion, the
skull, the noise and the estimator) with synthetic data in which the truth is known, and measures
whether those claims hold. It never tunes anything until a target number appears, never tests the
separation of two sources closer than the beam width, and never reports a number called
"resolution".

## The equation under test

Every detail floor the appendix quotes rests on one equation: the depth $`\ell_{\max}`$ the peeling
reaches for an aggregate signal-to-noise ratio $`\rho`$, and the floor $`R_p`$ that follows from the
beam's resolution cell $`w`$:

```math
\ell_{\max} = \frac{\ln \rho}{(2p-1)\ln 2 + \ln(1/\gamma)}, \qquad R_p = \max\!\left(\frac{w}{2^{\ell_{\max}}},\, L_{\mathrm{indep}}\right), \qquad p = 1
```

Here $`\gamma`$ is how much weaker each finer level of detail is (assumed 0.5) and
$`L_{\mathrm{indep}}`$ the size below which activity is no longer independent. At $`\gamma = 0.5`$ each
extra level of detail costs a fixed amount of SNR:

```math
20\log_{10}\frac{2^{2p-1}}{\gamma} = 12.04\ \text{dB per level}
```

The harness measures whether that rate, and the claims built on it, hold.

## What it has found

- **The beam is 1.7-1.9 times wider than the appendix assumes** (1,084 µm at the patch point, not
  654). The appendix used a textbook approximation, so every detail floor it quotes is too fine by
  this factor before anything else is counted.

- **A level of detail costs 6.02 dB when a feature is a point source, and 8.3-8.6 dB on realistic
  tissue**, not the appendix's 12.04 dB, which only a perfectly uniform reflector gives (11.7 dB). On
  tissue-like data at the appendix's own SNR, the finest detail found is about 121 µm, three times
  coarser than the quoted 41 µm.

- **The signal may start well below the appendix's 48.3 dB.** Its source paper reports 8.03 nm, not
  12 nm (44.8 dB), and a paper noise budget through 2.5 mm of skull puts the central estimate near
  30 dB, below every tissue run made so far. A bench measurement of the noise is the most valuable
  next experiment.

- **Removing the background motion decides most outcomes.** On realistic tissue the filter the
  appendix describes removes 1.2 dB of it; a filter learned from the recording itself removes 87 dB,
  passes its gate with a fallback, and also removes heartbeat and breathing. A practical instrument
  must learn this filter from its own data.

- **Calibrating through real bone is the hardest open problem.** One correction per transducer holds
  over a quarter of a millimetre of a rough skull; a model needs thousands of numbers, and a few
  calibration pushes supply three orders of magnitude too few.

- **On a blind test** the frozen pipeline found half the patches with honest uncertainties and nothing
  in empty recordings, but reported false features beside real patches and misjudged its own noise
  in half the recordings. Both must be fixed before a real map can be trusted.

![Mean depth against SNR: 6.02 dB per level against the appendix's 12.04](docs/figures/depth_vs_snr.png)

![The SNR the appendix assumes against its source paper and a noise budget, above the depth the tissue ladder reaches](docs/figures/snr_budget.png)

### The claim ledger in short

`python -m asterism.report.claims` prints the full ledger, with both readings of the appendix
([FINDINGS §1](docs/FINDINGS.md#claim-ledger)).

| verdict | claims (quoted, then measured) |
| --- | --- |
| refuted | `C1-w-patch` (654, then 1,084 µm), `D2-helmet-2mhz-w` (231, then 437 µm), `C2-residue-removed`, `C4-centroid-precision` (1.57, then 0.88 µm), `D1-null-cost-patch` (0.238, then 0.376 dB); under the tissue reading `C4-boundary-precision` (0.32, then 1.03 µm) |
| refuted at the assumed $`\gamma = 0.5`$ ($`\gamma`$ itself unmeasured) | `C3-octave-rate` (12.04, then 6.02 dB per level; 8.32 on tissue), `C4-discovery-floor` (41, then 18 µm or less; 121 µm on tissue), the three helmet floors |
| supported | `C2-arfi-rho-pilot`, `C3-parity-zero-cost`, `C3-eps-cal-p1`, `E7-rank1`, `E7-phase-dilution`, `S5-false-feature-rate` |
| no verdict | `S4-refit-gain`: no depth gap to close |
| an input, not a claim | `E8-floor3-deformation` |

## Documents

| document | what it is for |
| --- | --- |
| [docs/FINDINGS.md](docs/FINDINGS.md) | everything measured, by topic, with figures, what each result means in practice, the ledger and a run index |
| [docs/GLOSSARY.md](docs/GLOSSARY.md) | every term in plain language |
| [docs/PLAN.md](docs/PLAN.md) | next steps, working rules, the build record and design decisions |
| [docs/HISTORY.md](docs/HISTORY.md) | sessions, versions, corrections and superseded runs |
| [docs/ASSUMPTIONS.md](docs/ASSUMPTIONS.md) | the tissue reading: working answers to eight questions the appendix leaves open |
| [docs/README.md](docs/README.md) | an index of every document: design notes, studies, protocols |

## Layout

```text
docs/           FINDINGS.md, GLOSSARY.md, PLAN.md, HISTORY.md, ASSUMPTIONS.md, README.md (index), figures/,
                design/ (the specification and design notes), studies/, protocols/ (bench, in vivo, blind rehearsal)
src/asterism/   geometry -> forward -> calibration -> estimator -> validate -> metrics -> report;
                synth and acquisition (time-domain channel data, front end, stimulus schedule, lock-in),
                tissue (speckle, displaced patches, frames over blocks), fullwave (2-D Helmholtz skull),
                io (recordings), rehearsal (the blind generator), and the 2-D siblings (*2d.py, operator_xz.py)
configs/        base.yaml, operating points, experiments/ (E0-E26, E30-E36, the S0 scorecard)
experiments/    run.py (the single entry point), sweep.py, registry.py (write-once results), one body per
                experiment, scorecard.py and compare.py, probes/
tests/          the invariants, estimator contracts, property tests, one file per experiment body
notebooks/      01 geometry, 02 one-peel anatomy, 03 depth law
data/           derived/ (inputs with provenance: gamma, displacement, noise budget), external/ (fetch scripts)
results/        <config-hash>/ config.yaml seeds.json metrics.json env.txt cells/; SUPERSEDED.yaml
tools/          seal.py (P08 sealing), check_links.py and check_math.py (document checks)
```

## Reproduce

```bash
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
python tools/check_links.py                          # every relative link and anchor in the documents
python tools/check_math.py --strict                  # how the documents write mathematics
```

Every run writes `results/<config-hash>/` and refuses to overwrite an existing hash. Sweeps take
`--workers N` (one task per seed; results do not depend on N).

A table or ledger row with no run behind it prints `unsupported`, and a run that a later one replaces
is listed in `results/SUPERSEDED.yaml` and ignored. Raw arrays (`raw.npz`) are not committed;
everything the ledger, tables and figures read is. `requirements-lock.txt` is the exact environment
of the machine the sweeps ran on.

## Conventions that bite

- **dB is amplitude**, $`20\log_{10}`$: a ratio of 12 nm to 8 nm is +3.5 dB. It is pinned in `units.py`
  and `configs/base.yaml`; using $`10\log_{10}`$ would silently halve every count of levels.

- **$`w`$ is measured, never computed.** `w_paraxial` exists only as a cross-check.

- **$`\gamma`$ is an input with provenance.** `data/derived/gamma_estimate.json` carries the assumed
  value (0.5), the volume-scaling range (0.125-0.354) and the spectrum-measured value (empty);
  `report/claims.py` will not emit a scalar floor while the last is empty.

- **Two readings.** A run made under the working answers of `docs/ASSUMPTIONS.md` carries
  `reading: tissue` and resolves in the ledger's second column; nothing it finds moves a verdict as
  written.
