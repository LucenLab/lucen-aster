# Documents

Start with [FINDINGS.md](FINDINGS.md); look up any term in the [GLOSSARY](GLOSSARY.md). The
repository's [README](../README.md) has the short version and how to reproduce it.

## In plain terms

These documents record what the Lucen ASTER harness has found about a proposed ultrasound method for
mapping brain activity through the skull. FINDINGS gives the results and what they mean in practice;
the GLOSSARY explains every term; the design notes explain how the simulation is built; the studies
are standalone investigations; and the protocols are what a laboratory would do to test the method
on real hardware.

---

## Start here

| document | what it is for |
| --- | --- |
| [FINDINGS.md](FINDINGS.md) | Everything measured, by topic, with the figures, what each result means for the technology, the claim ledger and an index of every run |
| [GLOSSARY.md](GLOSSARY.md) | Every term, in plain language |
| [PLAN.md](PLAN.md) | What to do next, the working rules, the build record and the design decisions the code cites |
| [HISTORY.md](HISTORY.md) | The working sessions, the versions, every correction to the record and the superseded runs |
| [ASSUMPTIONS.md](ASSUMPTIONS.md) | The tissue reading: working answers to eight questions the appendix leaves open |
| [ASTER_Appendix_C.pdf](ASTER_Appendix_C.pdf) | The claims under test |

## Design: how the harness is built, and why

| document | covers |
| --- | --- |
| [design/lucen_aster_spec.md](design/lucen_aster_spec.md) | The original design and simulation specification: the forward model, the estimator, the experiment ladder, the invariants, the build order |
| [design/measurement_chain.md](design/measurement_chain.md) | From a displacement to a change in the raw transmit-receive matrix; the time-domain channel path (E11, E12) |
| [design/fullwave_design.md](design/fullwave_design.md) | The 2-D wave simulation through a skull: discretisation, validation, limits (E13) |
| [design/two_d_design.md](design/two_d_design.md) | Two lateral dimensions: centroids (E14), and what edges and depth need |

## Studies: standalone investigations with their own numbers

| document | covers |
| --- | --- |
| [studies/noise_budget.md](studies/noise_budget.md) | A paper noise budget: the displacement noise a real array delivers through a skull |
| [studies/tolerances.md](studies/tolerances.md) | Hardware tolerances, generated from E24 |
| [studies/public_recordings.md](studies/public_recordings.md) | Public channel recordings and five checks on them (E31-E35) |
| [studies/gamma_data_search.md](studies/gamma_data_search.md) | What published maps can and cannot say about $`\gamma`$ |
| [studies/redesign_probe.md](studies/redesign_probe.md) | An outside proposal to fix a plateau of the estimator, reproduced with the harness |

## Protocols: measurements this repository cannot make, and the blind rehearsal

| document | covers |
| --- | --- |
| [protocols/README.md](protocols/README.md) | What the protocols test, in what order, and how a pass mark is fixed |
| [P10](protocols/P10_skull_in_path.md), [P11](protocols/P11_driven_target.md), [P12](protocols/P12_in_vivo.md) | A skull plate in the path, a driven target, in vivo; every mark traced to a run in [marks.yaml](protocols/marks.yaml) (`python -m asterism.report.protocols`) |
| [P08_blind_rehearsal.md](protocols/P08_blind_rehearsal.md), [P08_generator_brief.md](protocols/P08_generator_brief.md), [P08_seal.md](protocols/P08_seal.md) | The blind rehearsal, its generator's brief and its sealing record. Frozen: left exactly as written when the rehearsal was sealed |
| [P08_analysis.md](protocols/P08_analysis.md) | The analysis of a recording, the estimator's side of P08 |
| [P08_reveal/](protocols/P08_reveal/) | The truths, the nonce and the score, published after the sealed answers |

## Other

- [figures/](figures/): drawn from `results/` by `python -m asterism.report.figures`; each appears in
  FINDINGS.

- [`../data/external/README.md`](../data/external/README.md): the public deposits and how they are
  fetched.

- `tools/check_links.py` and `tools/check_math.py`: every link, anchor and mathematical expression in
  these documents is checked by them.

---

## Moved and renamed files

Documents moved on 18 November 2026. The frozen records above and older commits still name the old
paths.

| was | now |
| --- | --- |
| `docs/PLAN.md`, "State of evidence" | [FINDINGS.md](FINDINGS.md); the plan itself stays in [PLAN.md](PLAN.md) |
| `docs/SUMMARY_2026-11-17.md`, `SUMMARY_2026-11-17b.md`, `SUMMARY_2026-11-17c.md` | merged into [HISTORY.md](HISTORY.md) |
| `docs/asterism_sim_spec.md` | [design/lucen_aster_spec.md](design/lucen_aster_spec.md) (the project was called asterism-sim; it is now Lucen ASTER) |
| `docs/measurement_chain.md`, `fullwave_design.md`, `two_d_design.md` | `docs/design/` |
| `docs/noise_budget.md`, `tolerances.md`, `public_recordings.md`, `gamma_data_search.md` | `docs/studies/` |
| `docs/probes/redesign_probe.md` | `docs/studies/redesign_probe.md` |
| `docs/rehearsal_analysis.md` | `docs/protocols/P08_analysis.md` |
| `results/figures/` (not committed) | `docs/figures/` (committed) |
