# The redesign probe, reproduced with the harness

The probe asked why mixed-kind ladders stop at ℓ ≈ 2–2.5 and tested five ideas on a toy:
a softer hard null, a ridge null, a staged peel (centroids first, then edges), a joint model
`Y ≈ Bc + Σ aᵢKᵢ(xᵢ)` with no pre-null, and oracle positions inside the current null. This
note reproduces it with the harness's own operator, null and templates
(`python experiments/probes/redesign_probe.py`; 64-element random-sparse patch, NA 0.30,
2 MHz, ROI ±30 mm, k_c = 0.18 cycles/mm, 21 clutter modes, clutter 8 nm, edge σ 50 µm,
blob 300 µm) and sets it beside what the 0.3.0 fit fix measured.

## The short version

- **The wall the probe set out to explain was a defect in the position fit**, not a property of
  the hard null. With the fit corrected and nothing else changed, mixed ladders reach 5.83 of
  6 levels at 72 dB with the refit and 6.00 with the oracle (scorecard, 12 seeds; 1.83 and
  2.00 before).
- **The joint model is the hard null.** Profiling the clutter coefficients out of
  `min ‖Y − Bc − Σ aᵢKᵢ‖` gives `min ‖P⊥(Y − Σ aᵢKᵢ)‖` (Frisch–Waugh–Lovell). Reproduced: the
  two fits agree to 6e-4 µm in position, 5e-6 in amplitude and 3e-13 in residual energy.
- **What made the probe's toy work was having every source in the model**, which the peel (by
  subtraction) and the joint refit (by joint least squares) already do.
- **The soft and ridge nulls fail**, as the probe found.
- **Table D of the probe is not reproduced.** At the true positions the harness returns the
  amplitudes to 0.3 % and a residual at the noise level.
- **One real cost survives:** an edge keeps 1.7 % of its energy through the null (−17.6 dB).

## A. What the null removes, by depth — reproduced

Energy (E) and position-Fisher (F) loss in dB for a unit primitive at x = 0, nulling the
lowest n clutter modes. The probe's values are within 0.05 dB of these.

| modes nulled | centroid E | centroid F | edge E | edge F | blob E | blob F |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| 1 | −0.36 | 0.00 | 0.00 | −0.37 | −0.50 | 0.00 |
| 3 | −0.68 | −0.01 | −6.13 | −0.68 | −0.94 | −0.02 |
| 5 | −0.80 | −0.02 | −8.53 | −0.81 | −1.12 | −0.04 |
| 9 | −1.51 | −0.11 | −11.95 | −1.53 | −2.11 | −0.18 |
| 13 | −2.21 | −0.16 | −13.62 | −2.23 | −3.18 | −0.29 |
| 17 | −2.73 | −0.31 | −15.87 | −2.76 | −3.96 | −0.59 |
| 21 | −3.57 | −0.60 | −17.59 | −3.61 | −5.23 | −1.05 |

The probe's reading holds: an edge loses its energy (−17.6 dB) but only 3.6 dB of its position
information. The failure was never "edges have no position information after the null".

## B / E. Partial and ridge nulls — reproduced: rejected

Centroid (12, at −8 mm) and edge (3, at +8 mm), clutter 8 nm, 60 dB on the centroid; the edge
fitted alone by ML over ±2.1 mm.

| null | clutter left (dB) | edge error (µm) | fitted / true amplitude |
| --- | --- | --- | --- |
| hard, 0 modes | 0.0 | +431 | 1480 |
| hard, 9 modes | −8.5 | +937 | 4528 |
| hard, 17 modes | −37.6 | −2100 (rail) | 270 |
| hard, 21 modes | −294 | +3 | 1.28 |
| ridge α = 0.01 | −40.1 | +72 | 10.7 |
| ridge α = 0.1 | −20.8 | +596 | 533 |
| ridge α = 1 | −6.0 | +443 | 1417 |
| ridge α = 10 | −0.8 | +432 | 1475 |

Until the null is complete the clutter owns the fit. There is no sweet spot.

## C / F. Every source in the model — the joint model and the pre-null are one fit

| method | edge error (µm) | fitted / true edge amplitude |
| --- | --- | --- |
| hard null, edge template alone (centroid not modelled) | +2.6 | 1.278 |
| hard null, centroid fitted and subtracted first (what the peel does) | +40.6 | 1.025 |
| joint: min over (c, a_c, a_e, x_e) of ‖Y − Bc − a_c K_c − a_e K_e‖ | +40.660 | 1.0254 |
| hard null with both templates: ‖P⊥(Y − a_c K_c − a_e K_e)‖ | +40.661 | 1.0254 |

One noise draw says little about bias. Over 16 draws the edge error is 18.6 µm RMS (mean
−5.7) fitted jointly and 18.7 µm RMS with the centroid subtracted first, against a CRB of
16.5 µm for this edge (amplitude 3, 60 dB on the centroid, 17.6 dB lost to the null). Both
sit at the bound. The unmodelled-centroid row is the one that is wrong (amplitude 1.28): a
source left out of the model biases its neighbours, whichever way the clutter is handled.

`tests/test_contracts.py::test_profiling_the_clutter_jointly_is_the_pre_null` keeps the
identity under test.

## D. Amplitudes at the true positions — not reproduced

Centroid 12 at −15 mm, edge 6 at 0, blob 3 at +15 mm, 72 dB, joint least squares in P⊥ at
the true positions.

| | centroid | edge | blob | residual / noise |
| --- | --- | --- | --- | --- |
| probe | 0.991 | 0.475 | 0.632 | 4.05 |
| harness templates `P⊥K(unit amplitude)` | 1.000 | 1.003 | 1.000 | 1.01 |
| harness oracle branch (`joint_refit` from the truth), three noise draws, 0.3.0 | 1.000 | 0.996–1.003 | 1.000 | 1.00–1.01 |
| the same on the 0.2.0 code | 1.000 | 0.996–1.003 | 0.999–1.001 | 1.00–1.01 |

Least squares with exact templates cannot be biased, and it is not. I could not find a
normalisation in the harness that gives 0.475 and 0.632: the equal-energy factors `c_kind` are
2.5e-4 (edge) and 1.5e-3 (blob), and the nulled-template amplitude ratios ‖P⊥K‖/‖K‖ are 0.13
and 0.90. The likeliest source is a template in the probe's own script that differs from the
one that generated its data (width, DC term or scaling). With that script the difference
could be pinned down; without it this row stays open.

## What actually stopped the ladders

`fit._Model.at` projected ∂K/∂width out of the search template, and the bounded search then
maximised an objective whose peak sits 200–300 µm from a lone blob or edge. The E5_mixed
oracle went through the same fit, so "the oracle does no better" was not evidence about the
null. Scorecard, 12 seeds per case, same data before and after:

| case | depth before → after | false features per seed | share located: blob, edge |
| --- | --- | --- | --- |
| mixed, greedy, 48 dB | 2.17 → 5.08 | 4.50 → 0.75 | 0.38 → 0.85, 0.53 → 0.63 |
| mixed, refit, 48 dB | 1.50 → 4.67 | 5.58 → 0.58 | 0.27 → 0.77, 0.21 → 0.58 |
| mixed, refit, 60 dB | 1.92 → 5.58 | 6.25 → 0.67 | 0.27 → 0.96, 0.32 → 0.89 |
| mixed, refit, 72 dB | 1.83 → 5.83 | 7.33 → 0.58 | 0.27 → 1.00, 0.37 → 0.95 |
| mixed, oracle, 72 dB | 2.00 → 6.00 | 2.42 → 0.00 | 0.27 → 1.00, 0.47 → 1.00 |

Every point-source case is unchanged.

## Verdicts on the proposals

| proposal | verdict |
| --- | --- |
| softer or ridge null | fails, as the probe found |
| hard null with every source modelled (the existing peel + joint refit) | works once the fit is correct |
| centroid first, then edge under the null | this is the existing peel; ordering by evidence already puts edges after stronger centroids |
| joint `Y ≈ Bc + Σ aᵢKᵢ` | identical to the hard null; not a different estimator |

## What is still worth doing from the probe's direction

- **Edges are 17.6 dB down after the null**, so at 48 dB the faint levels of a mixed ladder
  fall under the gate (blobs 77–85 % and edges 58–63 % located, against 100 % for centroids).
  That is a property of the null and of the amplitude convention together: the harness gives
  an edge the same pre-null energy as a point, almost all of which sits in the clutter band.
  A physical convention (a step height in nm) is tested as an alternative in the plan.
- **A joint Gauss–Newton step over all positions** (variable projection) is the principled
  form of the "joint" idea for the refit, and is on the audit list for accuracy and speed.
