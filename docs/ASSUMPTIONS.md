# Working assumptions: the tissue reading

Adopted 2026-11-17. The appendix leaves eight questions open (`docs/FINDINGS.md`, "Questions only
the owner of the claims can answer"). These are the answers the harness now works under for
everything it adds. They were chosen as the answers that suit the estimator and are physically
defensible; none is stated by the appendix, and three are partly the tissue's to decide. Runs
made under them carry `reading: tissue` in their metrics and get their own column in the claim
ledger (`python -m asterism.report.claims`). Runs made before, and runs that keep the earlier
model, are `as_written`; their verdicts do not move.

A measurement overrides any line here. Where the tissue decides, the other branch is simulated
too and reported beside the favourable one.

| # | Question | Working answer | Whose call | Other branch simulated |
| --- | --- | --- | --- | --- |
| 1 | In which data is the clutter a smooth field? | In the tissue's displacement, carried by the tissue's own speckle echo. The estimator stays in the raw Tx–Rx matrix. | Ours, within what tissue allows | A uniformly reflecting sheet, for contrast |
| 2 | One clutter field for the acquisition, or new each block? | New each block, described by a coherence time. The stimulus is jittered so heartbeat and breathing cannot stay in step with it. | The tissue's; the jitter is ours | Clutter that persists; a part locked to the stimulus |
| 3 | Is "12 nm at level ℓ" a strength or a height over an extent? | A height over an extent that halves with the level. | A definition; a displacement is a height | The strength reading (`as_written`) |
| 4 | Is the phase of a source known? | Yes where the resting echo supplies it: the unknown is a real, signed displacement. | Ours for features a resolution cell across; the tissue's for finer ones | A free phase |
| 5 | Axial or vector displacement; one-sided or symmetric lock-in? | Along the line of sight; balanced on and off blocks. | Direction is the tissue's; balance is ours | A sideways component; one-sided blocks |
| 6 | Is the null a model or learned? | Learned from the recording (stimulus-off blocks). | Ours | The modelled null; a null from the resting echo |
| 7 | What is γ measured on? | Feature heights, converted by extent. | Definition ours; the value is the tissue's | — |
| 8 | What is an edge in two dimensions, and its SNR? | One side of a known region; SNR per resolution cell. | Ours | SNR of the whole edge |

## What each answer rests on

1. **Clutter on speckle.** The modelled null removes 41.8 dB of an 8 nm clutter displacement on
   a uniform sheet and 1.24 dB of the same displacement on diffuse scatterers (E12
   `bcb8581cb3a5`): the product of a random reflectivity and a smooth displacement is not
   band-limited in the matrix. A null built from the resting matrix as carrier removes 23.5 dB,
   one learned from 42 other clutter fields on the same scatterers 87.3 dB (noise-free, exact
   gains). Staying in the raw matrix keeps the rank-1 property of E.7 and the validation tests;
   the null-cost figure of D.1 is what gives, and is measured again for the learned null.
2. **Coherence.** With ε = 1.9e-3 and no leak projection at 48.3 dB the depth is 2.21 of 6 for
   one fixed field, 3.21 / 4.42 / 5.83 for coherence times of 60 / 6 / 0.6 s, and 6.00 when the
   field is new in every 20 ms block (E3_clutter_coherence `de387b429b12`). E.1 itself treats
   8 nm as a per-block floor. A learned null also needs clutter that varies.
3. **Height over an extent.** The appendix's own floors are w / 2^(ρ / 12.04 dB): 654 / 2^4 =
   41 µm at 48.3 dB and 231 / 2^5.2 = 6.2 µm at 62.8 dB. As a strength the harness measured
   6.02 dB per level (E3 `8fa6cf38e73d`), and the 8 nm clutter is then about 2,700 times the
   level-0 source in the raw matrix, because that reading is an active region 1 µm wide on a
   sheet whose whole ROI moves. As a height over about one resolution cell the ratio is a few.
   Predicted cost of a level, not yet measured: 12.04 dB on a sheet (γ / 2) and 9.03 dB on
   speckle (γ / √2), for γ = 0.5 in one lateral dimension.
4. **Phase.** A displacement is a phase modulation of the echo the tissue already returns, so
   its matrix is in quadrature with the resting echo and its amplitude is real. An unknown
   phase costs an edge 0.16 dB on axis, 7.4–9.2 dB at 5–10 mm, 12 dB at 20 mm and 15 dB at
   25 mm, all of it created by the null (E9_parity `6a6170ade804`). A fit that trusts the phase
   is biased 0.14 µm per milliradian of phase error at 20 mm. For a feature smaller than a
   resolution cell the phase is that of the scatterers inside it, which the resting echo does
   not resolve; that case keeps a free phase until a run says otherwise.
5. **Direction and balance.** A sideways 12 nm gives 13 % of what an axial 12 nm gives, and
   98.6 % of it lies outside the template (E12). The quadratic term of a one-sided pair leaves a
   clutter residue 20 dB over the noise at 48.3 dB under the strength reading; a balanced pair
   removes it.
6. **Learned null.** See 1. It presupposes clutter that changes between blocks on scatterers
   that do not, and it must be learned where the signal is absent.
7. **γ.** A power spectrum gives an RMS ratio per octave, which reads 0.707 for any field made
   of edges whatever their amplitudes (`docs/studies/gamma_data_search.md`). The ladder consumes
   `scene.gamma` = (ratio of feature heights) × 2^(−d), d being the number of dimensions in
   which a feature shrinks with its level.
8. **Border.** Answer 3 applied to an edge: ρ is the SNR of one resolution cell filled at the
   step height, and a border L long has √(L / w) more, 3 at 10 mm.

## What follows from them

- The final SNR is an **output**. The inputs are the feature height (6.7 or 8.03 nm in the
  paper, 12 nm in the appendix), the clutter per block (8 nm), its coherence time, and the
  electronic noise per block, which nothing in the repo fixes and which is therefore swept.
- Depth reads shallower than the harness has reported, by construction of answer 3. The floors
  quoted in `docs/FINDINGS.md` under the strength reading are five to six times finer than the
  appendix's; under this reading they are expected near the appendix's own, scaled by the
  measured widths.
- The calibration no longer has to keep a clutter 2,700 times the signal inside a modelled null.
  What it has to do instead is measured, not assumed.
