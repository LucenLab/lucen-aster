# P08 seal: the freeze

This commit is the **freeze** of the blind rehearsal (`P08_blind_rehearsal.md`, "Sealing", step 1).

- Analysis: `experiments/recording_analysis.py` and `experiments/rehearsal_score.py` as they stand in
  this commit, with the settings of `configs/experiments/E36_rehearsal_sealed.yaml`. Nothing in them
  changes after this commit.
- Nonce: 32 bytes from `os.urandom`, held on the instance outside every repository
  (`/home/ubuntu/rehearsal/nonce.bin`). SHA-256 of the nonce:
  `e205312c08dc691acad67398adb2118713f6fe2011c50f0ebb1f4227b1427602`.
- Seed of the sealed set: SHA-256(nonce bytes followed by this commit's hash as ASCII), computed by
  `tools/seal.py --nonce ... --commit <this commit>`. It is not written anywhere until the reveal.
- Mark 2's reference share, from the open set (E30 `274c3e81863e`): 4 of 7 eligible patches found,
  0.571.

## What the open set showed, before the freeze (E30 `274c3e81863e`)

The open set (six scenarios, public seed SHA-256("lucen-aster P08 open set")) was analysed once and
scored against its truth:

| Mark | Open set |
| --- | --- |
| 1. No validated feature in an empty or artefact scenario; at most one false validated feature in all | fails: 2 in empty or artefact scenarios, 18 false validated features in all |
| 2. Share of eligible patches found | 4 of 7 (0.571): the reference |
| 3. Stated 95 % intervals | 1 miss in 8, 2 allowed: holds |
| 4. Noise estimate within 10 % | fails in 2 of 6: 27.7 times the truth in s01, 1.22 in s03 |

Diagnosis, from the open truth (public): the scenarios that fail carry the largest element-position
errors the brief allows (96 um rms axially in s01, 47 um in s03), which the analysis does not solve
(its documented limit, `docs/rehearsal_analysis.md`). The development tolerance run puts the axial
tolerance near 11 um without a calibration (E24 development, `docs/tolerances.md`). The calibration file
holds per-element gains only, which cannot express a position error. This is a missing capability, not
plumbing, so the analysis is frozen unchanged: the sealed set measures that gap blind, together with
everything else.
