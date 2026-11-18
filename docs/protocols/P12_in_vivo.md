# P12. A stimulus-locked recording in vivo

## In plain terms

Everything the method claims rests on one premise: that when part of the brain responds to a
stimulus, its tissue moves by roughly 10 nm, and that ultrasound can see this movement. A
published study measured such movements optically in rats whose whiskers were stimulated, but
nothing yet shows that ultrasound detects them. This protocol is that test: it records
ultrasound from the brain of an anaesthetised rat while a whisker is deflected at irregular
times, and asks whether anything in the tissue moves in step with the stimulus, in the right
place.

Controls, such as a sham stimulus that touches nothing, a different whisker and the same
recording after death, separate a real response from artefacts, and the protocol is not started
before the bench test P11 has shown the instrument to be sensitive enough. A pass would show the
premise once, in one animal, and would need repeating. A failure with clean controls that rules
out any movement above about 4 nm would mean that the movement the appendix builds on is not
there for ultrasound at this scale.

Ultrasound [frames](../GLOSSARY.md#frame-and-block) are recorded from the cortex of an
anaesthetised animal while a stimulus is given at jittered times, and the estimator is asked
whether anything in the tissue moves with the stimulus. Read [`README.md`](README.md) first for
the terms and for how [pass marks](../GLOSSARY.md#gate-g1-g2-and-mark) are fixed, and do not
start before [P11](P11_driven_target.md) has passed and its
[noise floor](../GLOSSARY.md#noise-per-block) meets mark P12-M10. The laboratory's own ethical
approval, anaesthesia and animal care govern everything here; this protocol states only what the
measurement needs.

---

## 1. The claim it can refute

The appendix's whole budget starts from a source term: neural activity
[displaces tissue](../GLOSSARY.md#displacement) by about 12 nm (its section C.6). The paper it
cites for that (Lefebvre et al., *Scientific Reports* 14, 24756, 2024) measured the motion
optically, by holographic imaging of the cortex of anaesthetised rats, and reports for whisker
stimulation a median of 6.7 nm in its text and 8.03 nm in its supplementary table, over 1,638
events, averaged over its whole 3 mm field of view. Nothing in that paper, in the appendix or in
this repository shows that pulse-echo ultrasound sees this motion. The claim under test is the
first link of the chain:

> A displacement of tissue locked to a sensory stimulus, of the order of 10 nm, can be detected
> by ultrasound at 2 MHz, survives the controls below, and sits where the stimulated cortex is.

Everything else the appendix claims (precision,
[depth of recursion](../GLOSSARY.md#ladder-level-and-depth), resolution) presupposes it.

Three things this protocol cannot do. It cannot test the appendix's resolution figures: one
[resolution cell](../GLOSSARY.md#two-way-width-w-resolution-cell) here is 1.08 mm wide and a
rat's whisker field is a few millimetres. It cannot say what moves the tissue. And a null result
is an upper limit only as low as the measured noise floor allows (section 9).

---

## 2. Apparatus and settings

| item | setting | reason |
| --- | --- | --- |
| Animal and stimulus | Anaesthetised adult rat; deflection of one whisker (or one row) by a piezo bender, 2 ms rise, with a second bender placed to move without touching any whisker. Primary somatosensory (barrel) cortex of the opposite hemisphere. | The preparation of the cited paper, so that its 6.7 to 8 nm is the expected size. The second bender is the sham. |
| Acoustic access | First through a craniotomy or thinned skull with the dura intact; through intact skull only after a [feature](../GLOSSARY.md#feature-primitive) has been established without it. | The noise budget puts the electronic floor behind even 2.5 mm of human bone above what this needs unless coded transmission is used. A null through bone would not be interpretable. |
| Scanner, array, transmission | As in P10 and P11: per-channel traces, 2 MHz, [numerical aperture](../GLOSSARY.md#numerical-aperture-na) 0.30 at the depth of the cortex, reached with a water or gel standoff. One element firing at a time or the coded transmission validated in P11. The setting must be exactly the one whose floor P11 measured. | The floor of P11 is the go or no-go figure only at the same setting. |
| Exposure | Mechanical index and derated $`I_{\mathrm{SPTA.3}}`$ of the sequence taken from the scanner's acoustic calibration and recorded; within marks P12-M8 and P12-M9. The thermal index the scanner displays recorded too; brain and skull temperature rise kept under what the laboratory's approval allows. | The limits are those of diagnostic ultrasound. Rats are not patients, but a displacement produced by heating or radiation force is not the one sought. |
| Frames | Continuous, one every 20 ms (one block), 128 firings 125 µs apart starting 3 ms into the block, for the whole recording. | As in P11. Continuous frames let the time course after a stimulus be read, not only one latency. |
| Stimulus timing | Intervals between stimulus onsets drawn independently and uniformly between 150 and 350 ms (mean 250 ms). Onsets are not aligned to block boundaries; the block in which an onset falls is recorded. One recording is 600 s: about 2,400 stimuli. | The 200 ms of jitter must cover the whole cardiac cycle at every stimulus (widen the range if the animal's cycle is longer than 200 ms) and, by accumulation, the respiratory cycle (about 1 s). In simulation, [calibration](../GLOSSARY.md#calibration-pilots-and-the-calibration-error) events in step with a [clutter](../GLOSSARY.md#clutter) harmonic leave 45 dB of clutter over the source; with the jitter spanning the cycle it is 32 dB under it (marks P12-M2, P12-M3). That a stimulus in step with the heart does the same to the [lock-in](../GLOSSARY.md#stimulus-blocks-on-and-off-and-the-lock-in) is an inference from that [run](../GLOSSARY.md#run-configuration-and-hash), not a run of its own. |
| On and off blocks | "On": the first whole block after each onset (its centre is 10 to 30 ms after the onset). "Off": the last whole block before the same onset. Further latencies (blocks 2 to 5 after onset, and 1 to 3 s after) are analysed as secondary, declared here. | Each on block has its own off block 20 to 40 ms earlier: slow drifts, the haemodynamic response of the previous stimuli and temperature cancel in the pair. A response that outlasts 100 ms reaches the next stimulus's off block and biases the reading low; the time course of the secondary latencies shows whether it does. |
| A condition | Five recordings (3,000 s, about 12,000 on/off pairs) with the same stimulus in the same mount. | 12,000 pairs average like 24,000 blocks, close to the appendix's 30,000. A whisker cannot be stimulated in every other 20 ms block as the appendix's arithmetic assumes; this is the nearest feasible schedule. |
| ECG and respiration | Recorded continuously at 1 kHz or more on the scanner's clock. Cardiac phase (0 at the R wave) and respiratory phase (0 at the start of inspiration) computed for every stimulus onset and every block. | [Heartbeat and breathing](../GLOSSARY.md#physiological-motion) move the brain by far more than the signal (commonly put at micrometres; no figure was sourced for this document). The design relies on their phase being uniform at the stimulus; this is tested, not assumed (mark P12-M1). |
| Physiology | Body temperature, anaesthetic level, heart and respiratory rate logged; the recording paused if they leave the range the laboratory sets. | A drifting preparation changes the clutter between conditions. |

---

## 3. Schedule

One session. Three mounts of the array;
"[remount](../GLOSSARY.md#validation-held-out-bootstrap-remount)" means lifting the array and its
standoff off and putting them back by hand without reproducing the position to better than
0.3 mm.

| mount | conditions, five recordings of 600 s each |
| --- | --- |
| 1 | stimulus; sham |
| 2 | stimulus; a different whisker, as far from the first in the whisker pad as possible |
| 3 | stimulus; then, in the same mount without touching the array, post mortem with the stimulus still running |

Thirty recordings: five hours of acquisition. The order of the two conditions in mounts 1 and
2 is decided by a coin before the session and recorded. The null from shuffled labels (section
4) is computed, not recorded.

---

## 4. Controls

| control | what it shows |
| --- | --- |
| **Sham stimulus** | The bender moves, makes its sound and draws its current, and touches nothing. A feature here is acoustic or electrical pickup, or vibration of the mount, not a neural response. |
| **A different whisker** | A real response belongs to a place. The feature's fitted position must move in the direction and by about the distance that the two whiskers' cortical representations are apart; a feature that stays put is not somatotopic. The position is fitted far more precisely than the 1.08 mm cell (P11-M9), which is what makes this a test. |
| **Post mortem, same mount** | Same bender, same vibration, same electronics, no neural activity, no heartbeat. Nothing may be found. It also gives the noise floor of the preparation without physiological clutter. |
| **Three mounts** | The remount test: a feature of the stimulus condition must be found in all three mounts at the same place after the rigid shift between mounts is registered. In simulation this is the test that removes the estimator's own ghosts (features that are residues of real ones). |
| **Shuffled stimulus labels** | The analysis is repeated 200 times per recording with the on/off labels of the pairs exchanged at random within each pair. The distribution of the largest feature found is the recording's own null. The true labelling must exceed all 200; no shuffle may yield a feature that passes validation. |
| **Uniformity of phase** | Mark P12-M1, tested on every recording before any other analysis. |
| **Late latencies** | A response that grows over seconds after the stimulus is the blood's (volume and temperature change the speed of sound: 10 mK over 1 mm reads as 11 nm, `docs/studies/noise_budget.md`, section 9), not a mechanical response of milliseconds. The maps at 1 to 3 s are reported beside the primary one. |
| **Exposure indices** | Recorded for every sequence (marks P12-M8, P12-M9). |

---

## 5. What to record and in what format

Per recording, as described in [`README.md`](README.md):

- **Matrices**: one `asterism-matrix-1` file of 30,000 blocks, `block_s` the block times on the
  scanner's clock, `block_state` 1 for the "on" block of each pair and 0 otherwise, the gate as
  in P11.

- **Sidecar** (`<recording>.csv`), one row per block: block index; recording, mount and
  condition labels (the condition coded so that the analyst cannot tell stimulus from sham);
  pair number (which onset the block belongs to, empty if none) and its role (on, off, or the
  latency in blocks); onset time within the block in ms; cardiac phase and respiratory phase at
  the block's centre, as fractions of a cycle; body temperature in °C; time in s.

- **Stimulus table**: onset times, cardiac and respiratory phase at each onset.

- **Channel data** for the first and last 10 s; the ECG and respiration traces in full.

- **Sheet**: species, weight, anaesthesia; the access (craniotomy, thinned or intact skull, its
  thickness); depth of the cortex below the array; mechanical index, $`I_{\mathrm{SPTA.3}}`$ and
  thermal index of the sequence; the per-block floor measured in P11 at this setting.

---

## 6. The analysis that will be run

Frozen before the session at the commit written on the printout of the pass marks. The analyst
works on coded condition labels; the code is broken only after every recording has its list of
validated features.

1. *Uniformity.* For each recording, the mean resultant length of the cardiac phase at the
   onsets, $`\lvert \text{mean of } \exp(i k \varphi) \rvert`$ for $`k = 1, 2, 3`$, and the same
   for the respiratory phase. A recording that fails mark P12-M1 is not analysed further.

2. *Null.* The [clutter null](../GLOSSARY.md#clutter-null) is learned from the off blocks of the
   recording alone (`docs/ASSUMPTIONS.md`, answer 6), with the number of modes fixed before the
   session (the simulations use 21 for a 60 mm line; the learned-null run behind mark P12-M12
   will say how many a recording of this length supports). It is never learned from on blocks.

3. *Lock-in over pairs.* Mean of (on block − its off block) over the pairs of a recording, then
   over the five recordings of a condition; noise per entry from the scatter of the pairs.

4. *[Peel](../GLOSSARY.md#peel-greedy-peel) and validation.* The estimator with the displacement
   template and the 14 dB [gate](../GLOSSARY.md#evidence-map-and-gate) on each condition; every
   feature through the held-out, bootstrap and remount tests exactly as in P11.

5. *Controls.* Steps 2 to 4 on the sham, the other whisker and the post-mortem condition, and
   on 200 label shuffles per recording.

6. *Direct reading*, as in P11, of the displacement at each validated feature, in nm, with its
   standard error, and its time course over the latencies declared in section 2.

7. *Upper limit*, if nothing is found: the 95 % upper limit on a displacement filling one
   resolution cell at the cortex, from the pair scatter, in nm.

---

## 7. Pass marks

Printed by `python -m asterism.report.protocols`; present values for orientation only.

| mark | measured quantity | rule | present value |
| --- | --- | --- | --- |
| P12-M10 | Go or no-go, before the session: per-block displacement floor measured in P11 at this setting | at most the floor that puts 8.03 nm at five standard errors in 12,000 pairs | 248 nm, fixed by rule |
| P12-M1 | Mean resultant length of cardiac and of respiratory phase at the onsets, harmonics 1 to 3, every recording | at most the value in the row | 0.06, fixed by rule |
| P12-M2, P12-M3 | What events in step with a clutter harmonic cost, without and with jitter (simulated for calibration pilots) | reported: the reason for P12-M1 | simulated +44.6 dB and −31.9 dB |
| P12-M8, P12-M9 | Mechanical index; derated $`I_{\mathrm{SPTA.3}}`$ | at most the regulatory limit | 1.9; 720 mW/cm² |
| P12-M4 | Features per control recording at the gate: sham, post mortem, each shuffle | at most the simulated upper bound: in practice none | 0.018 per recording |
| P12-M7 | Features surviving all three validation tests in any control condition | none | simulated 0 |
| P12-M6 | Share of the stimulus condition's features that pass the held-out test | at least 0.9 | simulated 0.975 |
| P12-M5 | Share of remounts in which a feature of the stimulus condition is found again | at least 0.9: with three mounts, all of them | simulated 0.983 |
| P12-M11 | Clutter removed by the null learned from off blocks | reported beside the simulated value, which is noise-free and an upper bound | simulated 87 dB |
| P12-M12, P12-M13, P12-M14 | The same with noise; features in empty scenes on speckle; depth reached on speckle | as their rows say | pending: runs in progress |

**The result is a pass** if, with P12-M1, P12-M8 and P12-M9 met in every recording: at least one
feature of the stimulus condition passes validation in all three mounts (P12-M5, P12-M6);
no control condition and no shuffle has one (P12-M4, P12-M7); and the feature's position
moves with the whisker. Its displacement in nm is then reported with its error, whatever it is.

---

## 8. Stop and fallback rules

- **Do not start** if P11 has not passed, or if the floor it measured at this setting fails
  P12-M10. Lower the floor first (coded transmission, a craniotomy instead of bone, a longer
  condition), and re-measure it in P11.

- **Stop a recording** if the exposure indices exceed P12-M8 or P12-M9, if the temperature
  limit of the approval is reached, or if the physiology leaves its range.

- **Discard a recording** that fails P12-M1. If two in a row fail, the heart or breathing rate
  has locked to the stimulus rate: change the range of intervals (keeping it wider than one
  cardiac cycle) and note it. Do not repair uniformity by selecting stimuli afterwards.

- **Stop the session** if the first sham condition shows a validated feature. Find the pickup
  with the animal still on the table (bender shielding, mount, ground), then restart the
  condition count.

- **If the post-mortem condition shows a feature**, every feature of the session is suspect
  and the session counts as a failed control, not as a result.

- **Fallbacks**, to be declared before the session, never after: a higher frequency array with
  the same numerical aperture (smaller cell, more backscatter, less depth); several whiskers
  moved together (a larger active region); electrical stimulation of the cortex, which in the
  cited paper moved tissue by 90 to 190 nm, as a positive control for the instrument in vivo.

---

## 9. What a pass and a fail would mean

- **Pass.** A stimulus-locked displacement of tissue is visible to ultrasound in vivo and has
  a place. That is the method's first premise, shown once, in one animal, through a craniotomy.
  It is not the appendix: its size replaces the 12 nm, its noise replaces the 8 nm, and the
  [aggregate signal-to-noise ratio](../GLOSSARY.md#signal-to-noise-ratio-snr-and-aggregate-snr-ρ)
  that results is what every simulated claim has to be re-read at. It needs repeating in further
  animals before anything is built on it.

- **Fail with a feature in the controls.** An artefact was found, not a response. The session
  says nothing about the claim; the protocol's controls did their work.

- **Fail with clean controls and a low floor.** Nothing above the 95 % upper limit moves with
  the stimulus within one resolution cell. If that limit is below about 4 nm (half the paper's
  median), the displacement the appendix builds on is not there for ultrasound at this scale:
  either it is confined to a region much smaller than the cell (an 8 nm displacement of a
  0.1 mm region fills a tenth of the cell's width and a twentieth of its thickness), or it is
  not along the beam, or the optical measurement saw something ultrasound does not. Each of
  these refutes the source term as the appendix uses it.

- **Fail with clean controls and a floor that could not have seen 8 nm.** Inconclusive. Report
  the upper limit; it is the only number the session produced.

- **A feature that does not move with the whisker, or appears only at late latencies.** Not the
  claimed response: a global or a vascular effect. Reported as such.
