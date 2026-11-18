# Protocols for the steps this repository cannot run

## In plain terms

The method tested in this repository claims that ultrasound can map where brain tissue moves by
about 10 nm when a stimulus arrives, far more precisely than the width of the ultrasound beam.
Everything the repository has established about that claim is simulated: there is no scanner
behind it. This folder holds the three laboratory experiments that would test it on real
hardware: a thin wire moved behind a piece of skull (P10), a small target in a tissue-like block
moved by amounts from 100 nm down to 1 nm while a laser measures the true motion (P11), and a
recording from an anaesthetised animal while a stimulus is given (P12).

What counts as a pass is fixed before any recording exists, by the simulations or by stated rules
and regulations, and the animal recording is not to be made unless P11 has passed. Passing all
three would be the first evidence from a real instrument that the method's premises hold, though
not that the appendix's numbers are right. If P11 shows that the instrument does not read
nanometre steps in proportion to their size, or stops gaining from longer averaging, no animal
should be used.

Written for an experimentalist with a research ultrasound scanner who has not read this
repository. Everything this repository has established is simulated: there is no scanner and no
private data behind it. Three steps of its plan therefore exist only as the protocols in this
folder. They are written so that a laboratory can follow them without the rest of the
repository, and so that what counts as a pass is fixed before any recording exists.

| protocol | what is done | what it can refute |
| --- | --- | --- |
| [P10](P10_skull_in_path.md) | A wire is stepped 0.1 mm at a time behind an ex vivo skull or a skull phantom. | That a skull acts as one fixed gain per element over a region large enough to calibrate; that a point target stays "rank one" inside a short [range gate](../GLOSSARY.md#range-gate); the [loss](../GLOSSARY.md#aberration-and-insertion-loss) the noise budget assumes. |
| [P11](P11_driven_target.md) | An inclusion in a [speckle](../GLOSSARY.md#speckle) phantom is driven from 100 nm down to 1 nm, with a laser vibrometer as the truth. | That the method reads a [displacement](../GLOSSARY.md#displacement) of a few nanometres linearly; that its noise is the thermal noise the budget predicts; that averaging gains the square root of the number of [blocks](../GLOSSARY.md#frame-and-block) for ten minutes; that nothing appears in controls. |
| [P12](P12_in_vivo.md) | A stimulus-locked recording in an anaesthetised animal, with five kinds of control. | That a stimulus-locked displacement of the size the appendix assumes is visible to ultrasound at all. |

## What is being tested

The method under test ("Asterism", `docs/ASTER_Appendix_C.pdf`) claims that ultrasound can map
where in the cortex tissue moves by about 10 nm when a stimulus arrives, to a precision far
below the width of the ultrasound beam. Five terms recur in all three protocols.

**The [transmit-receive matrix](../GLOSSARY.md#transmit-receive-matrix).** One element of the
array fires and every element records the echo; this is repeated for every element (full-matrix
capture). Each recorded trace is reduced to one complex number: its Fourier component at the
transmit frequency inside a **range gate**, a window in time that selects a range of depth. The
numbers form a matrix with one row per transmitting element and one column per receiving
element. One matrix is a **frame**; frames are taken every 20 ms (a **block**).

**Rank one.** The matrix of a single point target is the product of a column and a row: each
entry is (how the transmitting element sees the target) × (how the receiving element sees it).
Such a matrix has one non-zero singular value. A skull that multiplies each element's signal by
a fixed complex number (a **[screen](../GLOSSARY.md#skull-screen-per-element-gain)**) leaves it
rank one; the method relies on this. The ratio of the second to the first singular value
measures how far a measured matrix is from it.

**The [lock-in](../GLOSSARY.md#stimulus-blocks-on-and-off-and-the-lock-in).** The stimulus is on
in some blocks and off in others. The quantity analysed is the mean matrix of the on blocks minus
the mean matrix of the off blocks.

**The estimator.** It removes from that difference a subspace reserved for slow
[physiological motion](../GLOSSARY.md#physiological-motion) (the
**[clutter null](../GLOSSARY.md#clutter-null)**), finds the strongest
[feature](../GLOSSARY.md#feature-primitive) left, fits its position, subtracts it, and repeats
("[peeling](../GLOSSARY.md#peel-greedy-peel)"). It stops when nothing exceeds the
**[gate](../GLOSSARY.md#evidence-map-and-gate)**: 14 dB, that is five times the standard
deviation of the noise. A feature is kept only if it passes three
**[validation tests](../GLOSSARY.md#validation-held-out-bootstrap-remount)**: it is predicted in
receive channels withheld from the fit (held-out), it reappears when the blocks are resampled
(bootstrap), and it is found at the same place after the array is taken off and put back
(remount).

**Displacement from [phase](../GLOSSARY.md#phase).** Tissue that moves by $`u`$ along the beam
changes the phase of its echo by $`4\pi u/\lambda`$; at 2 MHz ($`\lambda = 770`$ µm) 12 nm is
$`2\times10^{-4}`$ rad. `docs/studies/noise_budget.md` derives the noise of that reading and
estimates it from published numbers.

## Order, and why

P10 comes first because it needs only a wire and a piece of bone, and because both later
protocols depend on its answer: how large a region one
[calibration](../GLOSSARY.md#calibration-pilots-and-the-calibration-error) serves, how long the
range gate has to be, and how much signal the skull leaves. P11 is second because it is the only
one with a known truth: it tells whether the instrument reads nanometres at all, and it measures
the [noise floor](../GLOSSARY.md#noise-per-block) that decides whether P12 is worth an animal
([mark](../GLOSSARY.md#gate-g1-g2-and-mark) P12-M10). P12 is last. Do not run it if P11 has not
passed.

## How a pass mark is fixed

No pass mark in these documents is a typed number. Each is an identifier (for example
`P10-M4`) that points to a row of [`marks.yaml`](marks.yaml). The row names the simulation the
number comes from, where the number is in that simulation's output, and the rule that turns it
into a bound. The command

    PYTHONPATH=src python -m asterism.report.protocols

prints every mark with its present number, reading the newest
[run](../GLOSSARY.md#run-configuration-and-hash) of each simulation. A mark reads `pending` when
its simulation has not been run yet (several are in progress; the places are kept), `fixed` when
it is set by a regulation or by a rule stated in the row, and `superseded` when the run it was
written against has been replaced, in which case the command fails until someone has read the
replacement and decided whether the mark stands.

Before the first recording of a protocol: run that command, print its output, and write the
commit hash of this repository (`git rev-parse HEAD`) on the printout. That printout is the set
of pass marks for the recording. Marks that are still `pending` on that day do not apply to it.

## What to deliver

Each protocol asks for three things per recording.

1. **The matrices**, in the format `asterism-matrix-1` (class `MatrixRecording` in
   `src/asterism/io/recording.py`, on the branch `track/recordings` at the time of writing): one
   `.npz` file with exactly two entries. `matrices` is a complex array of shape
   (blocks, $`M`$, $`Q`$). `header` is a JSON dictionary restricted to these fields: `format`,
   `f0_mhz` (the frequency each entry is the Fourier component at), `c_m_s` (sound speed to read
   the geometry with), `tx_positions_um`, `tx_normals`, `rx_positions_um`, `rx_normals` (element
   positions, $`(M, 3)`$ and $`(Q, 3)`$, and unit normals), `gate_us` (start and stop of the range
   gate after the transmit), `gate_about_um` and `gate_length_us` (for a gate that follows one
   point's echo), `taper`, `block_s` (time of each block), `block_state` (0 or 1 per block: the
   lock-in reference), `dead_tx`, `dead_rx`, `unit`, `source`.

   The format refuses any other field. That is deliberate: a simulated
   [rehearsal](../GLOSSARY.md#blind-rehearsal-p08) goes through the same format, and it must not
   be able to carry the truth.

2. **A sidecar table**, one row per block, comma-separated, for everything the format does not
   name: the protocols list the columns. (The format has no place for a drive amplitude, an
   ECG phase or a temperature. Whether it should is a question for its authors; until then the
   sidecar holds them.)

3. **The channel data** the matrices were made from (sampled traces indexed frame, firing,
   channel, sample, with the sampling rate, the time of the first sample after each firing, and
   which element each channel is: `RawRecording` in the same file), for at least the first and
   last ten seconds of every recording. The gate-length analysis of P10 needs all of it.

## What a pass and a fail mean, taken together

A pass of all three would be the first evidence from an instrument, rather than from a
simulation of one, that the method's premises hold. It would not confirm the appendix's
numbers: the simulations already refute several of them (`docs/FINDINGS.md`), and the noise budget
puts the electronic noise above the floor the appendix assumes.

A fail is informative in proportion to how early it comes. P10 failing in the way the
simulation predicts (one screen holds over a third of a
[resolution cell](../GLOSSARY.md#two-way-width-w-resolution-cell), not over one) means the
calibration scheme of the appendix does not work as written and a finer one is needed; it does
not end the method. P11 failing on linearity or on averaging ends the claim that nanometres can
be read this way with this instrument, and no animal should be used. P12 failing after P11
passed, with the measured noise floor low enough to have seen the displacement the appendix
assumes, is a measured upper limit on that displacement and refutes the source term the whole
budget rests on.

A result that neither passes nor fails cleanly (a control that could not be run, a floor too
high to decide) is reported as inconclusive, with the reason. It is never rounded to a pass.

## Out of scope here

The blind rehearsal (simulated recordings in the same format, analysed by someone who does not
know what was planted) is a separate step. Ethical approval, anaesthesia and animal care in P12
are the laboratory's own; the protocol states only what the measurement needs.
