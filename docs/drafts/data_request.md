# Draft: a data request to the corresponding author of Sci. Rep. 14, 24756 (2024)

**Status: a draft for the repository owner to read, change and send. Nothing has been sent, to
anyone, by the track that wrote it.** Square brackets are placeholders for the sender.

## Before sending

- The paper: A. T. Lefebvre, C. L. Rodriguez, E. Bar-Kochba, N. E. Steiner, M. Mirski,
  D. W. Blodgett, "High-resolution transcranial optical imaging of in vivo neural activity",
  *Scientific Reports* 14, 24756 (2024), doi:10.1038/s41598-024-70876-8.
  `docs/studies/gamma_data_search.md` records D. W. Blodgett as corresponding author; take the current
  address, and the right form of address, from the article page, not from memory.
- Every number in the letter is in this repository: the two medians and the table's quartiles
  in `data/derived/displacement_inputs.json` and `docs/studies/gamma_data_search.md` (section 1); the
  pixel and field-of-view figures in section 5 of the same document; the stray cell in its
  section 2. Check them against the supplement once more before sending; a request that
  misquotes the authors' own table will not be answered.
- The paper's licence is CC BY-NC-ND 4.0 and its data statement says everything is in the
  manuscript or the supplement. The letter therefore asks a favour, not for something owed, and
  offers terms. Decide before sending whether the intended use is non-commercial, and say so
  truthfully in the second paragraph.
- Keep it to one screen. The technical detail is in the numbered list so that it can be
  forwarded to whoever holds the files.

## The letter

**Subject:** Question about the data behind "High-resolution transcranial optical imaging of in
vivo neural activity" (Sci. Rep. 14, 24756)

Dear Dr Blodgett,

I am writing about your paper with A. T. Lefebvre and colleagues on holographic imaging of
tissue deformation during neural activity. [One sentence: who the sender is and where.] We are
testing, so far only in simulation, whether displacements of the size you report could be
located by ultrasound, and your measurements are the only in vivo numbers our work rests on. We
have used the supplementary workbook and figure code, for which thank you; they are unusually
complete.

[One sentence on the nature of the work: academic or commercial, and that there is no competing
experiment.] I would like to ask whether some of the underlying data could be shared, and one
question about a number.

1. **Per-pixel data behind the maps.** The maps in the supplement (the sheets for Fig. 2d and
   Fig. 4c) are RMS velocity computed with a 0.5 mm sliding window. Would the per-pixel
   velocity or displacement before that averaging, or the phase data it was computed from, be
   available for those recordings?
2. **The whisker-evoked data.** For the whisker experiments the region of interest was the
   whole field of view, so the supplement holds no map of that response. If per-pixel data
   exist for any of those 1,638 events, or event-averaged maps, they are what we would most like
   to see: whether the response is uniform over the 3 mm field or concentrated in part of it
   decides how visible it would be to an instrument with a coarser beam.
3. **What would be informative.** Our question is how the amplitude of the response changes
   with spatial scale, from about 1 mm down to about 20 µm. Covering that whole range would
   need pixels of 11 µm or finer over 11.6 mm or more, which we understand is beyond the
   system you describe. Data at your 30 µm resolution over the 3 mm field would still tell us
   a great deal: the spatial extent of the response, its amplitude at scales from roughly a
   quarter to half a millimetre, and whether it looks like a few sharp-edged regions or like a
   broadband texture. Anything coarser than the published maps we already have.
4. **A question about the whisker median.** The text gives a median displacement of 6.7 nm
   for wS1 activation. The table behind Fig. 5 in the supplementary workbook gives, for the
   whisker paradigm with n = 1,638, a median of 8.03 nm (mean 9.10 nm, quartiles 6.48 to
   11.01 nm). Are these two different quantities (a different selection of events, a different
   filter, a different definition of the displacement), and which should be cited for the
   evoked displacement?

Any format is fine. We would not redistribute the data, would cite the paper and acknowledge
you as you prefer, would send you our analysis and its results before using them anywhere, and
are glad to sign whatever agreement your institution requires. If the answer is simply that
the data cannot be shared, an answer to the fourth point alone would already help us.

One small thing you may wish to know: in the workbook's sheet "Fig3c", cell C705 contains the
text "0.521059393882751+C700" rather than a number.

Thank you for your time, and for the paper.

With best regards,

[Name]
[Position, organisation]
[Email address]

## What each answer would change here

| if they share | this repository gains |
| --- | --- |
| per-pixel maps at 30 µm over 3 mm | a first measured contrast ratio between scales, for the coarsest two or three of the six levels the simulations use; the finer levels remain an extrapolation and `metrics/gamma.py` will say so |
| whisker-evoked maps | the spatial extent of the source term, which the tissue reading (`docs/ASSUMPTIONS.md`, answer 3) needs and nothing gives: an 8 nm displacement over 3 mm and over 0.2 mm are different signals for a 1 mm cell |
| only the answer about 6.7 and 8.03 nm | which height `data/derived/displacement_inputs.json` should carry as its headline (the two are 1.6 dB apart; the appendix's 12 nm is 3.5 dB above the table's) |
| nothing | no change: the height stays 8.03 nm with 6.7 nm beside it, and gamma stays unmeasured |
