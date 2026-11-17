# data/external

Fetched, not committed (see .gitignore). `python -I data/external/fetch.py` downloads the one
public deposit there is and unpacks it; the search behind it is in `docs/gamma_data_search.md`.

- "Lefebvre" and "Blodgett" in the appendix are one paper (first and last author): Lefebvre,
  Rodriguez, Bar-Kochba, Steiner, Mirski, Blodgett, "High-resolution transcranial optical
  imaging of in vivo neural activity", Sci. Rep. 14, 24756 (2024),
  doi:10.1038/s41598-024-70876-8. Its deposit is the journal supplement: three files, 27 MB.
- What is in it: seven RMS-velocity maps after epidural electrical stimulation, 91-95 pixels
  of 30 um, every pixel an average over a 0.5 mm sliding disc. They cannot give the contrast
  decay per level: the averaging removes everything under about 0.5 mm and the field of view
  is 2.7 mm. `asterism.metrics.gamma` refuses all seven, so
  `data/derived/gamma_estimate.json` keeps `measured_from_spectrum: null`.
- The appendix's 12 nm median is not in that paper: its text gives 6.7 nm for whisker
  stimulation and its Fig. 5 table 8.03 nm for the same events.
