# gamma from deposited maps: what exists, and what it could establish

Track `gamma`, 2026-11-17. Companion code: [`src/asterism/metrics/gamma.py`](../../src/asterism/metrics/gamma.py)
(estimator and command line), [`data/external/fetch.py`](../../data/external/fetch.py) (the deposit),
[`experiments/probes/gamma_probe.py`](../../experiments/probes/gamma_probe.py) (every number quoted
below), [`tests/test_gamma.py`](../../tests/test_gamma.py).

## In plain terms

Aster's appendix pictures the brain's movement as levels of ever finer detail, each half the size
of the one above, and assumes that each level is weaker than the one above by a fixed factor,
$`\gamma`$ (gamma). Every claim about the finest detail the method can reach depends on that
factor, and the project has no measured value for it. The appendix says $`\gamma`$ can be read
today, at no cost, from published maps of tissue movement that it attributes to
"Lefebvre/Blodgett".

This study found that those are the first and last authors of one 2024 paper, whose only public
deposit is the journal's supplement, holding seven maps of the response. Those maps cannot give
$`\gamma`$: every point in them is an average over a disc 0.5 mm wide, they are under 3 mm across,
and they show a velocity statistic after electrical stimulation rather than the movement itself.
In practice $`\gamma`$ remains an assumption, and section 5 sets out what a map would need to
settle it: detail resolved to 7.5 µm or finer, over at least 11.6 mm, showing the displacement of
a physiological response.

---

## The claim and the answer

Appendix C, the document that sets out Aster's claims, says this about $`\gamma`$, the
[contrast decay per level](../GLOSSARY.md#contrast-decay-per-level-γ), in its section C.7.1:

*"Contrast decay per recursion level — sets $`\ell_{\max}`$ and hence the discovery floor.
Extractable today from the deposited Lefebvre/Blodgett maps (spatial power spectrum of the neural
response). Zero cost."*

Here $`\ell_{\max}`$ is the deepest level the method can reach, and the
[discovery floor](../GLOSSARY.md#discovery-floor) is the finest scale it reaches. A spatial power
spectrum says how the strength of a pattern is spread over sizes; the idea is to read $`\gamma`$
from how that strength falls from one size to the next.

**Answer.** One public deposit exists and it cannot give $`\gamma`$. "Lefebvre" and "Blodgett" are
the first and last authors of one paper, and its deposit is the journal supplement: seven maps of
RMS (root-mean-square) velocity after electrical stimulation, 2.7–2.9 mm across, every pixel an
average over a 0.5 mm disc. The estimator refuses a number on each of them, with or without being
told about the disc.

`data/derived/gamma_estimate.json` is unchanged and `measured_from_spectrum` stays `null`. What
was built is the tooling, and section 5 says what a map would have to be. In practice every floor
that depends on $`\gamma`$ still rests on an assumed value.

Statements below are marked **[read]** (I read it in the source named), **[run]** (a command in
section 6 produced it), **[derived]** (arithmetic, not a measurement) or **[not confirmed]**.

---

## 1. The papers behind "Lefebvre" and "Blodgett"

The appendix gives no title, DOI or journal; it says "rat (Sprague-Dawley), Lefebvre 2024" (C.6)
and "the deposited Lefebvre/Blodgett maps" (C.7.1; E.2 refers back to "the deposited maps").

| | |
| --- | --- |
| Article | A. T. Lefebvre, C. L. Rodriguez, E. Bar-Kochba, N. E. Steiner, M. Mirski, D. W. Blodgett, "High-resolution transcranial optical imaging of in vivo neural activity", *Scientific Reports* **14**, 24756 (2024). Published 2024-10-21. **[read: Crossref, Europe PMC]** |
| Identifiers | doi:[10.1038/s41598-024-70876-8](https://doi.org/10.1038/s41598-024-70876-8), PMID 39433766, PMCID PMC11493950 |
| Licence | CC BY-NC-ND 4.0 (Crossref licence field and the article's own statement) **[read]** |
| Preprint | Same authors, "High-resolution label-free transcranial imaging of *in vivo* neural activity via interferometric measurement of tissue deformation", bioRxiv, 2023-10-08, doi:[10.1101/2023.10.05.561052](https://doi.org/10.1101/2023.10.05.561052), CC BY-NC-ND 4.0; no supplementary files and no data statement on the preprint page **[read]** |
| Group | Johns Hopkins Applied Physics Laboratory (Blodgett is corresponding author; DARPA N3 programme per the APL release of 2024-11-14) **[read]** |

What the article says that matters here **[read: full text XML from Europe PMC, sha256 `2b520d5a…f583b`]**:

- Animals: "Sprague-Dawley male rats (325–450 g; Charles River)".

- Method: digital holographic imaging (DHI, an optical method) of tissue velocity;
  [displacement](../GLOSSARY.md#displacement) by integrating velocity. Two systems: 780 nm (3 mm
  coherence length, about 1 mm depth resolution, 1550 Hz, camera pitch 4.8 µm) and 1310 nm
  (50 µm coherence length, about 16 µm depth resolution, 1980 Hz, camera pitch 15 µm).
  256 × 256 pixels, 3 mm beam, "intrinsic spatial resolution of approximately 30 µm".

- Sensitivity comes from averaging over a region of interest (ROI): "the ROI was defined as a
  circle with a 0.5 mm diameter. Full-field maps for FES data were computed with overlapping
  ROIs shifted by one pixel via spatial convolution." (FES is the electrical stimulation.) For
  the whisker and seizure data "the ROI was defined as a circle encompassing the field-of-view":
  there is no map of the whisker response at all.

- Displacements: "ranged from a median of 6.7 nm with wS1 activation to 5.9 µm with ictal
  discharges" (wS1: the whisker region of the primary somatosensory cortex; ictal: during a seizure); 91.2, 140.9 and
  190.2 nm for electrical stimulation at 0.25, 0.5 and 0.75 mA.

- Spatial extent of the electrically evoked response: 0.1 to 0.5 mm. The sensing depth
  (about 1 mm) is "greater than the activation length ... resulting in a blurred response".

- No spatial power spectrum, spatial correlation function or structure function appears
  anywhere in the article or its supplement. The only spectrum is temporal (Fig. S4). In
  practice the spectrum C.7.1 speaks of has to be computed from the maps; the paper offers none.

**"Blodgett" is not a second source [not confirmed, but nothing else was found].** The other
records by this group are a 2018 proceedings paper (D. W. Blodgett et al., "Brain imaging for
neural tissue health assessment", Proc. SPIE 10639, doi:10.1117/12.2305789), a 2020 conference
presentation (doi:10.1117/12.2548582), a 2025 review (*Neurotherapeutics* 22, e00520,
doi:10.1016/j.neurot.2024.e00520) and two 2026 items on cardiac monitoring
(doi:10.64898/2026.09.04.749131, doi:10.1117/12.3079753). None has a data record in DataCite,
Zenodo, Figshare or Dryad.

The SPIE 2018 page returned nothing to the fetch tool and Crossref holds no abstract for it, so
its content is unread. `data/external/README.md` lists "Lefebvre 2024" and "Blodgett maps" as two
sources; on this evidence they are one.

**The 12 nm median is not in the paper [run].** C.6 says "12 nm is the median; rat
(Sprague-Dawley), Lefebvre 2024". The text has no "12 nm". The deposited table behind Fig. 5
gives, per paradigm: whisker (wS1) $`n = 1638`$, median **8.03 nm** (mean 9.10, quartiles
6.48–11.01); electrical stimulation 91.26, 140.91, 190.25 nm; ictal 5897 nm.

The article's 6.7 nm and its own table's 8.03 nm for the same 1638 events do not agree with each
other, and neither is 12. `constants.py` already carries 6.7 nm as `IN_VIVO_EVOKED_MEDIAN`; where
12 nm comes from I could not establish. In practice the 12 nm median the appendix quotes cannot be
traced to the paper it cites.

---

## 2. What is deposited

Data availability statement, in full: "All data, code, and materials are available in the
manuscript or the supplementary materials." **[read]** So the deposit is the supplement:

| file | bytes | sha256 | content |
| --- | --- | --- | --- |
| `41598_2024_70876_MOESM3_ESM.xlsx` | 6 891 987 | `0c579fa8f7703f773e04a3916341ed220fecd509639da68ff7fbf7f8a7fc9595` | "Supporting_Data": one sheet per sub-figure, 19 sheets |
| `41598_2024_70876_MOESM2_ESM.zip` | 19 821 477 | `6627403003a01c64f3b1bb271643190426ebbdd65f55d2512104f29d2c11aa13` | Movies S1–S3 (`.mov`, 6–7 MB each) and `Generate_Figures.m` |
| `41598_2024_70876_MOESM1_ESM.docx` | 343 173 | `c4c8b3469fac1cdd7ebb9b7157d769bcfaf3005ff4119d4440a5f495a4ddb68f` | supplementary text, Figs S1–S4, legends |

- URL: `https://static-content.springer.com/esm/art%3A10.1038%2Fs41598-024-70876-8/MediaObjects/<file>`;
  mirror at EBI BioStudies, accession S-EPMC11493950,
  `https://ftp.ebi.ac.uk/pub/databases/biostudies/S-EPMC/950/S-EPMC11493950/Files/<file>`
  (same sizes) **[run]**. No credentials. `data/external/fetch.py` holds the same checksums
  and verifies them.

- Licence of the supplement: none stated separately; presumably the article's CC BY-NC-ND 4.0
  **[not confirmed]**. NC and ND (the licence's non-commercial and no-derivatives terms) bear on
  redistribution and on commercial use; `fetch.py` downloads to a git-ignored directory and
  redistributes nothing. Whether Lucen's use is "non-commercial" is not for this track to decide.

- No repository record: DataCite, Zenodo, Figshare, Dryad and OSF have nothing by these
  authors on this subject, and nothing that cites either DOI (section 4). No raw holograms,
  no per-pixel phase or displacement, no data "on request" clause.

Maps in the workbook **[run: `fetch.py`]**, all sampled at 0.03 mm, all computed "using a 0.5 mm
diameter sliding window":

| sheet (published figure) | array | quantity | condition |
| --- | --- | --- | --- |
| `Fig2d` (Fig. 2d) | 3 × (91 × 91) | RMS velocity, µm/s | epidural electrical stimulation (FES) at 0.25, 0.50, 0.75 mA, exposed cortex, 780 nm system (about 1 mm sensing depth) |
| `Fig3c` (Fig. 4c) | 4 × (95 × 95) | RMS velocity, Z-score against pre-stimulus | FES through the intact skull at imaging depths −0.3, 1.0, 2.0, 3.0 mm, stimulus-locked average of 30 events |
| `Fig2b`, `Fig3b`, `Fig4b` | 91 × 91, 95 × 95, 96 × 93 | image magnitude | background images, not responses |

The workbook numbers its sheets as the preprint did (sheet `Fig3*` is the published Fig. 4,
sheet `Fig4*` the published Fig. 3). Cell `C705` of sheet `Fig3c`, inside the 3.0 mm map, holds
the text `0.521059393882751+C700`; `fetch.py` writes it as NaN and lists it. The other sheets
are time series and per-event scalars. The movies are the same 0.5 mm-window velocity maps
through time, on a 0.25 mm grid, as rendered video.

---

## 3. Can any of it support a spectrum from 1 mm down to tens of µm?

No. To measure $`\gamma`$ the estimator splits a map into bands, each holding the part of the
pattern at one size and named by its wavelength (the repeat length of that part); neighbouring
bands are an octave, a factor of two, apart. Item by item:

| item | scales it could speak for | why not more |
| --- | --- | --- |
| RMS-velocity maps, exposed cortex (3) | none, on the estimator's rule (below); at face value three bands at 120, 240, 480 µm wavelength | every pixel is a 0.5 mm average, so nothing under about 0.5 mm is tissue; the field of view is 2.73 mm, so nothing over about 0.35 mm wavelength can be averaged over enough of the map; the two limits cross |
| RMS-velocity maps through skull (4) | the same | the same; and they are Z-scores of a stimulus-locked average |
| Movies S1–S3 | none | 0.5 mm window on a 0.25 mm grid (about 11 × 11 independent points), colour-mapped compressed video |
| Magnitude images | not a response | speckle and vasculature of the reflectance image |
| Per-event scalars (Fig. 5 etc.) | none | no spatial coordinate |

And four things would remain wrong even if the maps were finer **[read / derived]**:

1. **Observable.** They are RMS velocity over a time window, a positive statistic that folds
   the noise floor in, not displacement.

2. **Stimulus.** The mapped response is to epidural current at 0.25–0.75 mA, whose spread
   (0.1–0.5 mm, the article's own figure) sets the pattern. The physiological (whisker)
   response has no map: its ROI was the whole field of view.

3. **Projection.** The 780 nm maps integrate over about 1 mm of depth. A map integrated
   through a depth larger than the scale has $`H + 1/2`$, i.e. $`\gamma`$ smaller by $`\sqrt{2}`$
   than a slice of the same field **[derived]**. Here $`H`$ is the power with which a field's
   contrast grows with scale, so that a texture has $`\gamma = 2^{-H}`$ (section 5).

4. **Native data would not rescue it.** The instrument's resolution is 30 µm over a 3 mm
   beam, and per-pixel phase is noise-dominated (that is what the 0.5 mm ROI is for). At 30 µm
   resolution the shortest wavelength a map can speak for is 180 µm (six resolutions) and the
   longest a 2.73 mm map can average is 341 µm: one octave band.

What the estimator returns on the seven maps **[run: `gamma_probe.py --maps`]**:

| map | default | most bands the map allows (`--margin 0.5`) | told the window is 0.5 mm (`--resolution-um 500`) | band contrast at 120 / 240 / 480 µm | ratios finer/coarser |
| --- | --- | --- | --- | --- | --- |
| FES 0.25 mA, exposed [µm/s] | refused: 2 bands, 4 needed | refused: 3 bands | refused: 0 bands; ladder reached 0 % | 0.138 / 0.197 / 0.300 | 0.70 / 0.66 |
| FES 0.50 mA, exposed [µm/s] | refused: 2 bands | refused: 3 bands | refused: 0 bands; 0 % | 0.163 / 0.296 / 0.767 | 0.55 / 0.39 |
| FES 0.75 mA, exposed [µm/s] | refused: 2 bands | refused: 3 bands | refused: 0 bands; 0 % | 0.178 / 0.406 / 1.11 | 0.44 / 0.36 |
| through skull, −0.3 mm [Z] | refused: 2 bands | refused: 3 bands | refused: 0 bands; 0 % | 0.0942 / 0.0902 / 0.0986 | 1.04 / 0.91 |
| through skull, 1.0 mm [Z] | refused: 2 bands | refused: 3 bands | refused: 0 bands; 0 % | 0.0663 / 0.0707 / 0.101 | 0.94 / 0.70 |
| through skull, 2.0 mm [Z] | refused: 2 bands | refused: 3 bands | refused: 0 bands; 0 % | 0.115 / 0.152 / 0.240 | 0.76 / 0.63 |
| through skull, 3.0 mm [Z], text cell filled | refused: 2 bands | refused: 3 bands | refused: 0 bands; 0 % | 0.111 / 0.134 / 0.227 | 0.82 / 0.59 |

**The ratios in the last column are not $`\gamma`$ and must not be quoted as one.** All three
bands lie inside the averaging window, and a window has a scaling of its own **[run]**: white
noise (random values with no spatial pattern) averaged over the same disc reads 0.74, 0.70, 0.61
between the same bands (a disc's rim is an edge, and an edge reads $`2^{-1/2}`$), and a red
Gaussian field (one whose contrast grows with scale; $`H = 0.5`$, true $`\gamma = 0.71`$) through
it reads 0.26, 0.21, 0.28.

The deposited maps sit between those two. That they do is expected of a sharp-edged window
sliding over noisy pixels; it has not been shown that this is the cause **[not confirmed]**.

---

## 4. What was searched (2026-11-17)

Web search (the tool is US-only), exact strings:

1. `Scientific Reports 2024 s41598-024-70876-8` — no hit on the DOI.
2. `Lefebvre 2024 neural tissue displacement rat Sprague-Dawley nanometer digital holographic imaging whisker` — found the article, the preprint, the 2018 SPIE paper and two APL patents (US 10,413,186; US 11,733,650).
3. `Blodgett digital holographic imaging neural activity tissue deformation Johns Hopkins APL data available` — the same, plus the APL release of 2024-11-14.
4. `"High-resolution transcranial optical imaging of in vivo neural activity" Lefebvre Scientific Reports 2024 PMC data availability` — bibliographic pages only.
5. `Johns Hopkins APL digital holographic imaging neural tissue deformation dataset public release raw holograms Lefebvre Blodgett 2025 2026` — no dataset.
6. `"Blodgett" "Brain imaging for neural tissue health assessment" SPIE 10639 2018 holographic displacement map` — the SPIE record only.

Pages and records read: Crossref `works/<doi>` for the seven DOIs above; Europe PMC search,
full-text XML and data links for PMC11493950; the bioRxiv full text and its
supplementary-material tab; the APL release
(`jhuapl.edu/news/news-releases/241114-noninvasive-brain-computer-interface`: "Tissue
deformation is only tens of nanometers in height", no data link); EBI BioStudies
S-EPMC11493950. Not readable by the tools: `nature.com/articles/s41598-024-70876-8` (cookie
redirect), `pmc.ncbi.nlm.nih.gov/articles/PMC11493950` (reCAPTCHA), the SPIE page for
10.1117/12.2305789 (empty). The article was read through Europe PMC instead.

Repository APIs, exact queries and results:

| repository | query | result |
| --- | --- | --- |
| DataCite `api.datacite.org/dois?query=` | `creators.name:Lefebvre AND creators.name:Blodgett` | 0 |
| | `creators.name:Blodgett AND (holographic OR holography)` | 0 |
| | `creators.name:Lefebvre AND (holographic OR holography) AND (neural OR brain OR cortex)` | 2, both unrelated arXiv texts |
| | `"digital holographic imaging" AND (neural OR cortex OR brain) AND (displacement OR deformation OR velocity)` | 0 |
| | `relatedIdentifiers.relatedIdentifier:"10.1038/s41598-024-70876-8"` | 0 |
| | `relatedIdentifiers.relatedIdentifier:"10.1101/2023.10.05.561052"` | 0 |
| | `"neural tissue" AND deformation AND (holographic OR interferometric) AND dataset` | 1, unrelated |
| | `"High-resolution transcranial optical imaging"` | 0 |
| Zenodo `zenodo.org/api/records?q=` | `creators.name:Blodgett AND holographic` | 0 |
| | `"10.1038/s41598-024-70876-8"` | 0 |
| | `Lefebvre Blodgett holographic`; `"digital holographic imaging" neural tissue deformation`; `"transcranial optical imaging" "neural activity" holographic`; `neural tissue displacement map nanometer interferometric cortex in vivo` | free-text OR matches in the thousands; nothing by these authors or on this measurement in the first 15 of each |
| Dryad `datadryad.org/api/v2/search?q=` | `Lefebvre Blodgett holographic`; `digital holographic imaging neural tissue deformation`; `transcranial optical imaging neural activity tissue deformation` | 0, 0, 0 |
| Figshare `api.figshare.com/v2/articles/search` | `Lefebvre Blodgett holographic`; `"High-resolution transcranial optical imaging of in vivo neural activity"`; `:doi: 10.1038/s41598-024-70876-8` | 0, 0, 0 |
| | `"digital holographic imaging" neural tissue deformation` | the 15 most recent uploads, unrelated |
| OSF | `api.osf.io/v2/search/?q=…` | HTTP 404 (endpoint gone) |
| | `api.osf.io/v2/nodes/?filter[title]=` `holographic neural`; `tissue deformation neural`; `digital holographic imaging` | 0, 0, 0 |
| Europe PMC | `AUTH:"Blodgett DW" AND (holograph* OR "tissue deformation" OR "neural")`; `AUTH:"Lefebvre AT"`; `CITES:39433766_MED` | the article, the preprint, the 2025 review, the 2026 cardiac preprint; four citing records, none a dataset |

Not searched: lab or personal pages beyond the APL release; GitHub; maps of other observables
(calcium, voltage, intrinsic optical signal), which exist publicly at finer resolution but are
not the displacement field the appendix's $`\gamma`$ is about; and the authors were not asked.

---

## 5. What a map's gamma would, and would not, establish

The appendix's $`\gamma`$ is the amplitude ratio between [features](../GLOSSARY.md#feature-primitive)
one dyadic scale (a factor of two in size) apart, in the neural displacement field, over the
scales the instrument works at: from the
[two-way width](../GLOSSARY.md#two-way-width-w-resolution-cell) $`w`$ (1084 µm measured by E1 at
the [patch point](../GLOSSARY.md#operating-point)) down six
[levels](../GLOSSARY.md#ladder-level-and-depth) to 17 µm.

**A map speaks only for the scales it resolves.** The estimator's bands are one octave wide.
A compact feature of size $`s`$ is strongest at wavelength $`2.67\,s`$ in a profile (a field in
one dimension) and $`1.89\,s`$ in a map **[derived; the band is tested]**. A band is usable from
4 pixels and from six times the map's own resolution (below that a Gaussian
[PSF](../GLOSSARY.md#point-spread-function-and-sidelobes) takes more than 1
[dB](../GLOSSARY.md#decibels-db) off it **[derived]**), up to one eighth of the map's shortest
side. To reach all of levels 0–6 a 2-D map therefore needs **[derived]**:

- finest fitted wavelength $`\le 45`$ µm: pixel $`\le 11`$ µm and resolution $`\le 7.5`$ µm;
- coarsest fitted wavelength $`\ge 1.45`$ mm: at least 11.6 mm across (about 1024 pixels of 11 µm);
- and the displacement of a physiological response, not a statistic of an evoked one.

A map of coarser resolution cannot speak for the finer levels: with 30 µm resolution the
finest usable band is 240 µm wavelength, which is level 3; levels 4, 5 and 6 (68, 34, 17 µm)
would be an extrapolation of a power law (the same ratio from each band to the next) that the map
never tested there. `--write` refuses to record a value whose fitted bands do not span the ladder
unless `--partial-ok` is given, and records the range either way. Extrapolation is exactly what
is not allowed to be silent: $`\gamma`$ enters the floor exponentially ($`w/2^{\ell}`$ with
$`\ell \propto 1/\log(1/\gamma)`$).

**A spectrum gives the RMS ratio, and that is the feature ratio only for a texture
[run: tests].** With $`\gamma_{\mathrm{rms}}`$ (`gamma_rms`) the per-octave ratio of band RMS
(what a power spectrum gives, $`\gamma = 2^{-(\beta-d)/2}`$ for a $`d`$-dimensional spectral
exponent $`\beta`$) and $`\gamma_{\mathrm{local}}`$ (`gamma_local`) the ratio of the amplitudes
where each band's energy sits:

| field | $`\gamma_{\mathrm{rms}}`$ | $`\gamma_{\mathrm{local}}`$ | measured (probe, section 6) |
| --- | --- | --- | --- |
| self-similar texture (Gaussian random field) | $`2^{-H}`$ | $`2^{-H}`$ | within 0.9 % of truth in 13 cases, $`H = 0.5`$ to 3, 1-D and 2-D, periodic and cropped |
| piecewise-smooth, edge-dominated | $`2^{-1/2} = 0.707`$ whatever the jumps | 1 | 1-D: 0.7078 and 1.0002; 2-D: 0.682 and 0.914 (3.6 % and 8.6 % low, inside the 5 % and 10 % tolerances, outside their own intervals) |
| harness ladder, one feature per level, level $`\ell`$ drawn at size $`w/2^{\ell}`$ and height $`a_0\gamma^{\ell}`$, profile | $`\gamma/\sqrt{2}`$ | $`\gamma`$ | 0.2474, 0.3534, 0.4945 and 0.3499, 0.5000, 0.7003 for $`\gamma = 0.35, 0.5, 0.7`$ |

So an edge-dominated cortex — the appendix's own picture (E.2: "piecewise-smooth
organisation") — reads 0.707 on any power spectrum, and that number says how the edges' share
of the area shrinks, nothing about amplitude.

The co-dimension, $`2\log_2(\gamma_{\mathrm{local}}/\gamma_{\mathrm{rms}})`$ (`codimension` in
the estimator's output), is the estimator's test of E.2's alternative: 0 for broadband texture,
1 for edges. A clean power law with co-dimension 0 would be evidence *against* the sparse picture
the [peel](../GLOSSARY.md#peel-greedy-peel) needs (the caveat already in `gamma_estimate.json`).
In practice the ratio a power spectrum gives can be read as the appendix's $`\gamma`$ only once
the co-dimension has shown the field to be a texture.

**The map's $`\gamma`$ is not `scene.gamma` [run for a profile, derived beyond].** In the
harness a level's amplitude is what the operator (the harness's model of what the array records)
sees: the feature's integral over the resolution cell. A feature of size $`s`$ and height $`a`$
has integral $`a \cdot s^{d}`$, so with levels at $`w/2^{\ell}`$, and writing
$`\gamma_{\mathrm{scene}}`$ for `scene.gamma`,

```math
\gamma_{\mathrm{scene}} = \gamma_{\mathrm{local}} \times 2^{-d_c},
```

$`d_c`$ being the number of dimensions in which the feature is smaller than the cell and shrinks
with the level. `tests/test_gamma.py` holds the profile case: scenes generated with
`scene.gamma = 0.35` and drawn with the amplitude as the integral read
$`\gamma_{\mathrm{local}} = 0.7003`$. Two consequences, both inferences for the lead to weigh,
neither a new measurement:

- The volume-scaling range in `gamma_estimate.json` (0.125 coherent, 0.354 incoherent) is this
  size term alone, for $`d_c = 3`$ with $`\gamma_{\mathrm{local}} = 1`$. A measured
  $`\gamma_{\mathrm{local}}`$ would multiply it, not replace it.

- E3 measured the [cost per level](../GLOSSARY.md#octave-rate-db-per-level) as
  $`20\log_{10}(1/\gamma_{\mathrm{scene}})`$ and recorded the appendix's 12.04 dB at
  $`\gamma = 0.5`$ as [refuted](../GLOSSARY.md#claim-ledger-and-verdicts). If the appendix's 0.5
  is a local contrast ratio and a level's feature is half the size in the one lateral dimension
  the harness has, then $`\gamma_{\mathrm{scene}} = 0.25`$ and E3's own law gives 12.04 dB. The
  $`(2p-1)\ln 2`$ term of the appendix's formula and a one-dimensional size term are the same
  number at $`p = 1`$. Which $`\gamma`$ the appendix means decides whether `C3-octave-rate` is
  refuted or reproduced; [FINDINGS §12](../FINDINGS.md#what-the-harness-still-takes-on-trust)
  notes that the step from level to size is not tested by this harness. In practice the verdict on `C3-octave-rate` turns on a question of
  definition, not on a new measurement.

**The interval is sampling spread only.** On Gaussian fields the stated 95 % interval held the
truth in 19 of 20 (1-D) and 12 of 12 (2-D) [seeds](../GLOSSARY.md#seed-and-cell) **[run]**. On a
deterministic ladder it is $`7\times10^{-7}`$ wide and misses the truth by $`5\times10^{-6}`$
(kept as a strict xfail, a test recorded as an expected failure).

It does not cover a field that is only approximately a power law, a band the map does not
resolve, or any of the conversions above. In practice the interval measures only the scatter
from one random draw of the field to another, not those other errors.

**What it would establish**, given a map that meets the requirements: whether the displacement
field is a power law over the instrument's scales at all (the estimator refuses otherwise and
says at which band); its RMS and local ratios with their sampling intervals; and whether it is
texture or edges. That is the appendix's C.7.1 and its E.2 test at once.

---

## 6. Reproduce

```sh
# the deposit (27 MB; --workbook-only for the 7 MB table alone), checksums verified
python data/external/fetch.py
# every number in sections 3 and 5
python experiments/probes/gamma_probe.py --maps data/external/lefebvre2024
# one map through the command line
python -m asterism.metrics.gamma data/external/lefebvre2024/fig2d_fes_0p75mA_vrms.npy \
    --spacing-um 30 --resolution-um 500 --margin 0.5
# the tests
python -m pytest -q tests/test_gamma.py
```

On the Linux box these were run from `~/work/gamma` with `PYTHONPATH=src`,
`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1` and `~/lucen-aster/.venv/bin/python`; the
downloads live in `~/work/gamma/data/` there and nowhere in git.
