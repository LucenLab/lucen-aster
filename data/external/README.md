# data/external

Fetched, not committed (see .gitignore).

## In plain terms

This folder is where the public data the project draws on are downloaded; nothing fetched is stored
in the repository or passed on. One script fetches the only public deposit behind the appendix's
"Lefebvre" and "Blodgett" citations: seven motion maps from a 2024 paper, too smoothed and too
small to show how much weaker each finer level of detail is, so the harness still has no measured
value of that quantity. The same paper does not contain the appendix's 12 nm figure for the
movement: it reports 6.7 nm in its text and 8.03 nm in a table. A second script fetches twelve
public recordings of raw ultrasound echoes (11.9 GB) and checks every file; experiments E31-E35
analyse them.

## The Lefebvre/Blodgett deposit (`fetch.py`)

`python -I data/external/fetch.py` downloads the one public deposit there is and unpacks it; the
search behind it is in `docs/studies/gamma_data_search.md`.

- "Lefebvre" and "Blodgett" in the appendix are one paper (first and last author): Lefebvre,
  Rodriguez, Bar-Kochba, Steiner, Mirski, Blodgett, "High-resolution transcranial optical
  imaging of in vivo neural activity", Sci. Rep. 14, 24756 (2024),
  doi:10.1038/s41598-024-70876-8. Its deposit is the journal supplement: three files, 27 MB.

- What is in it: seven RMS-velocity maps (the root-mean-square velocity at each point) after
  epidural electrical stimulation, 91-95 pixels of 30 µm, every pixel an average over a 0.5 mm
  sliding disc. They cannot give the
  [contrast decay per level](../../docs/GLOSSARY.md#contrast-decay-per-level-γ): the averaging
  removes everything under about 0.5 mm and the field of view is 2.7 mm.
  `asterism.metrics.gamma` refuses all seven, so `data/derived/gamma_estimate.json` keeps
  `measured_from_spectrum: null`.

- The appendix's 12 nm median [displacement](../../docs/GLOSSARY.md#displacement) is not in that
  paper: its text gives 6.7 nm for whisker stimulation and its Fig. 5 table 8.03 nm for the same
  events.

## Public channel recordings (`fetch_recordings.py`)

Channel recordings are the raw echoes that each element of an
[ultrasound array](../../docs/GLOSSARY.md#ultrasound-array) records, before any image is formed.

`python -I data/external/fetch_recordings.py --only docs,stanford,rats,espci` fetches twelve
recordings (11.9 GB) and the deposits' own loader scripts into `data/external/recordings/`,
resuming interrupted downloads and checking every file against its published MD5 (a checksum);
`--inspect` prints names, shapes and types only; `--dest` puts them elsewhere.

E31-E35 read them from the folder named by `recordings.data_dir` in their configs, which holds
either the deposit folders themselves or `external/recordings/` with them in it; the configs name
the Linux box's copy, `/home/ubuntu/work/recordings/data`. What the files hold, and what E31-E35
found in them, is in `docs/studies/public_recordings.md`. Nothing fetched is committed or
redistributed.

| deposit | DOI | licence | cite |
| --- | --- | --- | --- |
| Pulse-Echo Ultrasound Sound Speed Phantom and Meat Aberrating Layer Acquisitions (Ali, Telichko, Andrzejek, Brevett, Zhuang, Frey et al., Figshare+, 2025) | 10.25452/figshare.plus.28291988.v1 | Apache 2.0 | R. Ali et al., IEEE TUFFC 69(2), 500-511 (2022), doi:10.1109/TUFFC.2021.3124479 |
| Pulse-Echo Ultrasound Murine In Vivo Acquisitions (Telichko, Ali, Andrzejek, Brevett, Frey, Boitnott et al., Figshare+, 2025) | 10.25452/figshare.plus.28291985.v1 | Apache 2.0 | Telichko et al., Phys. Med. Biol. 67, 015007 (2022), doi:10.1088/1361-6560/ac4562 |
| Three-Dimensional Ultrasound Matrix Imaging (Bureau, Robin, Le Ber et al., Zenodo, 2023) | 10.5281/zenodo.8159177 | CC BY 4.0 | the paper of the same title, Nature Communications (2023) |

| key | file | bytes | MD5 |
| --- | --- | --- | --- |
| `c52v_point_fsa` | `DATA_C5_2v_FSA_20200813_163943.mat` | 282,639,139 | `5dd99ff227b110e045774018c25aac7c` |
| `c52v_point_had` | `DATA_C5_2v_Hadamard_20200813_163917.mat` | 530,836,693 | `7e38c8c50b407ef4087c5f21784ec618` |
| `l123v_point_fsa` | `DATA_L12_3v_FSA_20200813_164859.mat` | 562,611,941 | `cad0753daefcaef04c36019d0b175790` |
| `l123v_point_had` | `DATA_L12_3v_Hadamard_20200813_164829.mat` | 354,067,642 | `37d7ab7d048bb6dd1fec5422e4b278ce` |
| `l125_point_fsa` | `DATA_L12_5_50mm_FSA_20200813_165422.mat` | 190,870,198 | `aed783ef60c2bef7c359b28ca83c00b2` |
| `l125_point_had` | `DATA_L12_5_50mm_Hadamard_20200813_165338.mat` | 498,567,506 | `194610a135daa203efdcc295ae99a052` |
| `c52v_nolayer_fsa` | `DATA_C5_2v_FSA_20200813_163448.mat` | 265,854,096 | `c486c3d866b02d4475408c4a6da7603e` |
| `c52v_nolayer_had` | `DATA_C5_2v_Hadamard_20200813_163423.mat` | 506,443,530 | `955dab2c876309c63cecedc4ba1605a3` |
| `c52v_pork_fsa` | `DATA_C5_2v_FSA_20200813_153025.mat` | 298,425,660 | `5a1da3f531c53e15447d50c914fd943c` |
| `rat1_fsa` | `DATA_FSA_20190318_100446.mat` | 442,175,331 | `2ee4b9b7dd99771d16dd6a367c4e6c42` |
| `rat14_invivo_fsa_fast` | `DATA_FSA_Fast_20190430_083853.mat` | 922,181,176 | `f50ab686b4433943cc5fd849d5498539` |
| `espci_pork` | `1_PorkChop_on_Phantom.mat` | 7,003,005,248 | `615eeb7506618722ac6677c5edb1bbc4` |

Five more entries of the catalogue (a second pork-layer file, a rat Hadamard file, the two
head-phantom files and the ESPCI phantom without aberration, 24 GB) are listed with their
checksums in the script and were not fetched.
