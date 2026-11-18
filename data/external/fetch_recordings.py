"""Fetch a small selection of public ultrasound channel recordings, and print what a file holds.

    python -I data/external/fetch_recordings.py --list
    python -I data/external/fetch_recordings.py --only docs                 # the deposits' own loaders and notes
    python -I data/external/fetch_recordings.py --only stanford             # a group, a key, or several (commas)
    python -I data/external/fetch_recordings.py --inspect --only c52v_point_fsa

Into ``data/external/recordings/<deposit>/<path in the deposit>`` (git-ignored). A download is
resumed from a ``.part`` file with an HTTP range request and renamed only when its size and MD5
are those recorded here, so an interrupted or corrupted file is never mistaken for a recording.

``--inspect`` prints names, shapes and types and nothing else: no sample and no parameter value
is read. It is the first of the two steps in which these files are opened (the analysis plan and
its pass marks are committed between the two, docs/studies/public_recordings.md).

The three deposits (sizes, MD5 and URLs are those their repositories publish; nothing is
redistributed, and no file is committed):

``stanford_phantoms``  Ali, Telichko, Andrzejek, Brevett, Zhuang, Frey et al., "Pulse-Echo Ultrasound
    Sound Speed Phantom and Meat Aberrating Layer Acquisitions", Figshare+ (2025),
    doi:10.25452/figshare.plus.28291988.v1. Apache 2.0. 440 files, 253 GB; cite R. Ali et al.,
    IEEE TUFFC 69(2), 500-511 (2022), doi:10.1109/TUFFC.2021.3124479.
``stanford_rats``      Telichko, Ali, Andrzejek, Brevett, Frey, Boitnott et al., "Pulse-Echo Ultrasound
    Murine In Vivo Acquisitions", Figshare+ (2025), doi:10.25452/figshare.plus.28291985.v1.
    Apache 2.0. 366 files, 239 GB; cite Telichko et al., Phys. Med. Biol. 67, 015007 (2022),
    doi:10.1088/1361-6560/ac4562.
``espci``              Bureau, Robin, Le Ber et al., "Three-Dimensional Ultrasound Matrix Imaging",
    Zenodo (2023), doi:10.5281/zenodo.8159177. CC BY 4.0. Six files, 35 GB; the data of the
    paper of the same title in Nature Communications (2023).

The MATLAB files are read as HDF5 (h5py, the optional extra ``recordings``); nothing in them is
executed. Requests carry a generic client name and nothing about this project.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import NamedTuple

USER_AGENT = "python-urllib (research data fetch script)"
FIGSHARE = "https://ndownloader.figshare.com/files/"
ZENODO = "https://zenodo.org/api/records/8159177/files/"
PHANTOM = "SoSExperiments_curated/august13_2020/"
RAT = "RatExperiments_curated/VerasonicsAcq/"

DEPOSITS = {
    "stanford_phantoms": {"doi": "10.25452/figshare.plus.28291988.v1", "licence": "Apache-2.0",
                          "landing": "https://plus.figshare.com/articles/dataset/28291988"},
    "stanford_rats": {"doi": "10.25452/figshare.plus.28291985.v1", "licence": "Apache-2.0",
                      "landing": "https://plus.figshare.com/articles/dataset/28291985"},
    "espci": {"doi": "10.5281/zenodo.8159177", "licence": "CC-BY-4.0",
              "landing": "https://zenodo.org/records/8159177"},
}


class Entry(NamedTuple):
    deposit: str
    path: str            # inside the deposit; kept below data/external/recordings/<deposit>/
    url: str
    size: int            # bytes
    md5: str
    group: str           # stanford | rats | espci | head | docs: what --only <group> selects
    what: str


def _fig(deposit, path, file_id, size, md5, group, what):
    return Entry(deposit, path, f"{FIGSHARE}{file_id}", size, md5, group, what)


def _zen(name, size, md5, group, what):
    return Entry("espci", name, f"{ZENODO}{name}/content", size, md5, group, what)


P, R = "stanford_phantoms", "stanford_rats"
CATALOGUE = {
    # ATS 549 phantom, 13 August 2020: wire targets, each probe, element by element and Hadamard
    "c52v_point_fsa": _fig(P, PHANTOM + "C5_2v/ATS_phantom/point_target/DATA_C5_2v_FSA_20200813_163943.mat",
                           53520899, 282639139, "5dd99ff227b110e045774018c25aac7c", "stanford",
                           "C5-2v (curved, 128 el., 4.0 MHz), ATS 549 point targets, one transmit per element"),
    "c52v_point_had": _fig(P, PHANTOM + "C5_2v/ATS_phantom/point_target/DATA_C5_2v_Hadamard_20200813_163917.mat",
                           53520875, 530836693, "7e38c8c50b407ef4087c5f21784ec618", "stanford",
                           "the same view 26 s earlier, Hadamard-encoded transmits"),
    "l123v_point_fsa": _fig(P, PHANTOM + "L12_3v/ATS_phantom/point_target/DATA_L12_3v_FSA_20200813_164859.mat",
                            53523221, 562611941, "cad0753daefcaef04c36019d0b175790", "stanford",
                            "L12-3v (linear, 192 el., 5.95 MHz), point targets, 192 x 2 events"),
    "l123v_point_had": _fig(P, PHANTOM + "L12_3v/ATS_phantom/point_target/DATA_L12_3v_Hadamard_20200813_164829.mat",
                            53523209, 354067642, "37d7ab7d048bb6dd1fec5422e4b278ce", "stanford",
                            "the same view 30 s earlier, Hadamard-encoded transmits"),
    "l125_point_fsa": _fig(P, PHANTOM + "L12_5/ATS_phantom/point_target/DATA_L12_5_50mm_FSA_20200813_165422.mat",
                           53513339, 190870198, "aed783ef60c2bef7c359b28ca83c00b2", "stanford",
                           "L12-5 50 mm (linear, 256 el., 7.4 MHz), point targets, 256 x 2 events"),
    "l125_point_had": _fig(P, PHANTOM + "L12_5/ATS_phantom/point_target/DATA_L12_5_50mm_Hadamard_20200813_165338.mat",
                           53513351, 498567506, "194610a135daa203efdcc295ae99a052", "stanford",
                           "the same view 44 s earlier, Hadamard-encoded transmits"),
    # speckle with nothing above it, and the same phantom under a meat layer
    "c52v_nolayer_fsa": _fig(P, PHANTOM + "C5_2v/ATS_phantom/no_layers/DATA_C5_2v_FSA_20200813_163448.mat",
                             53520956, 265854096, "c486c3d866b02d4475408c4a6da7603e", "stanford",
                             "C5-2v, ATS 549 with no layer above it: speckle"),
    "c52v_nolayer_had": _fig(P, PHANTOM + "C5_2v/ATS_phantom/no_layers/DATA_C5_2v_Hadamard_20200813_163423.mat",
                             53520932, 506443530, "955dab2c876309c63cecedc4ba1605a3", "stanford",
                             "the same view 25 s earlier, Hadamard-encoded transmits"),
    "c52v_pork_fsa": _fig(P, PHANTOM + "C5_2v/ATS_phantom/pork/DATA_C5_2v_FSA_20200813_153025.mat",
                          53521109, 298425660, "5a1da3f531c53e15447d50c914fd943c", "stanford",
                          "C5-2v, ATS 549 under a 10-15 mm pork layer"),
    "l123v_pork_fsa": _fig(P, PHANTOM + "L12_3v/ATS_phantom/pork/DATA_L12_3v_FSA_20200813_160041.mat",
                           53523788, 622871971, "220df84c367ffcf8a7c2061c5802078f", "extra",
                           "L12-3v, ATS 549 under a pork layer (not fetched by default)"),
    # rat liver, L12-3v at 7.8 MHz
    "rat1_fsa": _fig(R, RAT + "Rat1/DATA_FSA_20190318_100446.mat",
                     54036539, 442175331, "2ee4b9b7dd99771d16dd6a367c4e6c42", "rats",
                     "rat 1, alive under anaesthesia, original sequence (192 x 2 events)"),
    "rat14_invivo_fsa_fast": _fig(R, RAT + "Rat14/InVivo/DATA_FSA_Fast_20190430_083853.mat",
                                  54093044, 922181176, "f50ab686b4433943cc5fd849d5498539", "rats",
                                  "rat 14, alive, the fast sequence (128 x 3 events)"),
    "rat14_invivo_had_fast": _fig(R, RAT + "Rat14/InVivo/DATA_Hadamard_Fast_20190430_083741.mat",
                                  54092900, 795499686, "64ec384ff2b0d6f6b7ecbc64d1498f79", "extra",
                                  "rat 14, alive, fast Hadamard sequence (not fetched by default)"),
    # ESPCI Paris, 32 x 32 matrix array at 3 MHz
    "espci_pork": _zen("1_PorkChop_on_Phantom.mat", 7003005248, "615eeb7506618722ac6677c5edb1bbc4", "espci",
                       "pork chop on a tissue-mimicking phantom, one transmit per element: a full matrix"),
    "espci_head1": _zen("2_HeadPhantom_position1.mat", 8709498702, "c29d56b3b4df792b4fbe9e53f9596bd6", "head",
                        "head phantom through a skull-mimicking layer, plane-wave transmits, position 1"),
    "espci_head2": _zen("3_HeadPhantom_position2.mat", 7773192413, "d8b3c742fb1bac38b240dc18f4e96b80", "extra",
                        "head phantom, position 2 (not fetched by default)"),
    "espci_plain": _zen("4_Phantom_withtout_aberrations.mat", 6137761757, "fe1cad4445b565d56f4837bcf662c877", "extra",
                        "the phantom with nothing above it (not fetched by default)"),
    # the deposits' own notes and loaders: text, read by a person, never run
    "doc_espci_info": _zen("Data_information.txt", 1555, "e7866ed7334b78c83042603c4a759282", "docs",
                           "ESPCI: what rfr and p are"),
    "doc_mainLoader": _fig(P, "processing/mainLoader.m", 55279628, 4440, "282349c80d5d5116ec53e3182a4d661b",
                           "docs", "Stanford: the deposit's loader"),
    "doc_fsa_c52v": _fig(P, "processing/ProcessDataFSA_C5_2v.m", 55279634, 1371,
                         "c99ccc2c90f293f803bf850f87802fe2", "docs", "Stanford: FSA unpacking, C5-2v"),
    "doc_fsa_l123v": _fig(P, "processing/ProcessDataFSA_L12_3v.m", 55279622, 1915,
                          "0ee9ab9038a34acf09344de457ea10d1", "docs", "Stanford: FSA unpacking, L12-3v"),
    "doc_fsa_l125": _fig(P, "processing/ProcessDataFSA_L12_5_50mm.m", 55279625, 1919,
                         "1ae5dfccb7867fd023cbab6b19594e0a", "docs", "Stanford: FSA unpacking, L12-5"),
    "doc_had_c52v": _fig(P, "processing/ProcessDataHadamard_C5_2v.m", 55279619, 3708,
                         "0961c0f54318baa048fe0c68fed37e5c", "docs", "Stanford: Hadamard decoding, C5-2v"),
    "doc_had_l123v": _fig(P, "processing/ProcessDataHadamard_L12_3v.m", 55279646, 3797,
                          "d987dd1a2e8d18737dc0215450da4804", "docs", "Stanford: Hadamard decoding, L12-3v"),
    "doc_had_l125": _fig(P, "processing/ProcessDataHadamard_L12_5_50mm.m", 55279637, 3801,
                         "8bd56033d3351383313a53278398d11e", "docs", "Stanford: Hadamard decoding, L12-5"),
    "doc_sos_experiments": _fig(P, "processing/sos_experiments.m", 55279613, 3996,
                                "250e44b2623f6d53fddab2d14e7ff1f1", "docs", "Stanford: example beamforming"),
}
DEFAULT_GROUPS = ("docs", "stanford", "rats", "espci")        # in the order of priority; "head" and "extra" on request


def md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def local_path(key: str, dest: Path) -> Path:
    e = CATALOGUE[key]
    return Path(dest) / e.deposit / e.path


def select(only: str | None) -> list:
    """Keys named by ``only``: a comma-separated mix of keys and groups; None is the default set."""
    names = list(DEFAULT_GROUPS) if only is None else [s.strip() for s in only.split(",") if s.strip()]
    keys = []
    for name in names:
        hit = [k for k, e in CATALOGUE.items() if k == name or e.group == name]
        if not hit:
            raise SystemExit(f"--only {name!r}: neither a key nor a group; see --list")
        keys += [k for k in hit if k not in keys]
    return keys


def fetch(key: str, dest: Path, *, chunk: int = 1 << 22) -> Path:
    """Download ``key`` unless the file is already there with the recorded size and MD5."""
    e = CATALOGUE[key]
    path = local_path(key, dest)
    if path.exists() and path.stat().st_size == e.size and md5(path) == e.md5:
        print(f"have   {key}")
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    have = part.stat().st_size if part.exists() else 0
    if have > e.size:
        part.unlink()
        have = 0
    if have < e.size:
        headers = {"User-Agent": USER_AGENT}
        if have:
            headers["Range"] = f"bytes={have}-"
        try:
            with urllib.request.urlopen(urllib.request.Request(e.url, headers=headers), timeout=300) as r:
                resumed = have and r.status == 206
                with open(part, "ab" if resumed else "wb") as f:
                    while block := r.read(chunk):
                        f.write(block)
        except (OSError, urllib.error.URLError) as err:
            raise SystemExit(f"failed {key} after {part.stat().st_size if part.exists() else 0} bytes: {err}; "
                             "run again to resume") from err
    if part.stat().st_size != e.size or md5(part) != e.md5:
        got = part.stat().st_size
        if got >= e.size:                         # complete but wrong: do not resume from it
            part.unlink()
        raise SystemExit(f"{key}: {got} bytes of {e.size}, or an MD5 other than {e.md5}; run again")
    part.replace(path)
    print(f"got    {key} ({e.size} bytes, md5 {e.md5})")
    return path


# ---- inspection: names, shapes, types -----------------------------------------------------

def _kind(obj) -> str:
    """'class shape dtype' of one HDF5 object, as MATLAB wrote it: no value is read."""
    import h5py

    cls = obj.attrs.get("MATLAB_class")
    cls = cls.decode() if isinstance(cls, bytes) else ("?" if cls is None else str(cls))
    if isinstance(obj, h5py.Group):
        return f"{cls} group[{len(obj)}]"
    return f"{cls} {tuple(obj.shape)} {obj.dtype}"


def _walk(f, obj, name: str, depth: int, out: list, max_depth: int = 4) -> None:
    import h5py

    pad = "  " * depth
    if isinstance(obj, h5py.Group):
        out.append(f"{pad}{name}: {_kind(obj)}")
        if depth < max_depth:
            for k in obj:
                if k != "#refs#":
                    _walk(f, obj[k], k, depth + 1, out, max_depth)
        return
    line = f"{pad}{name}: {_kind(obj)}"
    if obj.dtype == h5py.ref_dtype and obj.size:
        # a struct array or a cell: one reference per element. What the elements are (class, shape,
        # type), not what they hold; at most 4096 are followed, and the distinct kinds are listed.
        refs = obj[()].reshape(-1)[:4096]
        kinds: dict = {}
        for r in refs:
            if r:
                k = _kind(f[r])
                kinds[k] = kinds.get(k, 0) + 1
        shown = "; ".join(f"{n} x [{k}]" for k, n in list(kinds.items())[:6])
        line += f" -> {shown}" + (" ..." if len(kinds) > 6 else "")
    out.append(line)


def inspect(path: Path) -> list:
    """Lines describing every variable of a MATLAB file: names, shapes and types only."""
    try:
        import h5py
    except ImportError as err:
        raise SystemExit("--inspect needs h5py (pip install asterism[recordings])") from err
    if not h5py.is_hdf5(path):
        from scipy.io import whosmat                         # MATLAB 5 files: the directory, no data
        return [f"{name}: {cls} {shape} (MATLAB 5 file)" for name, shape, cls in whosmat(str(path))]
    out: list = []
    with h5py.File(path, "r") as f:
        for k in f:
            if k != "#refs#":
                _walk(f, f[k], k, 0, out)
    return out


def main(argv: list | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--dest", type=Path, default=Path(__file__).resolve().parent / "recordings")
    p.add_argument("--only", default=None, help="comma-separated keys or groups (default: "
                   + ", ".join(DEFAULT_GROUPS) + ")")
    p.add_argument("--list", action="store_true", help="print the catalogue and what is on disk")
    p.add_argument("--inspect", action="store_true",
                   help="print names, shapes and types of the selected files that are on disk; fetch nothing")
    args = p.parse_args(argv)
    keys = select(args.only) if (args.only or not args.list) else list(CATALOGUE)
    if args.list:
        for k in keys:
            e = CATALOGUE[k]
            here = "on disk" if local_path(k, args.dest).exists() else "-"
            print(f"{k:24s} {e.group:9s} {e.size / 1e6:9.1f} MB  {here:8s} {e.deposit}: {e.what}")
        print(f"total {sum(CATALOGUE[k].size for k in keys) / 1e9:.2f} GB")
        return 0
    if args.inspect:
        for k in keys:
            path = local_path(k, args.dest)
            if path.suffix != ".mat" or not path.exists():
                continue
            print(f"== {k}: {CATALOGUE[k].path} ({path.stat().st_size} bytes)")
            print("\n".join(inspect(path)))
        return 0
    for k in keys:
        fetch(k, args.dest)
    return 0


if __name__ == "__main__":
    sys.exit(main())
