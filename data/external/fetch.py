"""Fetch the one public deposit behind "the deposited Lefebvre/Blodgett maps" and unpack its maps.

    python data/external/fetch.py                 # into data/external/lefebvre2024/ (git-ignored)
    python data/external/fetch.py --dest DIR --no-extract

Source: Lefebvre, Rodriguez, Bar-Kochba, Steiner, Mirski, Blodgett, "High-resolution transcranial
optical imaging of in vivo neural activity", Sci. Rep. 14, 24756 (2024),
doi:10.1038/s41598-024-70876-8 (PMC11493950). Its data availability statement points at the
supplementary files, and those are the whole deposit: no repository record (Zenodo, Figshare,
Dryad, OSF, DataCite) was found; see docs/studies/gamma_data_search.md for the search.

Licence: the article is CC BY-NC-ND 4.0 and no separate licence is stated for the supplement.
This script downloads from the publisher (or the EBI BioStudies mirror) to a local, git-ignored
directory and redistributes nothing. Whether the use is "non-commercial" is the owner's call.

What the maps are, and are not: seven RMS-velocity maps of the response to epidural electrical
stimulation (three currents on exposed cortex in um/s, four imaging depths through the skull as
Z-scores), 91-95 pixels of 30 um (2.7-2.9 mm), each pixel an average over a 0.5 mm sliding
window. They are not displacement maps, not maps of a physiological response, and carry nothing
below about 0.5 mm. ``python -m asterism.metrics.gamma`` refuses a number on every one of them.

The workbook is read as a zip of XML with the standard library; nothing in it is executed.
One cell of the 3.0 mm depth map (sheet Fig3c, C705) holds the text "0.521059393882751+C700"
instead of a number; it is written as NaN and listed in maps.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import numpy as np

DOI = "10.1038/s41598-024-70876-8"
PUBLISHER = ("https://static-content.springer.com/esm/"
             "art%3A10.1038%2Fs41598-024-70876-8/MediaObjects/")
MIRROR = "https://ftp.ebi.ac.uk/pub/databases/biostudies/S-EPMC/950/S-EPMC11493950/Files/"
FILES = {   # name: (bytes, sha256, what)
    "41598_2024_70876_MOESM3_ESM.xlsx": (
        6891987, "0c579fa8f7703f773e04a3916341ed220fecd509639da68ff7fbf7f8a7fc9595",
        "Supplementary Dataset (Supporting_Data): one sheet per sub-figure"),
    "41598_2024_70876_MOESM2_ESM.zip": (
        19821477, "6627403003a01c64f3b1bb271643190426ebbdd65f55d2512104f29d2c11aa13",
        "Movies S1-S3 (.mov, velocity maps during stimulation) and Generate_Figures.m"),
    "41598_2024_70876_MOESM1_ESM.docx": (
        343173, "c4c8b3469fac1cdd7ebb9b7157d769bcfaf3005ff4119d4440a5f495a4ddb68f",
        "Supplementary text, Figs S1-S4, legends"),
}
WORKBOOK = "41598_2024_70876_MOESM3_ESM.xlsx"
PIXEL_UM = 30.0      # "0.03 mm resolution" in every map sheet; Generate_Figures.m plots at 0.03 mm
WINDOW_UM = 500.0    # "computed using a 0.5 mm diameter sliding window" (Methods, Figs 2d, 4c)
VRMS, IMAGE = "RMS velocity", "image magnitude (not a response)"
OPEN, SKULL = "FES {} mA, exposed cortex", "FES through skull, depth {} mm"
# (output name, sheet, cell range as in Generate_Figures.m, quantity, unit, condition). The
# workbook numbers its sheets as the preprint did: sheet Fig3* is the published Fig. 4
# (through the skull, by depth) and sheet Fig4* the published Fig. 3 (whisker, seizure).
MAPS = (
    ("fig2d_fes_0p25mA_vrms", "Fig2d", "A7:CM97", VRMS, "um/s", OPEN.format("0.25")),
    ("fig2d_fes_0p50mA_vrms", "Fig2d", "A105:CM195", VRMS, "um/s", OPEN.format("0.50")),
    ("fig2d_fes_0p75mA_vrms", "Fig2d", "A203:CM293", VRMS, "um/s", OPEN.format("0.75")),
    ("fig4c_depth_m0p3mm_vrms_z", "Fig3c", "A6:CQ100", VRMS, "Z-score", SKULL.format("-0.3")),
    ("fig4c_depth_1p0mm_vrms_z", "Fig3c", "A208:CQ302", VRMS, "Z-score", SKULL.format("1.0")),
    ("fig4c_depth_2p0mm_vrms_z", "Fig3c", "A410:CQ504", VRMS, "Z-score", SKULL.format("2.0")),
    ("fig4c_depth_3p0mm_vrms_z", "Fig3c", "A612:CQ706", VRMS, "Z-score", SKULL.format("3.0")),
    ("fig2b_magnitude", "Fig2b", "A4:CM94", IMAGE, "a.u.", "exposed cortex"),
    ("fig4b_magnitude_1p0mm", "Fig3b", "A4:CQ98", IMAGE, "a.u.", "through skull, 1.0 mm"),
)
NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
      "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
      "p": "http://schemas.openxmlformats.org/package/2006/relationships"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(name: str, dest: Path) -> Path:
    """Download ``name`` unless a file with the right size and checksum is already there."""
    size, digest, _ = FILES[name]
    path = dest / name
    if path.exists() and path.stat().st_size == size and sha256(path) == digest:
        print(f"have   {name}")
        return path
    for base in (PUBLISHER, MIRROR):
        try:
            req = urllib.request.Request(base + name,
                                         headers={"User-Agent": "asterism data/external/fetch.py"})
            with urllib.request.urlopen(req, timeout=300) as r, open(path, "wb") as f:
                while chunk := r.read(1 << 20):
                    f.write(chunk)
        except OSError as e:
            print(f"failed {base + name}: {e}", file=sys.stderr)
            continue
        if path.stat().st_size == size and sha256(path) == digest:
            print(f"got    {name} ({size} bytes) from {base}")
            return path
        print(f"checksum mismatch for {name} from {base}: {sha256(path)}", file=sys.stderr)
    path.unlink(missing_ok=True)
    raise SystemExit(f"could not fetch {name} with the recorded checksum")


def _col(ref: str) -> int:
    n = 0
    for ch in re.match(r"[A-Z]+", ref).group(0):
        n = n * 26 + ord(ch) - 64
    return n - 1


def _cell(ref: str) -> tuple:
    return int(re.search(r"\d+", ref).group(0)), _col(ref)


def read_range(z: zipfile.ZipFile, sheet: str, cells: str) -> tuple:
    """(array, [(cell, text), ...]) for ``cells`` = "A7:CM97" of ``sheet``: floats, NaN where a
    cell is empty or holds text; the text cells are returned so nothing is dropped silently."""
    wb = ET.fromstring(z.read("xl/workbook.xml"))
    rels = ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))
    target = {r.get("Id"): r.get("Target") for r in rels.findall("p:Relationship", NS)}
    member = None
    for s in wb.find("m:sheets", NS).findall("m:sheet", NS):
        if s.get("name") == sheet:
            member = "xl/" + target[s.get("{%s}id" % NS["r"])].lstrip("/").removeprefix("xl/")
    if member is None:
        raise KeyError(f"no sheet {sheet!r}")
    strings = []
    if "xl/sharedStrings.xml" in z.namelist():
        for si in ET.fromstring(z.read("xl/sharedStrings.xml")).findall("m:si", NS):
            strings.append("".join(t.text or "" for t in si.iter("{%s}t" % NS["m"])))
    (r0, c0), (r1, c1) = (_cell(c) for c in cells.split(":"))
    out = np.full((r1 - r0 + 1, c1 - c0 + 1), np.nan)
    odd = []
    with z.open(member) as f:
        for _, el in ET.iterparse(f):
            if el.tag.rsplit("}", 1)[-1] != "c":
                continue
            row, col = _cell(el.get("r"))
            v = el.find("m:v", NS)
            if r0 <= row <= r1 and c0 <= col <= c1 and v is not None and v.text is not None:
                text = strings[int(v.text)] if el.get("t") == "s" else v.text
                try:
                    out[row - r0, col - c0] = float(text)
                except ValueError:
                    odd.append((el.get("r"), text))
            el.clear()
    return out, odd


def extract(workbook: Path, dest: Path) -> dict:
    """Write each map as <name>.npy and a maps.json describing them."""
    manifest = {"source_doi": DOI, "workbook": workbook.name, "workbook_sha256": sha256(workbook),
                "pixel_um": PIXEL_UM, "sliding_window_um": WINDOW_UM, "maps": {}}
    with zipfile.ZipFile(workbook) as z:
        for name, sheet, cells, quantity, unit, condition in MAPS:
            a, odd = read_range(z, sheet, cells)
            np.save(dest / f"{name}.npy", a)
            manifest["maps"][name] = {
                "file": f"{name}.npy", "sheet": sheet, "cells": cells, "shape": list(a.shape),
                "quantity": quantity, "unit": unit, "condition": condition,
                "non_finite": int(np.count_nonzero(~np.isfinite(a))),
                "text_cells": [{"cell": c, "text": t} for c, t in odd],
            }
            print(f"wrote  {name}.npy {a.shape} [{unit}] {condition}"
                  + (f"; {len(odd)} text cell(s): {odd}" if odd else ""))
        manifest["fig5_total_displacement_nm"] = displacements(z)
    (dest / "maps.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def displacements(z: zipfile.ZipFile) -> dict:
    """{paradigm: {n, median, mean, q25, q75}} of sheet Fig5 (total displacement per event, nm):
    the table behind the article's "median of 6.7 nm with wS1 activation" and the appendix's
    "12 nm is the median". Printed so the three numbers can be set side by side."""
    values, labels = read_range(z, "Fig5", "A2:B4554")
    groups: dict = {}
    for cell, text in labels:
        v = values[_cell(cell)[0] - 2, 1]
        if np.isfinite(v):
            groups.setdefault(text, []).append(float(v))
    out = {}
    for name, v in groups.items():
        q25, med, q75 = (float(q) for q in np.percentile(v, [25, 50, 75]))
        out[name] = {"n": len(v), "median": med, "mean": float(np.mean(v)), "q25": q25, "q75": q75}
        print(f"Fig5   {name}: n = {len(v)}, median {med:.2f} nm, mean {np.mean(v):.2f} nm, "
              f"quartiles {q25:.2f}-{q75:.2f} nm")
    return out


def main(argv: list | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--dest", type=Path, default=Path(__file__).resolve().parent / "lefebvre2024")
    p.add_argument("--no-extract", action="store_true", help="download and verify only")
    p.add_argument("--workbook-only", action="store_true", help="skip the movies and the text")
    args = p.parse_args(argv)
    args.dest.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        if args.workbook_only and name != WORKBOOK:
            continue
        fetch(name, args.dest)
    if not args.no_extract:
        extract(args.dest / WORKBOOK, args.dest)
    return 0


if __name__ == "__main__":
    sys.exit(main())
