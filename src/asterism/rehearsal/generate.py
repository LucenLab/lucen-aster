"""``python -m asterism.rehearsal.generate``: write a P08 rehearsal set and its one truth file.

    python -m asterism.rehearsal.generate --seed-hex <64 hex> --out <dir> --truth <file> --set sealed|open

writes, for every scenario, ``<out>/<scenario>/mount{0..3}.npz`` (``MatrixRecording.save``,
complex64) and ``calibration_mount{0..3}.json``, then ONE truth file at ``--truth`` holding everything
hidden; it prints the SHA-256 of every file written (``sha256sum`` format, the truth last). The truth
may not sit inside ``<out>``, where the analysis reads, and a sealed set's truth may not sit inside a
git work tree. The same seed writes the same bytes on the same machine and libraries (the float64
sine and cosine and the BLAS kernel are the build's; run with one BLAS thread as the box does).
``--elements`` and ``--blocks`` are for development and are refused for a sealed set.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from ..io.recording import FORMAT, MatrixRecording
from . import scene as rs

SOURCE = "rehearsal"          # the same in every recording: no hint
UNIT = "arbitrary"


def _header(scene: rs.Scene, draw: rs.MountDraw) -> dict:
    pos = [[float(x), 0.0, 0.0] for x in scene.nominal_x_um]
    normals = [[0.0, 0.0, 1.0] for _ in pos]
    return {"format": FORMAT, "f0_mhz": 2.0, "c_m_s": 1540.0, "tx_positions_um": pos, "tx_normals": normals,
            "rx_positions_um": pos, "rx_normals": normals, "block_s": draw.times_s.tolist(),
            "block_state": [int(v) for v in draw.state], "dead_tx": [], "dead_rx": list(scene.dead_rx),
            "unit": UNIT, "source": SOURCE}


def write_scenario(scene: rs.Scene, out_dir) -> list:
    """Write one scenario's four recordings and four calibration files under ``out_dir/<name>``."""
    folder = Path(out_dir) / scene.name
    folder.mkdir(parents=True, exist_ok=False)
    paths = []
    for j in range(rs.N_MOUNTS):
        draw = rs.mount_draw(scene, j)
        rec = MatrixRecording(_header(scene, draw), rs.mount_matrices(scene, j, draw=draw))
        paths.append(rec.save(folder / f"mount{j}.npz"))
        cal = {"gain_tx": rs._pairs(draw.cal_tx), "gain_rx": rs._pairs(draw.cal_rx)}
        path = folder / f"calibration_mount{j}.json"
        path.write_bytes(json.dumps(cal).encode("ascii"))
        paths.append(path)
    return paths


def _inside_git(path: Path) -> bool:
    return any((p / ".git").exists() for p in path.resolve().parents)


def _check_places(out_dir: Path, truth_path: Path, set_name: str) -> None:
    out, truth = out_dir.resolve(), truth_path.resolve()
    if truth == out or out in truth.parents:
        raise ValueError(f"the truth file {truth_path} may not sit inside the recordings' folder {out_dir}")
    if out.exists() and any(out.iterdir()):
        raise ValueError(f"{out_dir} is not empty: write a set into a folder of its own")
    if truth.exists():
        raise ValueError(f"{truth_path} exists: a truth file is never overwritten")
    if set_name == "sealed" and _inside_git(truth):
        raise ValueError(f"a sealed set's truth stays outside every repository; {truth_path} is inside one")


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def generate(seed_hex: str, out_dir, truth_path, set_name: str, sizes: rs.Sizes = rs.Sizes(),
             workers: int = 1) -> dict:
    """Plan and write a set; return {path: SHA-256} of every file written, the truth last."""
    scenes = rs.plan_set(seed_hex, set_name, sizes)
    out_dir, truth_path = Path(out_dir), Path(truth_path)
    _check_places(out_dir, truth_path, set_name)
    out_dir.mkdir(parents=True, exist_ok=True)
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            written = list(pool.map(write_scenario, scenes, [out_dir] * len(scenes)))
    else:
        written = [write_scenario(s, out_dir) for s in scenes]
    truth = {"set": set_name, "seed_hex": str(seed_hex).strip().lower(),
             "scenarios": {s.name: rs.truth_entry(s) for s in scenes}, "notes": rs.NOTES}
    truth_path.parent.mkdir(parents=True, exist_ok=True)
    truth_path.write_bytes(json.dumps(truth, indent=1).encode("ascii"))
    files = sorted(p for paths in written for p in paths) + [truth_path]
    return {str(p): sha256(p) for p in files}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m asterism.rehearsal.generate", description=__doc__.splitlines()[0])
    p.add_argument("--seed-hex", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--truth", required=True)
    p.add_argument("--set", required=True, choices=sorted(rs.COMPOSITION))
    p.add_argument("--workers", type=int, default=1, help="scenarios written in parallel (at most 6 on the box)")
    p.add_argument("--elements", type=int, default=64, help="development only")
    p.add_argument("--blocks", type=int, nargs=2, default=(6000, 1500), metavar=("MAPPING", "REMOUNT"),
                   help="development only")
    args = p.parse_args(argv)
    sizes = rs.Sizes(args.elements, (args.blocks[0],) + (args.blocks[1],) * (rs.N_MOUNTS - 1))
    if args.set == "sealed" and sizes != rs.Sizes():
        p.error("a sealed set is written at the brief's sizes")
    try:
        digests = generate(args.seed_hex, args.out, args.truth, args.set, sizes, workers=max(1, args.workers))
    except ValueError as err:
        p.error(str(err))
    for path, digest in digests.items():
        print(f"{digest}  {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
