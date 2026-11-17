"""Probe, run AFTER E25_depth: is its missed x-z mark the bound's or the search's?

Exploratory -- nothing here was fixed in advance and nothing here judges anything. E25's x-z arm
missed rms / CRB <= 1.10 in two of its 24 cells (the focal-sheet null, 10 mm off the axis,
dz = 0, at both SNRs), all of it from one screen of 40 whose fits ended unconverged: off the
axis the lobe is tilted in x and z, the strongest node sat two nodes from the truth along it,
and the truth fell just outside fit2d's bracket of two nodes around that node.

This probe reruns those cells (same seeds, same draws) with fit2d's ``bracket_um`` keyword set
wider, which is the one thing a caller can change without editing fit2d.py, and prints the
ratio over EVERY fitted draw beside the experiment's.

    python experiments/probes/depth_bracket_probe.py                 # the two cells, 400 um, ~3 min
    python experiments/probes/depth_bracket_probe.py --all-off-axis   # every 10 mm cell of the arm

Measured 2026-11-17 (128 elements): see the lines the script prints; the summary is in the
track's report. A wider bracket is a remedy for this failure only: it has not been run on the
lateral 2-D patch, where the default bracket is what the tests hold.
"""

from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments import depth_seed                                # noqa: E402
from experiments.registry import resolve_config, seeds            # noqa: E402


def cell(cfg: dict, x_mm, dz_mm, rho_db: float, null: str, bracket_um) -> dict:
    c = copy.deepcopy(cfg)
    c["depth"].update({"arm": "xz_fit", "x_mm": x_mm, "dz_mm": dz_mm, "clutter_null": null})
    c["depth"]["xz_fit"]["bracket_um"] = bracket_um
    c["noise"]["rho_agg_db"] = rho_db
    return depth_seed.summarise([depth_seed.run_seed(c, s)[0] for s in seeds(c)])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bracket-um", type=float, default=400.0)
    ap.add_argument("--all-off-axis", action="store_true", help="every 10 mm cell of the arm, not only the two that missed")
    a = ap.parse_args(argv)
    cfg = resolve_config(ROOT / "configs" / "experiments" / "E25_depth.yaml")
    sweep = cfg["depth"]["xz_fit"]["sweep"]
    cells = ([(10, dz, rho, null) for null in sweep["depth.clutter_null"] for rho in sweep["noise.rho_agg_db"]
              for dz in sweep["depth.dz_mm"]] if a.all_off_axis
             else [(10, 0, rho, "focal_sheet") for rho in sweep["noise.rho_agg_db"]])
    for x_mm, dz_mm, rho, null in cells:
        for bracket in (None, a.bracket_um):
            s = cell(cfg, x_mm, dz_mm, rho, null, bracket)
            print(f"x {x_mm} mm, dz {dz_mm} mm, {rho} dB, {null:11s}, bracket {'2 nodes' if bracket is None else f'{bracket:g} um':8s}: "
                  f"rms / CRB x {s['rms_over_crb']['x']:.3f} z {s['rms_over_crb']['z']:.3f} over {s['n_draws']} draws; converged "
                  f"{s['converged_fraction']:.4f}; seeds with unconverged fits {s['seeds_with_unconverged_fits']}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
