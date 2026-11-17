"""Probe (not an experiment): over what width of the ROI does a low-order model hold a skull?

E20 fits its models over the whole 28 mm ROI. E13 asked the same of ONE screen over a patch and
found 0.3 mm at 2e-2. This asks it of the models between: one screen (M1), one screen on the
nominal plate (M2), one thin screen bare and on the plate (M4_1, M4p_1), fitted to the true table
on a patch of the given width about the axis. Printed: the patch-mean registered two-way error
per model and width, mean over the seeds, and the widest patch under each bar.

    PYTHONPATH=src python experiments/probes/skull_patch_probe.py [--seeds 4] [--kind layered] [--thickness 4.0]

Reads solved tables from ASTERISM_FULLWAVE_CACHE if it is set.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from asterism.fullwave import tabulate as tb                             # noqa: E402
from experiments.registry import resolve_config                          # noqa: E402
from experiments.skull_models import BARS, fit_models, two_way_errors    # noqa: E402
WIDTHS_MM = (1.0, 2.0, 3.0, 5.0, 7.5, 10.0, 15.0, 20.0, 28.0)
MODELS = ("M1", "M2", "M4_1", "M4p_1")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--kind", default="layered")
    ap.add_argument("--thickness", type=float, default=4.0)
    a = ap.parse_args(argv)
    cfg = resolve_config(ROOT / "configs" / "experiments" / "E20_skull_model_order.yaml")
    cfg = {k: v for k, v in cfg.items() if k != "sweep"}
    cfg["fullwave"]["skull"].update({"kind": a.kind, "thickness_mm": a.thickness})
    spec = {**cfg["models"], "screens": [1], "screens_on_plate": [1]}
    base = int(cfg["run"]["seed_base"])
    errors = {m: np.zeros((a.seeds, len(WIDTHS_MM))) for m in MODELS}
    for i in range(a.seeds):
        r = tb.responses(cfg, base + i, cache=os.environ.get("ASTERISM_FULLWAVE_CACHE"))
        A = tb.steering(cfg, r.element_x_um, r.x_um, float(r.depths_um[0]))
        for j, width in enumerate(WIDTHS_MM):
            cols = np.abs(r.x_um) <= 500.0 * width
            fits = fit_models(r.T[:, cols], r.T_plate[:, cols], A[:, cols], r.element_x_um, r.x_um[cols],
                              float(r.depths_um[0]), spec, only=list(MODELS))
            for m in MODELS:
                errors[m][i, j] = two_way_errors(r.T[:, cols], fits[m].table, A[:, cols], r.x_um[cols])[1].mean()
    print(f"{a.kind} {a.thickness:g} mm, {a.seeds} seeds from {base}: registered two-way error on a patch about the axis")
    print("width mm " + " ".join(f"{w:9g}" for w in WIDTHS_MM))
    for m in MODELS:
        mean = errors[m].mean(axis=0)
        widest = {f"{bar:g}": max([w for w, e in zip(WIDTHS_MM, mean) if e < bar], default=None) for bar in BARS}
        print(f"{m:8s} " + " ".join(f"{e:9.2e}" for e in mean) + f"   widest patch under each bar: {widest}")


if __name__ == "__main__":
    main()
