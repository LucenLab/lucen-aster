"""Probe (not an experiment): does a lone source behind a wave-simulated skull sit at its bound?

E22 fixed in advance that, with the skull's own table as the model, a lone source's rms error
over its CRB is within 1.10. Its lone-source cells hold 16 seeds per skull, and neither the null
(with the true table the modelled null IS the true one) nor the SNR (the same unit noise,
scaled) adds an independent draw: 48 draws in all, whose rms is known to 10 %. This runs the
same per-seed body (experiments/skull_seed.py, one source, model M5, truth null) on more seeds
of one skull and prints the rms and the mean of error / CRB with what chance alone allows.

    PYTHONPATH=src python experiments/probes/skull_lone_probe.py --kind slab --seeds 200
    PYTHONPATH=src python experiments/probes/skull_lone_probe.py --kind layered --seeds 48

The flat slab has no realisation, so its table is solved once (or read from
ASTERISM_FULLWAVE_CACHE); every other skull is solved per seed, about 10 s each.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments import skull_seed as ss                               # noqa: E402
from experiments.registry import resolve_config                        # noqa: E402


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kind", default="slab")
    ap.add_argument("--thickness", type=float, default=4.0)
    ap.add_argument("--seeds", type=int, default=200)
    ap.add_argument("--seed-base", type=int, default=2000)
    ap.add_argument("--rho", type=float, default=48.3)
    a = ap.parse_args(argv)
    cfg = ss.lone_config(resolve_config(ROOT / "configs" / "experiments" / "E22_fullwave_estimator.yaml"))
    cfg = {k: v for k, v in cfg.items() if k != "sweep"}
    cfg["fullwave"].update({"case": [a.kind, a.thickness], "model": "M5"})
    cfg["estimator"]["null"] = "truth"
    cfg["noise"]["rho_agg_db"] = a.rho
    cache = os.environ.get("ASTERISM_FULLWAVE_CACHE")
    if cache and a.kind == "slab":                 # with a cache every model would be fitted for each new skull
        cfg["_fullwave_cache"] = cache
    z, false, missed = [], 0, 0
    for seed in range(a.seed_base, a.seed_base + a.seeds):
        rec, _ = ss.run_seed(cfg, seed)
        false += rec["n_false_features"]
        if rec["level0_located"]:
            z.append(rec["level0_error_over_crb"])
        else:
            missed += 1
    z = np.asarray(z)
    n = z.size
    rms, mean = float(np.sqrt(np.mean(z**2))), float(z.mean())
    print(f"{a.kind} {a.thickness:g} mm, model M5, truth null, {a.rho:g} dB, seeds {a.seed_base}..{a.seed_base + a.seeds - 1}")
    print(f"  located {n} of {a.seeds}, false features {false}")
    print(f"  rms error / CRB  {rms:.3f}   (an efficient estimator: 1 +- {1 / np.sqrt(2 * n):.3f}; the mark is 1.10)")
    print(f"  mean error / CRB {mean:+.3f}   (no bias: 0 +- {1 / np.sqrt(n):.3f})")


if __name__ == "__main__":
    main()
