"""The sweep driver: cell expansion, a real 2-cell run, resume, and bitwise reproducibility
(invariant 9) serial and seed-parallel, plus the discovery curve on synthetic data."""

import json
from pathlib import Path

import numpy as np
import pytest

from asterism.metrics.discovery import db_per_octave, discovery_curve
from experiments.registry import config_hash, resolve_config
from experiments.sweep import cells_of, expand, run_sweep, set_path

ROOT = Path(__file__).resolve().parents[1]


def tiny_config() -> dict:
    """32 elements, 2 levels, 2 rho cells, 2 seeds -- a full run in ~10 s."""
    cfg = resolve_config(ROOT / "configs" / "patch_2mhz_na030.yaml")
    cfg["name"] = "tiny"
    cfg["experiment"] = "E3"
    cfg["array"]["n_elements"] = 32
    cfg["scene"].update({"n_levels": 2, "kinds": ["centroid"], "gamma": 0.5})
    cfg["run"].update({"seeds": 2, "seed_base": 0, "save_raw_matrices": False})
    cfg["sweep"] = {"noise.rho_agg_db": [48.0, 66.0]}
    return cfg


def test_expand_and_set_path():
    cells = expand({"a.b": [1, 2], "c": {"start": 0.0, "stop": 1.0, "step": 0.5}})
    assert len(cells) == 6 and cells[0] == {"a.b": 1, "c": 0.0}
    assert set_path({}, "x.y.z", 3) == {"x": {"y": {"z": 3}}}


def test_cells_keep_bookkeeping_out_of_the_hash():
    cfg = tiny_config()
    (cell, cc), = cells_of({**cfg, "sweep": {"noise.rho_agg_db": [48.0]}})
    assert cc["_cell"] == cell and cc["noise"]["rho_agg_db"] == 48.0
    cc2 = {k: v for k, v in cc.items() if k != "_cell"}
    assert config_hash(cc) == config_hash(cc2)
    assert config_hash({**cc, "run": {**cc["run"], "n_workers": 7}}) == config_hash(cc)


def test_run_sweep_writes_cells_resumes_and_is_bitwise_reproducible(tmp_path):
    cfg = tiny_config()
    a = run_sweep(cfg, tmp_path / "a", n_workers=1)
    assert a["n_cells"] == 2 and a["n_resumed"] == 0
    for c in a["cells"]:
        d = tmp_path / "a" / "cells" / c["hash"]
        assert (d / "metrics.json").exists() and (d / "raw.npz").exists() and (d / "config.yaml").exists()
        assert c["summary"]["n_seeds"] == 2 and len(c["records"]) == 2
        for r in c["records"]:
            assert abs(r["measured_rho_agg_db"] - r["rho_agg_db"]) < 0.2          # invariant 6
            assert r["n_levels"] == 2 and 0 <= r["ell_realised"] <= 2
    # resume: nothing re-runs, files untouched
    stamp = {c["hash"]: (tmp_path / "a" / "cells" / c["hash"] / "metrics.json").stat().st_mtime_ns for c in a["cells"]}
    b = run_sweep(cfg, tmp_path / "a", n_workers=1)
    assert b["n_resumed"] == 2
    assert all((tmp_path / "a" / "cells" / h / "metrics.json").stat().st_mtime_ns == t for h, t in stamp.items())
    # reproducibility: a fresh root gives the same hashes of Y and of the final residual, per seed
    c = run_sweep(cfg, tmp_path / "c", n_workers=1)
    for x, y in zip(a["cells"], c["cells"]):
        assert x["hash"] == y["hash"]
        for rx, ry in zip(x["records"], y["records"]):
            assert rx["sha256_Y"] == ry["sha256_Y"] and rx["sha256_residual"] == ry["sha256_residual"]
            assert rx["peel_x_um"] == ry["peel_x_um"]
    # parallelism (one task per seed, spawned workers) cannot change a result: metrics.json is
    # byte-identical to the serial run's and the raw arrays are equal, cell by cell
    p = run_sweep(cfg, tmp_path / "p", n_workers=3)
    assert p["n_workers"] == 3 and p["n_resumed"] == 0
    for x in a["cells"]:
        da, dp = (tmp_path / r / "cells" / x["hash"] for r in ("a", "p"))
        assert (dp / "metrics.json").read_bytes() == (da / "metrics.json").read_bytes()
        with np.load(da / "raw.npz") as ra, np.load(dp / "raw.npz") as rp:
            assert ra.files == rp.files
            assert all(np.array_equal(ra[k], rp[k]) for k in ra.files)


def test_discovery_curve_recovers_a_synthetic_slope():
    """Seeds discover level l once rho exceeds 10 + 12.04 * l dB (plus noise): the primary
    estimate returns ~12.04 dB per level with a CI that contains it."""
    rng = np.random.default_rng(0)
    rho = np.arange(12, 90, 6.0)
    n_seeds, L = 40, 5
    ell = np.zeros((rho.size, n_seeds))
    for i, r in enumerate(rho):
        thresholds = 10 + db_per_octave(0.5) * np.arange(1, L + 1)[None, :] + rng.normal(0, 3.0, size=(n_seeds, L))
        ell[i] = (r >= thresholds).cumprod(axis=1).sum(axis=1)
    out = discovery_curve(ell, rho, n_levels=L, n_boot=300)
    assert out["db_per_level"] == pytest.approx(12.04, abs=1.5)
    lo, hi = out["db_per_level_ci95"]
    assert lo <= 12.04 <= hi
    assert np.isfinite(out["db_per_level_secondary"])
