"""E2 judges its claims at the full integration, whatever the order of the sweep.

The quoted pilot figure (C2-arfi-rho-pilot, 78.8 dB) is for 600 s: schedule() gives 78.66 dB
there and 10 log10(600 / T) dB less at a shorter T. Run 6769e396713d read it from the first
cell of its sweep, the 3 s one, and refuted a claim that the 600 s cell supports; run
69fb89ab6b81 replaced it, and nothing tested the choice of cell.

This drives the E2 body itself in small -- 16 elements, two seeds, two arms, and three
integration times with the longest in the middle, so that neither "the first cell" nor "the
last cell" is the right answer -- and checks which cell each claim was read from.
"""

import json
import math
from pathlib import Path

import pytest

from asterism.calibration.arfi import schedule
from asterism.constants import ISPTA_CAP
from asterism.units import Q_
from experiments.library import e2_calibration
from experiments.registry import resolve_config

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "experiments" / "E2_calibration.yaml"
TIMES = [10, 600, 3]                    # seconds; the longest is neither the first cell nor the last
QUOTED_DB = 78.8                        # C.2, for 600 s


def tiny() -> dict:
    """E2_calibration with 16 elements, two seeds, no drift axis and the leak arms left out: seconds."""
    cfg = resolve_config(CONFIG)
    cfg["array"]["n_elements"] = 16
    cfg["run"].update({"seeds": 2, "seed_base": 0})
    cfg["sweep"] = {"noise.integration_s": TIMES, "calibration.arm": ["no_pilot", "pilot"]}
    cfg["_workers"] = 1                 # in this process: six cells do not need a pool
    return cfg


def schedule_db(cfg: dict, seconds: float) -> float:
    """The pilot SNR the config's push train reaches in ``seconds``, from schedule() directly."""
    arfi = cfg["calibration"]["arfi"]
    return schedule(Q_(float(arfi["push_us"]), "us"), Q_(float(arfi["rate_per_s"]), "1/s"), Q_(float(seconds), "s"),
                    ISPTA_CAP, n_patches=int(cfg["isoplanatic"]["n_patches"])).rho_pilot_db


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    cfg = tiny()
    outdir = tmp_path_factory.mktemp("e2")
    return cfg, outdir, e2_calibration(cfg, outdir, None)


def test_the_pilot_schedule_claim_is_judged_at_the_longest_integration_time(run):
    cfg, _, out = run
    claim = out["claims"]["C2-arfi-rho-pilot"]
    assert claim["measured"] == pytest.approx(schedule_db(cfg, max(TIMES)), abs=1e-9)
    assert claim["measured"] == pytest.approx(78.66, abs=0.01)
    assert claim["agrees"] and "C2-arfi-rho-pilot" in out["supports"]
    # the test can tell: read at the first or the last cell of this sweep, the same schedule is
    # 17.8 and 23.0 dB lower and the claim would have been refuted (the tolerance is 1 dB)
    for seconds in (TIMES[0], TIMES[-1]):
        assert schedule_db(cfg, seconds) == pytest.approx(78.66 - 10 * math.log10(600 / seconds), abs=0.01)
        assert abs(schedule_db(cfg, seconds) - QUOTED_DB) > 1.0
    assert out["sweep"]["n_cells"] == 6 and out["passed"]


def test_the_residue_claim_and_the_no_pilot_leak_are_read_from_the_longest_cell_of_their_arm(run):
    """C2-residue-removed is the pilot arm's deviation from sqrt(N) at the full integration: the
    number in the claim is the one in the 600 s cell of that arm on disk, and every other cell
    holds another number, so the cell is pinned. The no-pilot arm's leak against the source is
    reported beside the claims (it stood in for C3-eps-cal-p1 until E9_eps_floor judged that
    claim as written); only its arm can be pinned: without drift it is the same clutter
    through the same null at every T."""
    _, outdir, out = run
    cells = {}
    for f in outdir.glob("cells/*/metrics.json"):
        m = json.loads(f.read_text(encoding="utf-8"))
        cells[(m["cell"]["calibration.arm"], m["cell"]["noise.integration_s"])] = m["summary"]
    longest = max(TIMES)
    assert set(cells) == {(arm, t) for arm in ("no_pilot", "pilot") for t in TIMES}

    residue = out["claims"]["C2-residue-removed"]["measured"]
    assert residue == pytest.approx(cells[("pilot", longest)]["sqrt_n_deviation_db"]["mean"], abs=1e-12)
    assert all(abs(s["sqrt_n_deviation_db"]["mean"] - residue) > 1e-6 for key, s in cells.items() if key != ("pilot", longest))

    assert "C3-eps-cal-p1" not in out["claims"]
    leak = out["no_pilot_leak"]["leak_ratio_db"]
    assert leak == pytest.approx(cells[("no_pilot", longest)]["leak_ratio_db"]["mean"], abs=1e-12)
    assert all(abs(cells[("pilot", t)]["leak_ratio_db"]["mean"] - leak) > 1e-6 for t in TIMES)



def test_the_harmonic_remedy_repairs_the_pilot_solve_at_a_commensurate_harmonic(tmp_path):
    """E2 in small with an 8 nm harmonic at 0.72 Hz and no jitter: without the remedy the screen
    solved from the pilot pairs is useless (eps of order one); with it the solve is where it is
    without any harmonic. The arms share every draw."""
    cfg = resolve_config(ROOT / "configs" / "experiments" / "E2_harmonic.yaml")
    cfg["array"]["n_elements"] = 16
    cfg["run"].update({"seeds": 2, "seed_base": 0, "save_raw_matrices": False})
    cfg["sweep"] = {"calibration.arm": ["pilot"], "clutter.harmonic_hz": [0.72], "calibration.arfi.jitter": [0.0],
                    "calibration.harmonic_remedy": ["none", "regress"]}
    out = e2_calibration(cfg, tmp_path, None)
    eps = {g["axes"]["calibration.harmonic_remedy"]: g["achieved_eps_cal"]["mean"][-1] for g in out["groups"]}
    assert eps["none"] > 0.3 and eps["regress"] < 0.1 * eps["none"]
    quiet = resolve_config(ROOT / "configs" / "experiments" / "E2_harmonic.yaml")
    quiet["array"]["n_elements"] = 16
    quiet["run"].update({"seeds": 2, "seed_base": 0, "save_raw_matrices": False})
    quiet["clutter"]["harmonic_rms_nm"] = 0.0
    quiet["sweep"] = {"calibration.arm": ["pilot"], "clutter.harmonic_hz": [0.72], "calibration.arfi.jitter": [0.0],
                      "calibration.harmonic_remedy": ["none"]}
    ref = e2_calibration(quiet, tmp_path / "quiet", None)["groups"][0]["achieved_eps_cal"]["mean"][-1]
    assert eps["regress"] == pytest.approx(ref, rel=0.2)
    cfg["calibration"]["harmonic_remedy"] = "nonsense"
    cfg["sweep"] = {"calibration.arm": ["pilot"]}
    with pytest.raises(ValueError, match="harmonic_remedy"):
        e2_calibration(cfg, tmp_path / "bad", None)
