"""experiments/mismatch_channel.py: E24's rows that need a finite band, on one point target
through synth.fmc and the front end. Tolerance of the gated path: 1e-6 (as E11)."""

from pathlib import Path

import numpy as np
import pytest

from asterism.forward.primitives import Centroid
from asterism.units import Q_
from experiments import mismatch_channel as mc
from experiments.registry import resolve_config

ROOT = Path(__file__).resolve().parents[1]
F0_MHZ = 2.0


def _cfg(**channel) -> dict:
    cfg = resolve_config(ROOT / "configs" / "experiments" / "E24_tolerances.yaml")
    cfg["e24"]["channel"].update({"n_elements": 16, **channel})
    return cfg


@pytest.fixture(scope="module")
def bench():
    return mc.Bench(_cfg())


def _rel(a, b) -> float:
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def test_the_channel_path_reproduces_the_operator_for_a_point_target(bench):
    for x in (0.0, 10000.0):
        K = bench.op0.K(Centroid(Q_(x, "um"), 1.0 + 0j, 0))
        assert _rel(bench.matrix(x), K) < 1e-6


def test_a_delay_is_a_phase_at_the_carrier_while_the_gate_holds_the_echo(bench):
    tau_us = 2e-3 * np.random.default_rng(1).normal(size=bench.op0.shape[0])       # 2 ns rms
    phase = np.exp(-2j * np.pi * F0_MHZ * (tau_us[:, None] + tau_us[None, :]))
    K = bench.op0.K(Centroid(Q_(0.0, "um"), 1.0 + 0j, 0))
    assert _rel(bench.matrix(0.0, delays_us=tau_us), K * phase) < 1e-6
    assert _rel(bench.matrix(0.0, delays_us=tau_us), K) > 1e-2                     # and it is not nothing


def test_a_gate_that_cuts_the_echo_is_an_operator_error_and_a_wide_one_is_not(bench):
    """Margin -1 us: the flat part starts 1 us after the first echo, well inside a taper some
    3 us long, so the first arrivals are weighted down by tens of per cent: far above 1e-3."""
    wide, cut = bench.residue(bench.matrix(0.0, gate_margin_us=3.0), 0.0), bench.residue(bench.matrix(0.0, gate_margin_us=-1.0), 0.0)
    assert wide < 1e-6 < 1e-3 < cut


def test_reach_is_linear_between_neighbours_and_names_the_end_it_lies_beyond():
    r = mc.reach([3.0, 1.0, 0.0, -1.0], [0.0, 0.0, 0.02, 0.06], 0.04)
    assert r["status"] == "bracketed" and r["value"] == pytest.approx(-0.5)
    assert mc.reach([1.0, 2.0], [0.5, 0.9], 0.04) == {"status": "already at the mildest", "value": 1.0}
    assert mc.reach([1.0, 2.0], [0.0, 0.01], 0.04) == {"status": "not reached", "value": 2.0}


def test_rows_delay_is_first_order_and_one_screen_absorbs_it():
    rows = {r["property"]: r for r in mc.channel_rows(_cfg())}
    assert set(rows) == {"per-element delay", "pulse bandwidth", "range gate margin"}
    d = rows["per-element delay"]
    assert len(d["values"]) == 7 == len(d["eps_r"]) and d["unit"] == "ns rms"
    slope = np.array(d["eps_r"][:3]) / np.array(d["values"][:3])                   # eps_r per ns, small delays
    assert np.allclose(slope, np.sqrt(2.0) * 2 * np.pi * F0_MHZ * 1e-3, rtol=0.35)   # sqrt(2) 2 pi f0 tau
    assert max(d["eps_r_after_screen"]) < 1e-5 and d["threshold"]["status"] == "bracketed"
    assert 0.5 < d["threshold"]["value"] / 2.1 < 2.0                               # the first-order estimate, 2.1 ns
    g = rows["range gate margin"]
    assert g["eps_r"][0] < 1e-6 and g["eps_r"][-1] > 1e-3 and g["values"][0] > g["values"][-1]
    b = rows["pulse bandwidth"]
    assert b["eps_r"][0] < 1e-6 and b["eps_r"][-1] > b["eps_r"][0]
