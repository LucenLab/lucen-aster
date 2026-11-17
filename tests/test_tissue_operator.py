"""tissue.operator.TissueOperator: the displacement kernel as the template, the point operator for
the evidence maps, and the peel running on the pair unchanged."""

import numpy as np

from asterism.estimator.peel import PeelConfig, peel
from asterism.estimator.whiten import build_whitener
from asterism.forward import noise as noise_model
from asterism.forward.displacement import DisplacementOperator
from asterism.forward.operator import Operator
from asterism.forward.primitives import Centroid
from asterism.forward.skull import sample_screen
from asterism.geometry.array import random_sparse
from asterism.geometry.na import aperture_from_na, k_max, wavelength
from asterism.synth.scatter import isolated
from asterism.tissue.operator import TissueOperator
from asterism.tissue.scene import Tissue
from asterism.units import Q_

LAM = wavelength(Q_(2.0, "MHz"))
Z = Q_(40.0, "mm")
ROI = Q_([-30.0, 30.0], "mm")
KC = Q_(0.18, "cycle_per_mm")
W = Q_(1084.0, "um")


def _op(n=32, seed=0):
    ap = random_sparse(n, aperture_from_na(0.30, Z), np.random.default_rng(seed))
    sc = sample_screen(1, n, n, 0.3, np.random.default_rng(seed + 1))
    return Operator(ap, ap, LAM, Z, ROI).with_gains(sc.gain_tx[0], sc.gain_rx[0])


def test_templates_are_the_kernel_and_the_evidence_maps_read_the_point_operator():
    op = _op()
    opD = DisplacementOperator(op)
    top = TissueOperator(opD)
    theta = Centroid(Q_(4321.0, "um"), 0.7 - 0.2j, 0)
    assert np.array_equal(top.K(theta), opD.K(theta)) and np.array_equal(top.dK_dx(theta), opD.dK_dx(theta))
    assert top.A_tx is op.A_tx and top.A_rx is op.A_rx and top.gram is op.gram
    assert top.shape == op.shape and top.n_nodes == op.n_nodes and top.dx == op.dx and top.grid is op.grid
    # the kernel is what one displaced scatterer does: its change per nm, to the quadratic term
    medium = Tissue(op.aperture_tx, LAM, isolated(Q_(4321.0, "um"), Z, chi=0.7 - 0.2j), op.gain_tx, op.gain_rx)
    change = medium.change(np.ones(1))
    assert np.linalg.norm(top.K(theta) - change) < 1e-6 * np.linalg.norm(change)
    top.__dict__.setdefault("_detect_cache", {})                      # detect keeps its cache on the operator


def test_the_peel_finds_displaced_scatterers_with_it():
    """Three displaced point scatterers, 6 w apart, 24 dB between the strongest and the weakest:
    peeled in order of strength, each within a tenth of the width, nothing else accepted."""
    op = _op()
    top = TissueOperator(DisplacementOperator(op))
    Wn = build_whitener(top, KC, k_max(LAM, 0.30))
    truth = [(-9000.0, 12.0), (2500.0, 3.0 * np.exp(0.7j)), (11000.0, 0.75 * np.exp(-1.9j))]
    Y = sum(top.K(Centroid(Q_(x, "um"), a, i)) for i, (x, a) in enumerate(truth))
    sigma = float(np.linalg.norm(Wn.apply(top.K(Centroid(Q_(truth[0][0], "um"), truth[0][1], 0))))) / 10 ** (60.0 / 20)
    Y = Y + noise_model.sample(op.shape, sigma, np.random.default_rng(3))
    cfg = PeelConfig(gate_z_db=14.0, ell_max=8, refit=True, split_guard=True, on_reject="suppress", kinds=("centroid",))
    tr = peel(Y, top, Wn, Q_(op.grid, "um"), sigma, W, cfg)
    found = tr.positions().to("um").magnitude
    assert len(found) == 3
    for x_hat, (x, _) in zip(found, truth):
        assert abs(x_hat - x) < 108.4
