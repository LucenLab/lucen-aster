"""The operator the peel runs with on tissue.

Something that moves does not add an echo; it changes the one its scatterers already return.
The template of a displaced point is therefore the displacement kernel dE/dz
(forward.displacement), not the point response E. The kernel is rank 2 and
``DisplacementOperator`` deliberately offers no ``A_tx`` / ``A_rx`` / ``gram``, which is what the
evidence maps of ``estimator.detect`` are built from, so it could be fitted with but not peeled
with.

``TissueOperator`` puts the two together: templates, derivatives and responses come from the
kernel; the evidence maps come from the point operator at the same positions. The two differ by
1-5 % of the template across the ROI (E12), which costs a detection that share of its evidence
and moves nothing: every accepted candidate is then fitted, subtracted and refitted with the
kernel. ``detect``, ``fit``, ``peel``, ``refit`` and the split guard run on it unchanged.

Its amplitudes are a reflectivity times a displacement in nm (the kernel is per nm).
"""

from __future__ import annotations

import dataclasses

import numpy as np

from asterism.forward.displacement import DisplacementOperator


class TissueOperator:
    def __init__(self, kernel: DisplacementOperator):
        self.kernel = kernel
        self.base = kernel.base

    # -- templates: the displacement kernel -----------------------------------------------------
    def K(self, theta) -> np.ndarray:
        return self.kernel.K(theta)

    def dK_dx(self, theta) -> np.ndarray:
        return self.kernel.dK_dx(theta)

    def dK_dwidth(self, theta) -> np.ndarray:
        return self.kernel.dK_dwidth(theta)

    def nuisance_basis(self, theta) -> np.ndarray:
        return self.kernel.nuisance_basis(theta)

    def response(self, field, *, raw: bool = False) -> np.ndarray:
        return self.kernel.response(field, raw=raw)

    def point_response(self, x_um: float) -> np.ndarray:
        return self.kernel.point_response(x_um)

    def unit_amplitude(self, theta):
        return self.kernel.unit_amplitude(theta)

    # -- geometry, and what the evidence maps read: the point operator ---------------------------
    @property
    def grid(self) -> np.ndarray:
        return self.base.grid

    @property
    def dx(self) -> float:
        return self.base.dx

    @property
    def n_nodes(self) -> int:
        return self.base.n_nodes

    @property
    def shape(self) -> tuple:
        return self.base.shape

    @property
    def A_tx(self) -> np.ndarray:
        return self.base.A_tx

    @property
    def A_rx(self) -> np.ndarray:
        return self.base.A_rx

    @property
    def gram(self) -> np.ndarray:
        return self.base.gram

    # -- the instrument without some receive channels (validate.heldout) -------------------------
    def restrict_rx(self, cols, widths: dict | None = None) -> "TissueOperator":
        """This operator with only the receive elements ``cols``: the point operator restricted by
        ``validate.heldout.restrict_rx`` (its gains and amplitude conventions kept), the kernel
        rebuilt on it with the same step and axis."""
        from asterism.validate.heldout import restrict_rx

        return TissueOperator(dataclasses.replace(self.kernel, base=restrict_rx(self.base, cols, widths)))
