"""asterism -- falsification harness for the Asterism recursive p=1 estimator.

Design document: docs/design/asterism_sim_spec.md. Plan: docs/PLAN.md. Evidence: docs/FINDINGS.md.
Claims under test: docs/ASTER_Appendix_C.pdf, sections C.3-C.4, D.2, E.3-E.8.

Public APIs take and return pint quantities (invariant 8). Import ``ureg`` and
``Q_`` from :mod:`asterism.units`; never build a second registry.
"""

__version__ = "0.5.1"   # 0.5.1: a sampled gain field has zero slope beyond its outer samples (it holds its value there)
                        # 0.5.0: asterism.tissue; a second reading in the ledger; self-calibration scales a sampled field
                        # 0.4.0: kind is a coordinate of the joint refit; the fit stays inside the ROI
                        # 0.3.0: fit -- width held or a coherent free nuisance (edges and blobs were mis-located)
                        # 0.2.0: build step 5 -- validation (held-out, bootstrap, remount), decode basis, E6, E7
                        # 0.1.1: step-4 fixes -- E5 variant/refit, residue re-detection, listed claims only, sweep inheritance
                        # 0.1.0: build step 4 -- leak projection, refit, split guard, smooth screen, calibration

# Build-order step at which each subpackage was built (spec section 8). All six steps are
# done (docs/PLAN.md): the table records the order, it no longer says what is missing.
BUILD_ORDER = {
    "units": 1, "constants": 1, "geometry": 1, "forward.steering": 1, "forward.psf": 1,
    "forward.clutter": 2, "forward.skull": 2, "forward.noise": 2,
    "estimator.whiten": 2, "estimator.detect": 2, "estimator.fit": 2,
    "estimator.peel": 3, "metrics.depth": 3,
    "calibration": 4, "estimator.refit": 4, "estimator.split_guard": 4,
    "validate": 5, "estimator.decode": 5,
    "report": 6,
}


class NotBuiltYet(NotImplementedError):
    """What a stub raised while the package was being built; ``step`` is the spec section 8
    build-order step. No stub is left to raise it. Kept because experiments/run.py still
    turns it into exit code 2."""

    def __init__(self, what: str, step: int):
        self.step = step
        super().__init__(f"{what} is not implemented yet (build-order step {step})")
