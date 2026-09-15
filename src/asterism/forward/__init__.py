"""Forward model in raw Tx-Rx matrix coordinates (build steps 1-2).

steering -> psf -> operator -> primitives are the signal path; skull,
clutter, motion and noise are the corruptions applied to it. Nothing here
beamforms: spec 2.1 is the reason.
"""
