"""Tissue as the estimator would meet it: scatterers that are displaced, not sources.

The harness's forward model (``asterism.forward``) treats a displacement in nm as a source
strength on a uniformly reflecting sheet. Here the medium is a set of scatterers
(``asterism.synth.scatter``), a displacement moves them, and what reaches the Tx-Rx matrix is
the change in the echo they already return (docs/design/measurement_chain.md, docs/ASSUMPTIONS.md):

``medium``   the single-frequency matrix of a scatterer set and its change under a displacement
``fields``   band-limited displacement fields evaluated at scatterer positions
``nulls``    clutter nulls for a medium with speckle: from the resting matrix as carrier, from
             the scatterers when they are known, from other clutter fields on the same medium

This package may import ``asterism.forward`` and ``asterism.synth``; ``asterism.synth`` imports
neither it nor ``asterism.forward``.
"""
