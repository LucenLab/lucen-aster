"""Time-domain channel-data synthesis: the independent data path.

scatter -> fmc produce what the elements record, sample by sample, for a set of point
scatterers at rest and displaced. Nothing here imports :mod:`asterism.forward`
(``tests/test_synth.py`` asserts it): the spreading law, the obliquity and the phase sign
are written out again, so that agreement with ``forward.operator`` through
:mod:`asterism.acquisition.frontend` is a test of both and not an identity. The derivation
is in docs/design/measurement_chain.md.
"""
