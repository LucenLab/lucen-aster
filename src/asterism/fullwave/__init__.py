"""Full-wave truth for the skull premise (design: docs/design/fullwave_design.md).

The harness's forward model lets a skull act on the Tx-Rx operator as one complex gain per
element and isoplanatic patch (forward/skull.py). This package tests that premise against a
wave solver instead of assuming it:

helmholtz   2-D frequency-domain finite-difference Helmholtz solver for a heterogeneous
            fluid (sound speed, density, absorption) with PML boundaries
skull       a seeded synthetic layered skull (outer table, diploe, inner table) on that grid
screen      the least-squares per-element screen of a patch, and the operator error it leaves

Nothing here is imported by the estimator: it is a separate source of truth.
"""
