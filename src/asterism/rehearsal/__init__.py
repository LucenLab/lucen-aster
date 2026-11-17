"""The generator of P08's blind rehearsal recordings, written from ``docs/protocols/P08_generator_brief.md``.

Its author has not read the estimator or the simulators that feed it, and the package imports
nothing of ``asterism`` but ``units``, ``geometry.array`` and ``io.recording`` (a test walks its
imports, and another checks that importing it loads no estimator, simulator or experiment). The
physics is in :mod:`.physics`, the hidden draws and the blocks in :mod:`.scene`, the files and the
command line in :mod:`.generate` (not imported here, so that ``python -m`` runs it cleanly).
"""
