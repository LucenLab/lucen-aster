"""The Asterism estimator (Algorithm 1) and the fixed-basis live decoder.

whiten -> detect -> fit -> split_guard -> subtract -> (refit) -> repeat is
:func:`asterism.estimator.peel.peel`. decode is the 35 ms live path.
"""
