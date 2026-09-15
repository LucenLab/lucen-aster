"""Unit registry and the dB convention.

Invariant 8 (spec section 6): every public function signature carries pint
units; a bare float at an interface is a test failure. The prototype lost an
afternoon to a sound speed entered in um/s that was wrong by 10^3, which
silently produced a 0.2 um PSF and a superficially sensible-looking peel.

There is exactly one registry. Import ``ureg`` and ``Q_`` from here.
Quantities from different registries do not interoperate.

Spatial frequency
-----------------
pint's built-in ``cycle`` is an alias of ``turn`` = 2*pi radian, so
``(2*NA/lam).to("cycle/mm")`` would be wrong by 2*pi. Use ``cycle_per_mm``
(defined below as a plain 1/mm) for every k-space quantity.

Decibels -- the one sanctioned exception to invariant 8
-------------------------------------------------------
pint's logarithmic units assume 10*log10 (power). The appendix quotes
AMPLITUDE ratios: 12 nm / 8 nm = +3.5 dB, sqrt(30000) blocks = +44.8 dB, and
the octave law at gamma = 0.5 is 12.04 dB = 20*log10(4). SNRs therefore
travel as plain floats whose names end in ``_db`` and are converted only
through :func:`db_from_amplitude_ratio` and :func:`amplitude_ratio_from_db`.
Nothing else in the package may call ``log10`` on an SNR. Invariant 6 checks
the convention, not just the value.
"""

from __future__ import annotations

import functools
import inspect
from typing import Any, Callable

import numpy as np
import pint

ureg = pint.UnitRegistry()
ureg.define("cycle_per_mm = 1 / millimeter = cpmm")
Q_ = ureg.Quantity
Quantity = pint.Quantity

DB_CONVENTION = "amplitude"  # 20*log10. Pinned here and in configs/base.yaml.
_DB_SCALE = 20.0


class BareFloatError(TypeError):
    """A bare number was passed where a pint Quantity is required."""


def require_quantity(value: Any, dimensionality: str, name: str = "value") -> Quantity:
    """Assert ``value`` is a pint Quantity of the given dimensionality and return it."""
    if not isinstance(value, pint.Quantity):
        raise BareFloatError(
            f"{name} must be a pint Quantity with dimensionality {dimensionality}; "
            f"got bare {type(value).__name__}"
        )
    if not value.check(dimensionality):
        raise pint.DimensionalityError(value.units, dimensionality)
    return value


def quantities(**dims: str) -> Callable:
    """Decorator enforcing invariant 8 on the named arguments.

    >>> @quantities(f="[frequency]", c="[length]/[time]")
    ... def wavelength(f, c): ...
    """

    def deco(fn: Callable) -> Callable:
        sig = inspect.signature(fn)

        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            bound = sig.bind(*args, **kwargs)
            bound.apply_defaults()
            for name, dim in dims.items():
                if name in bound.arguments and bound.arguments[name] is not None:
                    require_quantity(bound.arguments[name], dim, name)
            return fn(*args, **kwargs)

        wrapper.__quantity_dims__ = dims
        return wrapper

    return deco


def db_from_amplitude_ratio(ratio):
    """20*log10(ratio). The only place dB is made from a ratio."""
    return _DB_SCALE * np.log10(np.asarray(ratio, dtype=float))


def amplitude_ratio_from_db(db):
    """10**(db/20). The only place a ratio is made from dB."""
    return 10.0 ** (np.asarray(db, dtype=float) / _DB_SCALE)


def magnitude(q: Quantity, unit: str) -> np.ndarray:
    """Strip units at an internal numerical boundary. Never at a public interface."""
    return np.asarray(q.to(unit).magnitude)
