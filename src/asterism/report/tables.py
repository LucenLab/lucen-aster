"""Regenerate every appendix table from measured results (spec 7).

One function per table. Each reads results/<hash>/metrics.json for the runs
the claim ledger points to; a table that cannot be regenerated prints
``unsupported`` in the cell rather than the appendix number.
"""

from __future__ import annotations

from pathlib import Path

from .. import NotBuiltYet


def table_c1_operating_points(results: Path) -> str:
    """C.1: f, NA, measured w_2way, k_max, paraxial discrepancy -- from E1."""
    raise NotBuiltYet("report.tables.table_c1_operating_points", step=6)


def table_c4_quotable_numbers(results: Path) -> str:
    """C.4: boundary / centroid precision, discovery floor -- from E3, with gamma attached."""
    raise NotBuiltYet("report.tables.table_c4_quotable_numbers", step=6)


def table_d2_resolution_and_floor(results: Path) -> str:
    """D.2: four operating points -- from E1 + E3, with gamma attached."""
    raise NotBuiltYet("report.tables.table_d2_resolution_and_floor", step=6)


def table_e8_binding_floors(results: Path) -> str:
    """E.8: which floor binds -- from E2, E3, E7."""
    raise NotBuiltYet("report.tables.table_e8_binding_floors", step=6)


if __name__ == "__main__":
    for fn in (table_c1_operating_points, table_c4_quotable_numbers,
               table_d2_resolution_and_floor, table_e8_binding_floors):
        try:
            print(fn(Path("results")))
        except NotBuiltYet as e:
            print(f"{fn.__name__}: {e}")
