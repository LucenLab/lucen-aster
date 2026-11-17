"""Make the repo root importable so tests can reach experiments/ as a package, and pin BLAS
to one thread before numpy is first imported: an in-process (serial) sweep must match a
pooled one bit for bit, and the pin in sweep.py comes too late for an already-loaded BLAS."""

import os
import sys
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
