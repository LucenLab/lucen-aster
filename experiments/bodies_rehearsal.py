"""Bodies of the rehearsal track (P08): E30, the open set analysed and scored; E36, the sealed set
analysed only. Registered by experiments/library.py through ``BODIES``. Both carry ``reading:
tissue`` and judge no claim; the set's folder comes from ``rehearsal.folder`` (relative to the
repository root unless absolute). A scenario that raises is answered by its error and the rest
still run: in P08 a crash is the answer.
"""

from __future__ import annotations

import json
from pathlib import Path

from . import recording_analysis as ra
from .rehearsal_score import score

ROOT = Path(__file__).resolve().parents[1]


def _path(p) -> Path:
    p = Path(str(p)).expanduser()
    return p if p.is_absolute() else ROOT / p


def _analyse(cfg, outdir: Path) -> tuple:
    timing: dict = {}
    scenarios = ra.analyse_set(_path(cfg["rehearsal"]["folder"]), cfg, timing, keep_going=True)
    result = ra.answers(scenarios, cfg)
    (Path(outdir) / "answers.json").write_text(json.dumps(result, indent=1, sort_keys=True), encoding="utf-8")
    errors = {k: v["error"] for k, v in scenarios.items() if v.get("error")}
    return result, timing, errors


def e30_rehearsal_open(cfg, outdir: Path, rng) -> dict:
    """Analyse every scenario of the open set, write answers.json, score it against the open set's
    own truth file (experiments/rehearsal_score.py)."""
    result, timing, errors = _analyse(cfg, outdir)
    truth = json.loads(_path(cfg["rehearsal"]["truth"]).read_text(encoding="utf-8"))
    ref = cfg["rehearsal"].get("reference_share")
    s = score(result, truth, w_um=float(cfg["analysis"]["w_um"]), reference_share=None if ref is None else float(ref))
    return {"passed": bool(result["scenarios"]) and not errors, "n_scenarios": len(result["scenarios"]), "errors": errors,
            "marks": s["marks"], "table": s["table"], "hardware": s["hardware"], "timing_s": timing,
            "open_share": s["marks"]["2"]["share"], "claims": {}, "supports": [], "refutes": [], "violation_allowed": False}


def e36_rehearsal_sealed(cfg, outdir: Path, rng) -> dict:
    """Analyse every scenario of the sealed set and write answers.json; nothing is read back."""
    result, timing, errors = _analyse(cfg, outdir)
    return {"passed": bool(result["scenarios"]) and not errors, "n_scenarios": len(result["scenarios"]), "errors": errors,
            "timing_s": timing, "claims": {}, "supports": [], "refutes": [], "violation_allowed": False}


BODIES = {"E30": e30_rehearsal_open, "E36": e36_rehearsal_sealed}
