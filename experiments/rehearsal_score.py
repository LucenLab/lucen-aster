"""P08's score: the four marks of docs/protocols/P08_blind_rehearsal.md, as written there, and the
table of every mapped feature against the truth.

``answers`` is what experiments/recording_analysis.py writes (``{"scenarios": {name: {...}}}``);
``truth`` the generator's truth file (docs/protocols/P08_generator_brief.md). Rules:

* a VALIDATED feature is true when it lies within 1.5 widths of a patch's centre, false otherwise
  (in an empty or artefact scenario every validated feature is false); a patch is FOUND when a
  validated feature lies within max(w / 10, extent / 2) of its centre (metrics.tissue_depth);
* mark 1: no validated feature in an empty or artefact scenario, and at most one false validated
  feature in the whole set;
* mark 2: of the patches whose ``snr_db`` (as the truth records it) is at least 26 dB, the number
  found is not below the 2.5 % quantile of Binomial(n, reference share); without a reference share
  (the open set, which sets it) the share is reported and the mark is not judged;
* mark 3: each validated true feature's stated 95 % interval, x +- 1.96 sigma, either holds the
  centre of its patch (the nearest one) or misses it; misses must not exceed the 97.5 % quantile
  of Binomial(n, 0.05), n the number of validated true features (none: not judged);
* mark 4: |estimated noise per block / truth - 1| <= 0.10 in every scenario; a scenario without an
  estimate (a crash, a missing answer) fails it.

A scenario of the truth with no answer, or whose answer is an error, is scored as no features.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import binom, norm

from asterism.metrics.tissue_depth import ATTRIBUTION_RADIUS_W, tolerance_um

SNR_MIN_DB = 26.0
NOISE_TOLERANCE = 0.10
Z95 = float(norm.ppf(0.975))
HIDDEN_HARDWARE = ("pose_um", "calibration_eps", "sound_speed_m_s", "element_jitter_um", "response", "bulk_um",
                   "clutter_hold_s", "surprise", "artefact", "kind")


def score(answers: dict, truth: dict, *, w_um: float = 1084.0, reference_share: float | None = None) -> dict:
    ans = answers.get("scenarios", answers)
    rows, errors, hardware = [], {}, {}
    eligible = found_eligible = in_empty = n_false = n3 = misses = 0
    ratios, failing = {}, []
    for name, t in sorted(truth["scenarios"].items()):
        a = ans.get(name)
        if a is None or a.get("error"):
            errors[name] = "no answer" if a is None else str(a["error"])
        feats = [] if a is None else list(a.get("features") or [])
        patches = list(t.get("patches") or [])
        px = np.array([float(p["x_um"]) for p in patches])
        hardware[name] = {k: t.get(k) for k in HIDDEN_HARDWARE}
        found = np.zeros(len(patches), dtype=bool)
        for f in feats:
            x, sigma, valid = float(f["x_um"]), float(f["sigma_um"]), bool(f.get("validated"))
            j = int(np.argmin(np.abs(px - x))) if px.size else -1
            err = x - px[j] if j >= 0 else float("nan")
            true = bool(j >= 0 and abs(err) <= ATTRIBUTION_RADIUS_W * w_um)
            hits = bool(true and abs(err) <= tolerance_um(w_um, float(patches[j]["extent_um"])))
            inside = bool(true and abs(err) <= Z95 * sigma)
            if valid:
                if hits:
                    found[j] = True
                if not true:
                    n_false += 1
                    in_empty += int(not patches)
                else:
                    n3 += 1
                    misses += int(not inside)
            rows.append({"scenario": name, "kind": t.get("kind"), "x_um": x, "sigma_um": sigma, "strength": f.get("strength"),
                         "heldout": f.get("heldout"), "bootstrap": f.get("bootstrap"), "remount": f.get("remount"),
                         "validated": valid, "patch": j if true else None, "error_um": float(err) if true else None,
                         "true": true, "found_patch": hits, "inside_95": inside if true else None,
                         "patch_level": int(patches[j]["level"]) if true else None})
        for p, ok in zip(patches, found):
            if float(p["snr_db"]) >= SNR_MIN_DB:
                eligible += 1
                found_eligible += int(ok)
        est = None if a is None else a.get("noise_sigma_block")
        ratio = float(est) / float(t["noise_sigma_block"]) if est is not None else None
        ratios[name] = ratio
        if ratio is None or abs(ratio - 1.0) > NOISE_TOLERANCE:
            failing.append(name)

    share = found_eligible / eligible if eligible else None
    needed = int(binom.ppf(0.025, eligible, float(reference_share))) if (reference_share is not None and eligible) else None
    allowed = int(binom.ppf(0.975, n3, 0.05)) if n3 else None
    known = [r for r in ratios.values() if r is not None]
    marks = {
        "1": {"validated_in_empty_or_artefact": in_empty, "false_validated": n_false,
              "passed": bool(in_empty == 0 and n_false <= 1)},
        "2": {"n_eligible": eligible, "n_found": found_eligible, "share": share, "reference_share": reference_share,
              "needed": needed, "passed": None if needed is None else bool(found_eligible >= needed)},
        "3": {"n": n3, "misses": misses, "allowed": allowed, "passed": None if allowed is None else bool(misses <= allowed)},
        "4": {"ratios": ratios, "failing": failing, "worst_ratio": max(known, key=lambda r: abs(r - 1.0)) if known else None,
              "passed": not failing},
    }
    return {"marks": marks, "table": rows, "errors": errors, "hardware": hardware, "w_um": float(w_um)}
