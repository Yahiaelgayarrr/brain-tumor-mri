"""Pre-registered model-selection rules, as pure functions (D-008, D-010).

Why: the rules are fixed before the runs, so the choice is made by code that can be tested on invented numbers, not by looking at the
results and arguing afterwards. All inputs are fold-0 validation numbers (argmax rule); no test set is involved.
"""
from __future__ import annotations

TIE_MARGIN = 0.005                 # 0.5 percentage points of macro-F1
_EPS = 1e-12                       # so that a difference of exactly 0.005 counts as a tie despite float rounding

BACKBONE_RULE = ("d = F1_R50 - F1_B0 (fold-0 val macro-F1, argmax). If |d| <= 0.005 -> the model with fewer parameters. "
                 "Else -> the higher macro-F1. (D-010)")
IMBALANCE_RULE = ("best = max macro-F1 over {none, class_weighted_ce, weighted_sampler}. (i) If F1_best - F1_none <= 0.005 -> 'none'. "
                  "(ii) Else candidates = non-none strategies with F1 >= F1_best - 0.005; pick the highest val tumor sensitivity "
                  "(argmax rule); if still tied, the higher macro-F1. (D-008)")
STRATEGIES = ("none", "class_weighted_ce", "weighted_sampler")


def choose_backbone(b0: dict, r50: dict) -> dict:
    """``b0`` / ``r50``: {"name", "macro_f1", "parameters"}. Returns d, the triggered branch and the winner's name."""
    d = r50["macro_f1"] - b0["macro_f1"]
    if abs(d) <= TIE_MARGIN + _EPS:
        winner, branch = min((b0, r50), key=lambda m: m["parameters"]), "tie: |d| <= 0.005 -> fewer parameters"
    else:
        winner, branch = (r50 if d > 0 else b0), "clear difference: |d| > 0.005 -> higher macro-F1"
    return {"d": d, "tie_margin": TIE_MARGIN, "branch": branch, "winner": winner["name"], "rule": BACKBONE_RULE}


def choose_imbalance(results: dict[str, dict]) -> dict:
    """``results``: strategy -> {"macro_f1", "tumor_sensitivity"} for exactly the three strategies.

    An exact tie on both numbers is not covered by the rule, so it raises instead of picking silently.
    """
    if set(results) != set(STRATEGIES):
        raise ValueError(f"need exactly the strategies {STRATEGIES}, got {sorted(results)}")
    f1 = {s: r["macro_f1"] for s, r in results.items()}
    best = max(f1.values())
    out = {"best_macro_f1": best, "best_minus_none": best - f1["none"], "tie_margin": TIE_MARGIN, "rule": IMBALANCE_RULE}
    if best - f1["none"] <= TIE_MARGIN + _EPS:
        return {**out, "branch": "(i)", "candidates": ["none"], "choice": "none"}
    cands = [s for s in STRATEGIES if s != "none" and f1[s] >= best - TIE_MARGIN - _EPS]
    key = {s: (results[s]["tumor_sensitivity"], f1[s]) for s in cands}
    top = max(key.values())
    winners = [s for s in cands if key[s] == top]
    if len(winners) != 1:
        raise ValueError(f"exact tie on tumor sensitivity and macro-F1 between {winners}: the rule does not decide (ask)")
    return {**out, "branch": "(ii)", "candidates": cands, "choice": winners[0]}
