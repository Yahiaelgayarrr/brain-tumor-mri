"""``python -m btmri.eval --run-id <id> --split {val,internal_test,official,clean_t1,clean_t2} [--final] [--counterfactual]``

Any split other than ``val`` needs ``--final``; each (run, split) can be evaluated once and is logged in docs/03_EXPERIMENTS.md.
``--counterfactual`` on a test set must be passed in that same ``--final`` call (it cannot be added later without a re-evaluation).

``--task seg`` evaluates a U-Net run instead (``btmri.eval.seg_runner``), with the same gate:
``python -m btmri.eval --task seg --run <id> --split <split> [--final] [--counterfactual]``
"""

from __future__ import annotations

import argparse

from btmri.eval.gate import SPLITS, GateError
from btmri.eval.runner import run_eval
from btmri.eval.seg_runner import run_seg_eval


def _seg(a: argparse.Namespace) -> int:
    try:
        path, m = run_seg_eval(a.run_id, a.split, final=a.final, counterfactual=a.counterfactual, tag=a.tag)
    except GateError as e:
        print(f"REFUSED: {e}")
        return 2
    for name in ("raw", "post_processed"):
        t, h = m[name]["tumor"]["overall"], m[name]["no_tumor"]["overall"]
        ci = m[f"ci95_{name}"]["tumor"]["overall"]["mean_dice"]
        print(
            f"{a.run_id} {a.split} [{name}, min_area {0 if name == 'raw' else m['min_area']}] n_tumor={t['n']} mean Dice {t['dice']['mean']:.4f} "
            f"(95% CI {ci['lo']:.4f}-{ci['hi']:.4f}) mean IoU {t['iou']['mean']:.4f} | no-tumor FP {h['n_fp']}/{h['n']}"
        )
    print("masks:", m["masks"]["path"], f"{m['masks']['bytes'] / 2**20:.2f} MB")
    if "counterfactual" in m:
        c = m["counterfactual"]
        print(
            f"counterfactual {c['variant']}: non-identity {c['n_non_identity']}/{c['n_tumor']}"
            + (f"; delta mean Dice {c['raw']['delta_mean_dice']['point']:+.4f}" if "raw" in c else "")
        )
    if m["red_flag_mean_dice_ge_95"]:
        print("RED FLAG (L8): mean Dice >= 0.95 -> write a LEAKAGE CHECK paragraph")
    print("->", path)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m btmri.eval", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--task", choices=("cls", "seg"), default="cls", help="cls: classifier / plane / baselines; seg: U-Net"
    )
    ap.add_argument("--run-id", "--run", dest="run_id", required=True)
    ap.add_argument("--split", required=True, choices=SPLITS)
    ap.add_argument(
        "--final", action="store_true", help="required for every test split; appends one row to the test-set log"
    )
    ap.add_argument("--counterfactual", action="store_true", help="A12 resolution counterfactual on the tumor images")
    ap.add_argument(
        "--rule",
        choices=("argmax", "threshold"),
        default=None,
        help="primary decision rule (default: threshold if models/<run>/threshold.json exists, else argmax)",
    )
    ap.add_argument(
        "--tag", default=None, help="val only: write <run>_val_<tag> outputs, leaving the earlier val outputs untouched"
    )
    a = ap.parse_args(argv)
    if a.task == "seg":
        if a.rule:
            ap.error("--rule applies to the classifier only")
        return _seg(a)
    try:
        path, m = run_eval(a.run_id, a.split, final=a.final, counterfactual=a.counterfactual, rule=a.rule, tag=a.tag)
    except GateError as e:
        print(f"REFUSED: {e}")
        return 2
    for rule, res in m["rules"].items():
        o = res["overall"]
        ci = o["ci95"]["macro_f1"]
        print(
            f"{a.run_id} {a.split} [{rule}] n={o['n']} macro-F1 {o['panel']['macro_f1']:.4f} (95% CI {ci['lo']:.4f}-{ci['hi']:.4f}) "
            f"bal-acc {o['panel']['balanced_accuracy']:.4f} acc {o['panel']['accuracy']:.4f}"
        )
    if "reproduces_saved_val" in m:
        print("reproduces saved val predictions:", m["reproduces_saved_val"])
    for name, v in m.get("counterfactual", {}).get("variants", {}).items():
        o = v["non_identity"]["overall"]
        print(
            f"counterfactual {name}: n_identity {v['n_identity']}/{v['n_tumor']}; non-identity flip rate {o['flip_rate']['point']:.4f} "
            f"({o['flip_rate']['lo']:.4f}-{o['flip_rate']['hi']:.4f}), dP(no) {o['delta_p_no']['point']:+.4f} "
            f"({o['delta_p_no']['lo']:+.4f}-{o['delta_p_no']['hi']:+.4f})"
        )
    if m["red_flag_accuracy_ge_99"]:
        print("RED FLAG (L8): accuracy >= 99% -> write a LEAKAGE CHECK paragraph")
    print("->", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
