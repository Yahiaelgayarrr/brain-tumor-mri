"""What the Streamlit app needs besides ``predict()``: the sample list, and the numbers quoted from the metrics JSON files.

Why here and not in app/: the app stays a thin screen, and these two things can be tested without a browser. No number is
typed by hand: every value is looked up by path in a JSON file, and the path is shown next to it.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from btmri.inference.guards import evaluate_guards
from btmri.utils.metrics_io import load_config, repo_path

APP_CONFIG = "configs/p6_app.yaml"


def app_config(path: str | Path = APP_CONFIG) -> dict:
    return load_config(repo_path(path))


# ------------------------------------------------------------------ samples
def sample_path(sample: dict, cfg: dict) -> Path | None:
    """The raw image of a sample, or None when data/raw is not there (it is git-ignored)."""
    found = sorted(repo_path(cfg["paths"]["raw_train_dir"]).glob(f"*/{sample['basename']}"))
    return found[0] if found else None


def available_samples(cfg: dict) -> list[dict]:
    """The samples that can be shown: all of them, or none (missing images or split lists, so nothing can be checked)."""
    lists = [repo_path(cfg["paths"][k]) for k in ("folds_csv", "internal_test_csv", "exclusions_csv")]
    if not all(p.is_file() for p in lists) or any(sample_path(s, cfg) is None for s in cfg["samples"]):
        return []
    check_samples(cfg)
    return list(cfg["samples"])


def check_samples(cfg: dict) -> None:
    """Raise unless every sample is a dev fold-0 row and on neither held-out list (CLAUDE.md L1)."""
    folds = pd.read_csv(repo_path(cfg["paths"]["folds_csv"]))
    val = set(folds.loc[folds["fold"] == cfg["fold"], "basename"])
    held_out = set(pd.read_csv(repo_path(cfg["paths"]["internal_test_csv"]), usecols=["basename"])["basename"])
    excluded = set(pd.read_csv(repo_path(cfg["paths"]["exclusions_csv"]), usecols=["basename"])["basename"])
    for s in cfg["samples"]:
        name = s["basename"]
        if name not in val or name in held_out or name in excluded:
            raise AssertionError(f"sample {s['key']} ({name}) is not an allowed fold-{cfg['fold']} validation image")


def select_samples(cfg: dict) -> dict[str, str]:
    """{sample key: basename} re-derived from the fixed rules written at the top of configs/p6_app.yaml (val outputs only)."""
    inf = load_config(repo_path(cfg["paths"]["inference_config"]))
    parity = json.loads(repo_path(inf["parity"]["metrics_json"]).read_text())["metrics"]["figure_images"]
    picks = {{"gl": "glioma", "me": "meningioma", "pi": "pituitary"}[n.split("_")[3]]: n for n in parity}
    table = pd.read_parquet(repo_path(inf["guard_sweep"]["predictions"]))
    upright = table[(table["transform"] == "identity") & (table["class_code"] == "no") & (table["pred"] == "no")]
    quiet = []
    for row in upright.itertuples():
        warnings, _ = evaluate_guards(
            list(row.p_tumor_rot),
            list(row.decision_rot),
            list(row.type_rot),
            row.max_prob,
            inf["guard"]["threshold"],
            inf["guard"]["uncertainty"],
        )
        if not warnings and not row.small_input and not row.no_brain_region:
            quiet.append((float(row.p_tumor_rot[0]), row.image_id))
    from_median = sorted(quiet)[(len(quiet) - 1) // 2 :]
    picks["no_tumor"] = next(name for _, name in from_median if name not in cfg["no_tumor_rejected"])
    flipped = table[(table["transform"] == "rot90cw") & (table["class_code"] != "no") & (table["pred"] == "no")]
    picks["rotated_demo"] = sorted(flipped["image_id"])[0]
    return picks


# ------------------------------------------------------------------ numbers quoted from JSON
@dataclass(frozen=True)
class Fact:
    """One quoted number: the text shown, the file and the dotted path inside it."""

    group: str
    label: str
    value: str
    source: str


def _get(doc: dict, path: tuple[str, ...]):
    for key in path:
        doc = doc[key]
    return doc


def _ci(d: dict, percent: bool = False) -> str:
    if percent:
        return f"{100 * d['point']:.1f}% [{100 * d['lo']:.1f}%, {100 * d['hi']:.1f}%]"
    return f"{d['point']:.3f} [{d['lo']:.3f}, {d['hi']:.3f}]"


def _rate(d: dict) -> str:
    return f"{d['count']}/{d['n']} = {100 * d['rate']:.1f}% [{100 * d['ci_lo']:.1f}%, {100 * d['ci_hi']:.1f}%]"


class _Reader:
    def __init__(self, cfg: dict):
        self.files = cfg["about_json"]
        self.docs = {k: json.loads(repo_path(v).read_text()) for k, v in self.files.items()}

    def fact(self, name: str, group: str, label: str, path: str, fmt) -> Fact:
        keys = tuple(path.split("/"))  # "/" because some keys contain a dot (leakage_at_0.98)
        return Fact(group, label, fmt(_get(self.docs[name], keys)), f"{self.files[name]} → {'.'.join(keys)}")


def about_facts(cfg: dict) -> list[Fact]:
    """Headline internal-test numbers and the D-020/A21 guard rates (fold-0 val)."""
    r = _Reader(cfg)
    cls = "metrics/rules/threshold/overall/ci95"
    seg = "metrics/rows/primary/ci95/tumor/overall"
    loc = "metrics/rows/primary/overall/agreement/joint"
    cam = "metrics/rows/layer4_bf16/overall"

    def share(d):
        return f"{d['k_agree']}/{d['n']} = {_ci(d['share'], percent=True)}"

    chosen = r.docs["guard"]["metrics"]["selection"]["chosen_t"]
    return [
        r.fact("classification", "Classification (internal test)", "Macro-F1, 4 classes", f"{cls}/macro_f1", _ci),
        r.fact(
            "classification", "Classification (internal test)", "Tumor sensitivity", f"{cls}/tumor_sensitivity", _ci
        ),
        r.fact(
            "classification", "Classification (internal test)", "Tumor specificity", f"{cls}/tumor_specificity", _ci
        ),
        r.fact("segmentation", "Segmentation (internal test, tumor images)", "Mean Dice", f"{seg}/mean_dice", _ci),
        r.fact("location", "Location text (internal test)", "Side, centrality and vertical all agree", loc, share),
        r.fact(
            "gradcam",
            "Grad-CAM pointing, strict (internal test)",
            "Grad-CAM peak inside the tumor",
            f"{cam}/cam/pointing_strict",
            lambda d: _ci(d, percent=True),
        ),
        r.fact(
            "gradcam",
            "Grad-CAM pointing, strict (internal test)",
            "Brain-centre point inside the tumor (baseline)",
            f"{cam}/baselines/centre_point/pointing_strict",
            lambda d: _ci(d, percent=True),
        ),
        r.fact(
            "guard",
            "Guards (fold-0 validation)",
            "Chosen missed-tumor threshold t",
            "metrics/selection/chosen_t",
            lambda v: f"{v:.2f}",
        ),
        r.fact(
            "guard",
            "Guards (fold-0 validation)",
            "False warnings on healthy images answered 'no tumor'",
            f"metrics/false_warning/table/{chosen:.2f}",
            _rate,
        ),
        r.fact(
            "guard",
            "Guards (fold-0 validation)",
            "Orientation note shown on upright images",
            "metrics/upright_rates_by_true_class/orientation_sensitivity_note/overall",
            _rate,
        ),
    ]


def leakage_fact(cfg: dict) -> Fact:
    """P1: share of official test images with a near-duplicate in the official train set."""
    return _Reader(cfg).fact(
        "leakage",
        "Limitations",
        "Official test images with a near-duplicate in train",
        "metrics/leakage_at_0.98/overall/nn_rule_train_match",
        lambda d: f"{d['pct']:.1f}% ({d['n']}/{d['denominator']})",
    )


def class_location_fact(cfg: dict, code: str) -> Fact:
    """Location agreement ("all three") of one tumor class, shown under the location sentence."""
    return _Reader(cfg).fact(
        "location",
        "Location text (internal test)",
        f"{code} location agreement",
        f"metrics/rows/primary/per_class/{code}/agreement/joint",
        lambda d: f"{d['k_agree']}/{d['n']} = {_ci(d['share'], percent=True)}",
    )
