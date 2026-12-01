"""P7.6 (R5): consolidated results.  ``python -m btmri.report.consolidate``  (``make results``)

Writes ``reports/metrics/p7_final_results.json`` and ``docs/RESULTS.md``.

Why: a number typed by hand can drift from the file that produced it. Here every table row names a metrics JSON and the key(s)
inside it (a JSON pointer, RFC 6901), the value is read from there, and ``tests/test_results_md.py`` reads RESULTS.md back and
compares each cell with its source. Nothing is recomputed from data: a quantity that no JSON holds is listed in the JSON
under ``not_available`` and left out of RESULTS.md. The only computed cells are two kinds of count, labelled "derived".
"""

from __future__ import annotations

import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from btmri.utils.metrics_io import load_config, repo_path, write_metrics_json
from btmri.utils.paths import DOCS, METRICS, REPO_ROOT

RESULTS_MD = DOCS / "RESULTS.md"
RESULTS_JSON = METRICS / "p7_final_results.json"
DECISIONS = DOCS / "02_DECISIONS.md"
TEST_SETS = ("internal_test", "official", "clean_t1", "clean_t2")
CLASSES = ("gl", "me", "pi")
HEADER = (
    "<!-- generated — do not edit: `make results` (btmri.report.consolidate) rewrites this file -->\n"
    "# Results (generated — do not edit)\n"
)
LEGEND = (
    "Each row gives the value, the file under `reports/metrics/` it was read from, and the key(s) inside that file "
    "(JSON pointers). `a [b, c]` = estimate and 95% cluster-bootstrap interval; `a ± b` = mean ± std; "
    "`a / b` = count of total. Values are fractions unless the row says otherwise. Test and validation rows are in "
    'separate tables and are never averaged. A row marked "derived" is a count computed by code from the cited values.'
)

NOT_AVAILABLE = [
    {
        "item": "5-fold CV mean ± std for the baselines (majority, scale-only, 8x8 thumbnail, logistic regression 32x32, small CNN)",
        "reason": "the baselines were fitted on fold 0 only; the only 5-fold CV is ResNet50 (p3_cv5_resnet50.json)",
    },
    {
        "item": "plane classifier: number of noisy-label images whose prediction agrees with the filename plane",
        "reason": "p3_plane_eval.json records one entry per noisy-label image but no agreement count",
    },
]


# ------------------------------------------------------------------ reading sources
def _escape(key: str) -> str:
    return key.replace("~", "~0").replace("/", "~1")


def ptr(*parts: Any) -> str:
    """JSON pointer from path parts (keys may contain '/', e.g. 'test/me')."""
    return "".join("/" + _escape(str(p)) for p in parts)


def resolve(doc: Any, pointer: str) -> Any:
    """Follow a JSON pointer; raises ``KeyError`` / ``IndexError`` when the key is missing."""
    node = doc
    for raw in pointer.split("/")[1:]:
        key = raw.replace("~1", "/").replace("~0", "~")
        node = node[int(key)] if isinstance(node, list) else node[key]
    return node


def flatten(value: Any) -> list[Any]:
    """The atoms a source value contributes to a cell: an interval dict gives point, lo, hi."""
    if isinstance(value, dict):
        return [value["point"], value["lo"], value["hi"]]
    return [value]


@dataclass
class Sources:
    """Lazy reader of ``reports/metrics`` files."""

    root: Path = METRICS
    cache: dict[str, Any] = field(default_factory=dict)

    def doc(self, name: str) -> Any:
        if name not in self.cache:
            self.cache[name] = json.loads((self.root / name).read_text())
        return self.cache[name]

    def get(self, name: str, pointer: str) -> Any:
        return resolve(self.doc(name), pointer)


def _num(x: Any) -> str:
    if isinstance(x, bool) or x is None or isinstance(x, str):
        return str(x)
    if isinstance(x, int):
        return str(x)
    return f"{x:.4f}"


def format_value(values: list[Any], style: str) -> str:
    """Render resolved source values. Styles: auto (interval or single), pm (mean ± std), of (k / n), ci (point, lo, hi)."""
    atoms = [a for v in values for a in flatten(v)]
    s = [_num(a) for a in atoms]
    if style == "pm":
        return f"{s[0]} ± {s[1]}"
    if style == "of":
        return f"{s[0]} / {s[1]}"
    if style == "ci" or (style == "auto" and len(s) == 3 and isinstance(values[0], dict)):
        return f"{s[0]} [{s[1]}, {s[2]}]"
    assert len(s) == 1, f"style {style!r} cannot show {len(s)} values"
    return s[0]


# ------------------------------------------------------------------ derived counts
def _flip_count(values: list[Any]) -> str:
    """rate × n, only if it is a whole number (within 1e-9); n must be the rate's own denominator."""
    rate, n, denominator = values
    count = rate["point"] * n
    if n != denominator or abs(count - round(count)) > 1e-9:
        raise ValueError(f"flip count is not derivable: rate {rate['point']}, n {n}, denominator {denominator}")
    return f"{round(count)} / {n}"


def _verdicts(node: Any) -> list[str]:
    if isinstance(node, dict):
        own = [node["verdict"]] if "verdict" in node else []
        return own + [v for x in node.values() for v in _verdicts(x)]
    return []


def _exact_count(values: list[Any]) -> str:
    verdicts = [v for node in values for v in _verdicts(node)]
    return f"{verdicts.count('EXACT')} / {len(verdicts)}"


DERIVATIONS = {"flip_count": _flip_count, "exact_count": _exact_count}


def class_mix_caveat(groups: dict) -> str:
    """The caveat that goes with the exploratory copy-location result, counts read from ``leakage_by_partner_location``.

    Why: the groups with and without a training copy hold different shares of the tumor classes, so their accuracies are not
    like for like. It says nothing about which way the mix moves the gap.
    """
    a, e = groups["in_model_training_rows"], groups["no_partner"]

    def share(g, c):
        return f"{g['n_per_class'][c]} / {g['n_tumor']}"

    return (
        f"Caveat: the two groups differ in class mix (glioma {share(a, 'gl')} with a copy vs {share(e, 'gl')} without; "
        f"meningioma {share(a, 'me')} vs {share(e, 'me')}), so the gap is not an exact measure of memorization."
    )


# ------------------------------------------------------------------ table building
class Builder:
    """Collects sections → blocks → rows; every row is read from a source file when it is added."""

    def __init__(self, sources: Sources) -> None:
        self.src = sources
        self.sections: list[dict] = []

    def section(self, sid: str, title: str) -> None:
        self.sections.append({"id": sid, "title": title, "blocks": []})

    def block(self, title: str, kind: str, note: str = "") -> None:
        """``kind``: test | val | dev | other — tests assert that val and test files never share a table."""
        self.sections[-1]["blocks"].append({"title": title, "kind": kind, "note": note, "rows": []})

    def derived(self, label: str, name: str, how: str, *pointers: str) -> None:
        """A count computed from the cited values by ``DERIVATIONS[how]``; the label must say "derived"."""
        assert "(derived" in label
        values = [self.src.get(name, p) for p in pointers]
        self.sections[-1]["blocks"][-1]["rows"].append(
            {
                "label": label,
                "value": DERIVATIONS[how](values),
                "derived": how,
                "json": f"reports/metrics/{name}",
                "pointers": list(pointers),
            }
        )

    def row(self, label: str, name: str, *pointers: str, style: str = "auto") -> None:
        values = [self.src.get(name, p) for p in pointers]
        self.sections[-1]["blocks"][-1]["rows"].append(
            {
                "label": label,
                "value": format_value(values, style),
                "raw": values,
                "json": f"reports/metrics/{name}",
                "pointers": list(pointers),
            }
        )


def quote_a20(decisions: str) -> str:
    """The approved D-015 A20 headline-effect sentence, copied from the decision record (never retyped)."""
    match = re.search(r'Approved wording: \*"(.+?)"\*', decisions, re.S)
    if not match:
        raise ValueError("D-015 A20 approved wording not found in docs/02_DECISIONS.md")
    return " ".join(match.group(1).split())


def name_cue(sentence: str) -> str:
    """The A20 sentence with the cue named inside it; every other word stays as approved.

    Why: quoted on its own, "this cue" does not say which cue is meant.
    """
    start, vague = "Tumor-only measures", "depend on this cue;"
    if not sentence.startswith(start) or sentence.count(vague) != 1:
        raise ValueError("the A20 wording changed: the cue-naming rule no longer applies")
    return "Orientation cue: t" + sentence[1:].replace(vague, "depend on it;")


def quoted_phrase(decisions: str, phrase: str) -> str:
    """Return ``phrase`` only if the decision records contain it (approved wording stays traceable)."""
    if phrase not in " ".join(decisions.split()):
        raise ValueError(f"approved wording not found in docs/02_DECISIONS.md: {phrase!r}")
    return phrase


M = "/metrics"
HEAD_METRICS = (
    ("macro-F1 (4-class)", "macro_f1"),
    ("balanced accuracy", "balanced_accuracy"),
    ("accuracy", "accuracy"),
    ("tumor sensitivity", "tumor_sensitivity"),
    ("tumor specificity", "tumor_specificity"),
)
RULES = (
    ("threshold", "primary (A15 rule)"),
    ("argmax", "secondary: plain argmax"),
    ("t_rule", "secondary: pre-registered threshold"),
)


def _headline(b: Builder) -> None:
    b.section("headline", "a. Headline: tumor classifier P3-CLS-006")
    for s in TEST_SETS:
        f = f"p3_eval_{s}.json"
        label = b.src.get(f, f"{M}/set_label")
        b.block(
            f"{label}",
            "test",
            "Headline set (D-018)."
            if s == "internal_test"
            else ("Comparable with the paper only." if s == "official" else "Sensitivity analysis."),
        )
        b.row("set label", f, f"{M}/set_label")
        b.row("images", f, f"{M}/n")
        if s == "official":
            b.row(
                "official test images with a near-duplicate in official train (%)",
                "p1_dup_threshold_decision.json",
                f"{M}/leakage_at_0.98/overall/nn_rule_train_match/pct",
            )
        for rule, rule_label in RULES if s == "internal_test" else RULES[:1]:
            for text, key in HEAD_METRICS:
                b.row(f"{rule_label}: {text}", f, f"{M}/rules/{rule}/overall/ci95/{key}")
        if s == "internal_test":
            b.row("pre-registered threshold value t", f, f"{M}/rule_thresholds/t_rule")
        b.row("ECE before temperature scaling", f, f"{M}/ece/uncalibrated")
        b.row("ECE after temperature scaling", f, f"{M}/rules/threshold/overall/ci95/ece")
    f = "P3-CLS-006_val_a15.json"
    b.block("Validation (dev fold 0) — selection data, not a test result", "val")
    for text, key in HEAD_METRICS:
        b.row(f"primary (A15 rule): {text}", f, f"{M}/rules/threshold/overall/ci95/{key}")
    b.row("ECE before temperature scaling", "p3_calibration.json", f"{M}/ece_before")
    b.row("ECE after temperature scaling (T fitted on these rows)", "p3_calibration.json", f"{M}/ece_after")


def _ladder(b: Builder) -> None:
    b.section("ladder", "b. Baseline ladder")
    f = "p3_baseline_vs_final.json"
    rows = b.src.get(f, f"{M}/rows")
    b.block(
        "internal_test (headline, D-018)",
        "test",
        "Order: majority → scale-only → thumbnail → logistic regression → small CNN → ResNet50 (baselines use argmax).",
    )
    for i, r in enumerate(rows):
        for text, key in (("macro-F1", "macro_f1"), ("balanced accuracy", "balanced_accuracy")):
            b.row(f"{r['rung']} ({r['run_id']}): {text}", f, f"{M}/rows/{i}/sets/internal_test/{key}")
    b.block("5-fold grouped CV on dev, ResNet50 recipe, argmax (mean ± std)", "dev")
    f = "p3_cv5_resnet50.json"
    for text, key in (
        ("macro-F1", "val_macro_f1"),
        ("balanced accuracy", "val_balanced_accuracy"),
        ("accuracy", "val_accuracy"),
        ("tumor sensitivity", "tumor_sensitivity"),
        ("tumor specificity", "tumor_specificity"),
    ):
        base = f"{M}/summary_all_5_folds/{key}"
        b.row(text, f, f"{base}/mean", f"{base}/std", style="pm")


def _plane(b: Builder) -> None:
    b.section("plane", "c. Plane classifier P3-PLN-002")
    f = "p3_plane_eval.json"
    for s in (*TEST_SETS, "val"):
        base = f"{M}/sections/{s}"
        b.block(b.src.get(f, f"{base}/split_label"), "val" if s == "val" else "test")
        b.row("images (noisy-label images excluded)", f, f"{base}/n")
        b.row("accuracy", f, f"{base}/ci95/accuracy")
        b.row("macro-F1", f, f"{base}/ci95/macro_f1")
        b.row("noisy-label images, reported separately", f, f"{base}/label_noisy/n")


def _segmentation(b: Builder, decisions: str) -> None:
    b.section("segmentation", "d. Segmentation P4-SEG-005 (U-Net)")
    for s in TEST_SETS:
        f = f"p4_seg_eval_{s}.json"
        b.block(b.src.get(f, f"{M}/set_label"), "test", "Dice and IoU are per image, foreground only, on tumor images.")
        primary, zero = f"{M}/rows/primary", f"{M}/rows/min_area_0"
        b.row("tumor images", f, f"{primary}/tumor/overall/n")
        for text, key in (
            ("Dice mean", "mean_dice"),
            ("Dice median", "median_dice"),
            ("IoU mean", "mean_iou"),
            ("IoU median", "median_iou"),
        ):
            b.row(text, f, f"{primary}/ci95/tumor/overall/{key}")
        for c in CLASSES:
            for text, key in (
                ("Dice mean", "mean_dice"),
                ("Dice median", "median_dice"),
                ("IoU mean", "mean_iou"),
                ("IoU median", "median_iou"),
            ):
                b.row(f"{c}: {text}", f, f"{primary}/ci95/tumor/per_class/{c}/{key}")
        b.row(
            "no-tumor images with a false mask",
            f,
            f"{primary}/no_tumor/overall/n_fp",
            f"{primary}/no_tumor/overall/n",
            style="of",
        )
        b.row("no-tumor false-mask rate", f, f"{primary}/ci95/no_tumor/overall/fp_rate")
        b.row("transparency, min-area 0: Dice mean", f, f"{zero}/ci95/tumor/overall/mean_dice")
        b.row("transparency, min-area 0: IoU mean", f, f"{zero}/ci95/tumor/overall/mean_iou")
        b.row(
            "transparency, min-area 0: no-tumor images with a false mask",
            f,
            f"{zero}/no_tumor/overall/n_fp",
            f"{zero}/no_tumor/overall/n",
            style="of",
        )
    wording = quoted_phrase(decisions, "comparable or slightly above, not like-for-like")
    f = "p4_brisc_comparison.json"
    b.block(
        "BRISC-style weighted mIoU on the official test (× 100), against the BRISC U-Net",
        "test",
        f'official — paper-comparable, leakage-affected. Reading (D-013/A17): "{wording}".',
    )
    b.row("BRISC U-Net weighted mIoU (paper)", f, f"{M}/official_vs_brisc/brisc_unet")
    for text, key in (("per image", "per_image"), ("pooled pixels", "pooled_pixel")):
        b.row(f"ours, {text}", f, f"{M}/official_vs_brisc/primary/{key}/ours")
        b.row(f"ours minus BRISC, {text}", f, f"{M}/official_vs_brisc/primary/{key}/difference_ours_minus_brisc")
    f = "P4-SEG-005_val_seg.json"
    b.block("Validation (dev fold 0), min-area 0 — selection data", "val")
    b.row("Dice mean", f, f"{M}/raw/tumor/overall/dice/mean")
    b.row("IoU mean", f, f"{M}/raw/tumor/overall/iou/mean")


def _pipeline(b: Builder) -> None:
    b.section("pipeline", "e. Pipeline: A15 gate → U-Net")
    f = "p4_pipeline_metrics.json"
    base = f"{M}/rows/primary_A15"
    b.block("internal_test (headline, D-018)", "test", "A tumor the classifier misses counts as Dice 0.")
    t = f"{base}/tumor/overall"
    b.row("Dice mean", f, f"{t}/stats/mean_dice")
    b.row("Dice median", f, f"{t}/stats/median_dice")
    b.row("useful masks (Dice ≥ 0.5), share", f, f"{t}/stats/useful_0.5")
    b.row("useful masks (Dice ≥ 0.5), count", f, f"{t}/counts/useful_0.5", f"{t}/n", style="of")
    b.row("no-tumor images with a false mask", f, f"{base}/no_tumor/k_false_mask", f"{base}/no_tumor/n", style="of")
    b.row("no-tumor false-mask rate", f, f"{base}/no_tumor/rate")
    b.row("lost tumors (missed or Dice < 0.5)", f, f"{M}/lost_tumor_images/n")
    for cause in b.src.get(f, f"{M}/lost_tumor_images/by_cause"):
        b.row(f"lost tumors, cause {cause}", f, f"{M}/lost_tumor_images/by_cause/{cause}")


def _location(b: Builder) -> None:
    b.section("location", "f. Location description (P5)")
    f = "p5_location_agreement.json"
    b.block("internal_test (headline, D-018): text from predicted mask vs text from ground-truth mask", "test")
    for group, base in (("all tumors", f"{M}/rows/primary/overall"), ("glioma", f"{M}/rows/primary/per_class/gl")):
        b.row(f"{group}: images compared", f, f"{base}/n_compared", f"{base}/n_images", style="of")
        for text, key in (
            ("side", "side"),
            ("central vs peripheral", "centrality"),
            ("vertical", "vertical"),
            ("all three", "joint"),
        ):
            b.row(f"{group}: {text} agreement", f, f"{base}/agreement/{key}/share")


def _gradcam(b: Builder) -> None:
    b.section("gradcam", "g. Grad-CAM vs masks (P5-XAI-003, layer4, bf16)")
    f = "p5_gradcam_eval.json"
    base = f"{M}/rows/layer4_bf16"
    b.block(
        "internal_test (headline, D-018), tumor images",
        "test",
        '"Centre" = brain-centre point; Gaussian sigma = 0.5 brain radius; uniform = flat map over the brain.',
    )
    groups = [("all", f"{base}/overall")] + [(c, f"{base}/per_class/{c}") for c in CLASSES]
    for group, g in groups:
        b.row(f"{group}: images", f, f"{g}/n")
        for text, key in (("pointing strict", "pointing_strict"), ("pointing 15 px", "pointing_15px")):
            b.row(f"{group}: {text}, Grad-CAM", f, f"{g}/cam/{key}")
            b.row(f"{group}: {text}, centre baseline", f, f"{g}/baselines/centre_point/{key}")
            b.row(f"{group}: {text}, uniform baseline", f, f"{g}/baselines/uniform_brain/{key}")
        b.row(f"{group}: energy in mask, Grad-CAM", f, f"{g}/cam/energy")
        b.row(f"{group}: energy in mask, Gaussian baseline", f, f"{g}/baselines/gaussian_0.5r/energy")
        b.row(f"{group}: energy in mask, uniform baseline", f, f"{g}/baselines/uniform_brain/energy")
        b.row(
            f"{group}: pointing strict, Grad-CAM minus centre",
            f,
            f"{g}/paired_difference_cam_minus/centre_point/pointing_strict",
        )
    f = "p5_notumor_attention.json"
    base = f"{M}/headline/no_tumor"
    b.block("internal_test, no-tumor images: where the attention goes", "test")
    b.row("images", f, f"{base}/n")
    for text, key in (("head interior", "head_interior"), ("edge ring + background", "edge_plus_background")):
        b.row(f"{text}: share of CAM energy", f, f"{base}/energy_share/{key}")
        b.row(f"{text}: share of area", f, f"{base}/area_share/{key}")


def _shortcuts(b: Builder) -> None:
    b.section("shortcuts", "h. Shortcut checks")
    f = "p3_shortcut_checks.json"
    base = f"{M}/scale_only_probe_internal_test"
    b.block("internal_test: scale-only probe (original crop size only, P3-BAS-003)", "test")
    for text, key in HEAD_METRICS:
        b.row(text, f, f"{base}/{key}")
    base = f"{M}/counterfactual/rules/threshold/variants/A1/non_identity/overall"
    b.block("internal_test: resolution counterfactual on tumor images the downscale changes", "test")
    b.row("classifier: images", f, f"{base}/n")
    b.row("classifier: flip rate to no-tumor", f, f"{base}/flip_rate")
    b.derived(
        "classifier: images flipped to no-tumor (derived: flip rate × n)",
        f,
        "flip_count",
        f"{base}/flip_rate",
        f"{base}/n",
        f"{base}/n_predicted_tumor_original",
    )
    b.row("classifier: mean change in P(no tumor)", f, f"{base}/delta_p_no")
    f = "p4_seg_eval_internal_test.json"
    base = f"{M}/counterfactual/primary/overall"
    b.row("segmenter: masks lost", f, f"{base}/n_became_empty", f"{base}/n", style="of")
    b.row("segmenter: change in mean Dice", f, f"{base}/delta_mean_dice")
    f = "p5_rotation_counterfactual_val.json"
    b.block(
        "Validation (dev fold 0): orientation counterfactual on tumor images (A19/A20)",
        "val",
        "Concentration = mean rise of P(no tumor) / mean loss of the true class; 0.33 would be an even spread.",
    )
    for tr in ("rot90cw", "rot90ccw", "rot180", "vflip", "hflip"):
        t = f"{M}/transforms/{tr}/tumor"
        label = f"{tr} (control)" if tr == "hflip" else tr
        b.row(f"{label}: concentration on no-tumor", f, f"{t}/concentration/index")
        b.row(f"{label}: flips to no-tumor", f, f"{t}/n_flip_to_no", f"{t}/n_flip_denominator", style="of")
    f = "p3_eval_official.json"
    base = f"{M}/leakage_by_partner_location/groups"
    b.block(
        "official, exploratory: by where the near-copy of a test image lives (split defined after the overall score "
        "was known)",
        "test",
        "official — paper-comparable, leakage-affected. Exploratory, not a pre-registered test.",
    )
    for key, group in b.src.get(f, base).items():
        b.row(f"{group['label']}: images", f, ptr("metrics", "leakage_by_partner_location", "groups", key, "n"))
        if "rules" in group:
            b.row(
                f"{group['label']}: accuracy (A15 rule)",
                f,
                ptr("metrics", "leakage_by_partner_location", "groups", key, "rules", "threshold", "accuracy"),
            )
    b.sections[-1]["blocks"][-1]["after"] = class_mix_caveat(b.src.get(f, base))


def _data_quality(b: Builder, decisions: str) -> None:
    b.section("data", "i. Data-quality findings")
    f = "p1_dup_threshold_decision.json"
    b.block("Official test images with a near-duplicate in official train (NCC ≥ 0.98, 8 flips/rotations)", "other")
    for group in ("overall", *CLASSES, "no"):
        base = f"{M}/leakage_at_0.98/" + (group if group == "overall" else f"per_class/{group}")
        base += "/nn_rule_train_match"
        b.row(f"{group}: images", f, f"{base}/n", f"{base}/denominator", style="of")
        b.row(f"{group}: percent", f, f"{base}/pct")
    f = "p1_dup_pairs_random.json"
    for cause in b.src.get(f, f"{M}/leaked_test_images_cause_of_best_train_match/all_566"):
        b.row(
            f"cause of the best train match: {cause}",
            f,
            f"{M}/leaked_test_images_cause_of_best_train_match/all_566/{cause}",
        )
    f = "p2_ct_candidates.json"
    base = f"{M}/closure"
    b.block("CT images in a dataset described as MRI (visually confirmed, D-019 A10/A11)", "other")
    b.row("CT images in total", f, f"{base}/n_confirmed_total")
    for key in b.src.get(f, f"{base}/final_counts_by_split_class_incl_c00260"):
        b.row(f"split/class {key}", f, ptr("metrics", "closure", "final_counts_by_split_class_incl_c00260", key))
    f = "p2_dedup_actions.json"
    b.block("Label conflicts, duplicates and outliers", "other")
    for key in b.src.get(f, f"{M}/exclusions/per_split_reason"):
        if key.endswith("label_conflict"):
            b.row(
                f"label-conflict images excluded, {key.split('/')[0]}",
                f,
                ptr("metrics", "exclusions", "per_split_reason", key),
            )
    b.row("exact duplicates dropped from the training pool", f, f"{M}/n_dropped")
    f = "p2_outliers_after.json"
    b.row("images flagged by ≥ 2 outlier methods after preprocessing (%, dev)", f, f"{M}/verdict/overall_ge2_pct")
    b.row("rubric limit for retained outliers (%)", f, f"{M}/verdict/threshold_pct")
    f = "p5_orientation_review.json"
    b.block(
        "Orientation of dev images: rotated or inverted (visual review, image-level sample)",
        "other",
        f'Approved wording (D-015 A20), cue named: "{name_cue(quote_a20(decisions))}"',
    )
    for plane in ("axial", "coronal", "sagittal"):
        for group in ("tumor", "notumor"):
            base = f"{M}/summary/planes/{plane}/{group}"
            b.row(f"{plane}, {'no-tumor' if group == 'notumor' else 'tumor'}", f, f"{base}/k", f"{base}/n", style="of")


def _app(b: Builder) -> None:
    b.section("app", "j. App guards and latency (P6)")
    f = "p6_guard_threshold.json"
    t = b.src.get(f, f"{M}/selection/chosen_t")
    base = ptr("metrics", "false_warning", "table", f"{t:.2f}")
    b.block("Validation (dev fold 0): missed-tumor rotation warning", "val")
    b.row("warning threshold t", f, f"{M}/selection/chosen_t")
    b.row("false warnings (upright no-tumor images)", f, f"{base}/count", f"{base}/n", style="of")
    b.row("false-warning rate with 95% CI", f, f"{base}/rate", f"{base}/ci_lo", f"{base}/ci_hi", style="ci")
    c = f"{M}/catch/rotation_to_tumor_trigger_alone_pooled"
    b.row(
        "rotated tumors predicted no-tumor that the warning catches (by construction)",
        f,
        f"{c}/count",
        f"{c}/n",
        style="of",
    )
    f = "p6_latency.json"
    b.block("Latency per image, whole pipeline (ms)", "other")
    for dev, text in (("gpu", "GPU (bf16)"), ("cpu", "CPU (fp32)")):
        b.row(f"{text}: median", f, f"{M}/{dev}/wall_ms_per_image/median")
        b.row(f"{text}: 90th percentile", f, f"{M}/{dev}/wall_ms_per_image/p90")


def _reproducibility(b: Builder) -> None:
    b.section("repro", "k. Reproducibility (P7)")
    f = "p7_repro_env.json"
    b.block("R1: fresh clone and environment", "other")
    b.row("all environment checks passed", f, f"{M}/all_passed")
    b.row("package differences from the original freeze", f, f"{M}/freeze_diff/n_package_differences")
    b.row(
        "released files verified by sha256",
        f,
        f"{M}/weights_download/n_verified",
        f"{M}/weights_download/n_expected",
        style="of",
    )
    f = "p7_repro_data.json"
    b.block("R2: data pipeline rebuilt from raw", "other")
    b.row("raw files matching the P1 manifest", f, f"{M}/raw/n_match", f"{M}/raw/n_files", style="of")
    b.row(
        "must-be-identical processed files that differ",
        f,
        f"{M}/processed/n_class_a_not_identical",
        f"{M}/processed/n_class_a_files",
        style="of",
    )
    b.row("R2 passed", f, f"{M}/pass")
    f = "p7_repro_retrain.json"
    b.block("R3: retrained from scratch, compared on validation only", "val")
    for text, key in (
        ("checks within tolerance", "n_pass"),
        ("checks outside tolerance", "n_outside"),
        ("checks far outside tolerance", "n_far_outside"),
    ):
        b.row(text, f, f"{M}/{key}")
    f = "p7_repro_weights.json"
    b.block("R4: released weights reproduce the saved predictions (equality only, nothing scored)", "other")
    b.row("overall status", f, f"{M}/status")
    b.derived(
        "comparisons with verdict EXACT (derived: count of verdicts)",
        f,
        "exact_count",
        *(f"{M}/{model}" for model in ("classifier", "plane", "segmenter", "gradcam")),
    )
    for model in ("classifier", "plane", "segmenter", "gradcam"):
        for s in b.src.get(f, f"{M}/{model}"):
            b.row(f"{model}, {s}", f, f"{M}/{model}/{s}/verdict")


def build(sources: Sources | None = None, decisions: str | None = None) -> dict:
    """Assemble all sections (a–k) from the committed metrics files."""
    b = Builder(sources or Sources())
    decisions = DECISIONS.read_text() if decisions is None else decisions
    _headline(b)
    _ladder(b)
    _plane(b)
    _segmentation(b, decisions)
    _pipeline(b)
    _location(b)
    _gradcam(b)
    _shortcuts(b)
    _data_quality(b, decisions)
    _app(b)
    _reproducibility(b)
    return {"sections": b.sections, "not_available": NOT_AVAILABLE}


def _cell(text: str) -> str:
    return text.replace("|", "\\|")


def render(results: dict) -> str:
    """RESULTS.md text; no timestamp or hash, so unchanged sources give an unchanged file."""
    out = [HEADER, LEGEND, ""]
    for sec in results["sections"]:
        out += [f"## {sec['title']}", ""]
        for block in sec["blocks"]:
            out += [f"### {block['title']}", ""]
            if block["note"]:
                out += [block["note"], ""]
            out += ["| quantity | value | file | key |", "|---|---|---|---|"]
            for r in block["rows"]:
                keys = " ".join(f"`{p}`" for p in r["pointers"])
                out.append(f"| {_cell(r['label'])} | {_cell(r['value'])} | `{r['json']}` | {keys} |")
            out.append("")
            if block.get("after"):
                out += [block["after"], ""]
    return "\n".join(out) + "\n"


def main() -> int:
    results = build()
    cfg = load_config(repo_path("configs/audit.yaml"))
    RESULTS_MD.write_text(render(results), encoding="utf-8")
    sources = sorted({r["json"] for s in results["sections"] for k in s["blocks"] for r in k["rows"]})
    write_metrics_json(
        RESULTS_JSON,
        run_id="p7_final_results",
        phase=7,
        task="REP",
        cfg=cfg,
        metrics={**results, "source_files": sources},
        artifacts=[str(RESULTS_MD.relative_to(REPO_ROOT)), str(RESULTS_JSON.relative_to(REPO_ROOT))],
    )
    n_rows = sum(len(k["rows"]) for s in results["sections"] for k in s["blocks"])
    print(
        f"wrote {RESULTS_MD.relative_to(REPO_ROOT)} and {RESULTS_JSON.relative_to(REPO_ROOT)}: {n_rows} rows from "
        f"{len(sources)} files; {len(results['not_available'])} items not available"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
