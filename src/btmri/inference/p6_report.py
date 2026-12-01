"""P6.5: build the Phase 6 documents from templates, so that no measurement in them is typed by hand.

``python -m btmri.inference.p6_report``

Placeholders: ``{{<json stem>:<key>/<key>|<format>}}``, ``{{table:<name>}}``, ``{{call:<name>}}``. Values come from the P6 metrics
JSON files, ``configs/models.yaml`` and, for the timeline, the headings of the phase log. Nothing is computed beyond formatting,
subtractions of saved counts and picking the largest listed value. No model is loaded, no image is opened, no metric is written.
"""

from __future__ import annotations

import argparse
import re
from typing import Any, Callable

import yaml

from btmri.eval.phase_report import PLACEHOLDER, TEMPLATES, lookup, merged, metrics
from btmri.inference.predict import DISCLAIMER, cpu_numerics_note
from btmri.utils.paths import DOCS, REPO_ROOT

REPORT = DOCS / "phases" / "PHASE_6_REPORT.md"
LOG = DOCS / "phases" / "PHASE_6_LOG.md"
MODELS_YAML = "configs/models.yaml"
# (template, document, marker): with a marker only the text between <!-- marker:begin/end --> of the document is replaced
TARGETS = (
    (TEMPLATES / "PHASE_6_REPORT.md.tmpl", REPORT, None),
    (TEMPLATES / "APP.md.tmpl", DOCS / "APP.md", None),
    (TEMPLATES / "DEFENSE_P6.md.tmpl", DOCS / "DEFENSE.md", "p6-defense"),
)
CLASS = {"gl": "glioma", "me": "meningioma", "pi": "pituitary", "no": "no tumor"}
PLANE = {"ax": "axial", "co": "coronal", "sa": "sagittal"}
STAGES = ("decode", "preprocessing", "classification", "plane", "segmentation", "location", "gradcam", "total")


def src(stem: str, key: str) -> str:
    """The citation put in a table row: file and slash-separated key path inside its ``metrics`` section."""
    return f"`reports/metrics/{stem}.json` → `{key}`"


def table(header: list[str], rows: list[list[str]]) -> list[str]:
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header), *["| " + " | ".join(r) + " |" for r in rows]]


def share(r: dict) -> str:
    """k/n = rate [95% CI] of a saved rate record."""
    return f"{r['count']}/{r['n']} = {pct(r['rate'])} [{pct(r['ci_lo'])}, {pct(r['ci_hi'])}]"


def pct(v: float) -> str:
    return f"{100 * v:.1f}%"


def sci(v: float) -> str:
    return "0" if v == 0 else f"{v:.2e}"


FORMATS: dict[str, Callable[[Any], str]] = {
    "": str,
    "int": lambda v: f"{int(v):,}",
    "d0": lambda v: f"{v:.0f}",
    "d2": lambda v: f"{v:.2f}",
    "d3": lambda v: f"{v:.3f}",
    "d4": lambda v: f"{v:.4f}",
    "sci": sci,
    "pct": pct,
    "pct0": lambda v: f"{100 * v:.0f}%",
    "share": share,
}


# ------------------------------------------------------------------ tables
def t_preprocessing() -> list[str]:
    p = metrics("p6_parity")["preprocessing"]
    rows = [
        [label, str(p[key]), src("p6_parity", f"preprocessing/{key}")]
        for label, key in (
            ("images compared", "n"),
            ("max pixel difference, model input", "max_abs_pixel_diff_zeroed_model_input"),
            ("max pixel difference, crop before zeroing", "max_abs_pixel_diff_unzeroed_crop"),
            ("images with the same crop geometry", "n_geometry_equal_to_metadata"),
        )
    ]
    return table(["preprocessing check", "value", "source"], rows)


def t_parity() -> list[str]:
    m = metrics("p6_parity")
    rows = []
    for model in ("classifier", "plane"):
        for scope, key in (
            ("full reference batches", model),
            ("last partial batch, at its own size", f"{model}/last_partial_batch"),
            ("all images, as `predict()` runs them", f"{model}/all_images_as_predict_runs"),
        ):
            r = lookup("p6_parity", key)
            agree = r.get("n_decision_agree", r["n_argmax_agree"])
            rows.append(
                [
                    model,
                    scope,
                    str(r["n"]),
                    sci(r["max_abs_dp"]),
                    str(r["n_images_above_tolerance"]),
                    f"{agree}/{r['n']}",
                    "yes" if r["pass"] else "**no** (disclosed)",
                    src("p6_parity", key),
                ]
            )
    for stage in ("before_min_area", "after_min_area"):
        r = m["segmenter"][stage]
        rows.append(
            [
                "segmenter",
                stage.replace("_", " ").replace("min area", "min-area"),
                str(r["n"]),
                f"min Dice {r['min_dice']:.4f}",
                str(r["n_below_tolerance"]),
                f"{r['n_identical']}/{r['n']} identical",
                "yes" if r["pass"] else "**no**",
                src("p6_parity", f"segmenter/{stage}"),
            ]
        )
    return table(
        [
            "model",
            "scope",
            "n",
            "max \\|Δp\\| or Dice",
            "images outside tolerance",
            "decisions / masks agree",
            "within tolerance",
            "source",
        ],
        rows,
    )


def t_mapping() -> list[str]:
    rows = []
    for key, name in (
        ("this_inverse", "`mapping.mask_to_original` (used)"),
        ("plain_nearest_p2_to_original_coords", "plain nearest-neighbour inverse (not used)"),
    ):
        r = metrics("p6_parity")["inverse_mapping"][key]
        rows.append(
            [
                name,
                f"{r['dice_median']:.4f} / {r['dice_min']:.4f}",
                f"{r['centroid_error_px_median']:.3f} / {r['centroid_error_px_p95']:.3f} / {r['centroid_error_px_max']:.3f}",
                str(r["n_lost"]),
                src("p6_parity", f"inverse_mapping/{key}"),
            ]
        )
    return table(
        ["inverse", "Dice median / min", "centroid error px, median / p95 / max", "masks lost", "source"], rows
    )


def t_precision() -> list[str]:
    rows = []
    for key, name in (
        ("bf16_batch32_reference_order", "bf16, batch 32 (the evaluated mode)"),
        ("bf16_batch1", "bf16, batch 1"),
        ("fp32_batch1_tf32_default", "fp32, batch 1, TF32 on"),
        ("fp32_batch32_tf32_off", "fp32, batch 32, TF32 off"),
        ("cpu_fp32_batch1", "CPU fp32, batch 1"),
    ):
        r = metrics("p6_parity")["diagnostics"]["classifier"][key]
        rows.append(
            [
                name,
                sci(r["max_abs_dp"]),
                sci(r["p99_abs_dp"]),
                f"{r['n'] - r['n_decision_agree']}/{r['n']}",
                str(r["n_tumor_vs_no_tumor_flips"]),
                src("p6_parity", f"diagnostics/classifier/{key}"),
            ]
        )
    return table(
        [
            "classifier mode (same pixels)",
            "max \\|Δp\\|",
            "p99 \\|Δp\\|",
            "A15 decisions that differ",
            "of them tumor / no tumor",
            "source",
        ],
        rows,
    )


def t_confidence() -> list[str]:
    rows = []
    for i, r in enumerate(metrics("p6_parity")["diagnostics"]["classifier"]["cpu_fp32_by_reference_confidence"]):
        rows.append(
            [
                f"{r['reference_max_prob_from']} to {min(r['reference_max_prob_below'], 1.0)}",
                str(r["n"]),
                f"{r['median_abs_dp']:.4f}",
                f"{r['max_abs_dp']:.4f}",
                str(r["n_decisions_differ"]),
                src("p6_parity", f"diagnostics/classifier/cpu_fp32_by_reference_confidence/{i}"),
            ]
        )
    return table(
        ["bf16 highest class probability", "n", "median \\|Δp\\|", "max \\|Δp\\|", "decisions differ", "source"], rows
    )


def t_false_warning() -> list[str]:
    g = metrics("p6_guard_threshold")
    chosen = f"{g['selection']['chosen_t']:.2f}"
    rows = []
    for t, r in g["false_warning"]["table"].items():
        planes = [f"{r['by_plane'][p]['count']}/{r['by_plane'][p]['n']}" for p in PLANE]
        rows.append(
            [
                f"**{t} (chosen)**" if t == chosen else t,
                share(r),
                *planes,
                src("p6_guard_threshold", f"false_warning/table/{t}"),
            ]
        )
    return table(["t", "false-warning rate [95% CI]", *PLANE.values(), "source"], rows)


def t_catch() -> list[str]:
    g = metrics("p6_guard_threshold")
    chosen = f"{g['selection']['chosen_t']:.2f}"
    rows = []
    for name, r in g["catch"]["table"][chosen]["per_transform"].items():
        rows.append(
            [
                name,
                f"{r['count']}/{r['n']}",
                "; ".join(g["restored_views"][name]),
                src("p6_guard_threshold", f"catch/table/{chosen}/per_transform/{name}") + f", `restored_views/{name}`",
            ]
        )
    pooled = g["catch"]["table"][chosen]["pooled"]
    rows.append(["pooled", share(pooled), "—", src("p6_guard_threshold", f"catch/table/{chosen}/pooled")])
    return table(
        [
            "transform of a val tumor image",
            "caught / predicted no tumor",
            "why the guard sees a tumor (by construction)",
            "source",
        ],
        rows,
    )


def t_upright() -> list[str]:
    u = metrics("p6_guard_threshold")["upright_rates_by_true_class"]
    keys = ("orientation_sensitivity_note", "uncertain_notice", "missed_tumor_warning_at_chosen_t")
    rows = []
    for group in ("overall", *CLASS):
        rows.append(
            [
                CLASS.get(group, "all"),
                *[share(u[k][group]) for k in keys],
                "<br>".join(src("p6_guard_threshold", f"upright_rates_by_true_class/{k}/{group}") for k in keys),
            ]
        )
    return table(
        ["true class (upright val)", "orientation note", "uncertainty notice", "missed-tumor warning", "source"], rows
    )


def t_release() -> list[str]:
    manifest = yaml.safe_load((REPO_ROOT / MODELS_YAML).read_text())
    rows = [
        [
            m["run_id"],
            f"`{f['asset']}`",
            f"{f['size']:,}",
            f"`{f['sha256']}`",
            f"`{MODELS_YAML}` → `models/{i}/files/{j}`",
        ]
        for i, m in enumerate(manifest["models"])
        for j, f in enumerate(m["files"])
    ]
    return table(["run ID", "release asset", "bytes", "sha256", "source"], rows)


def t_release_check() -> list[str]:
    r = metrics("p6_latency")["release_check"]
    rows = [
        [label, str(r[key]), src("p6_latency", f"release_check/{key}")]
        for label, key in (
            ("download folder", "release_dir"),
            ("images compared", "n_images"),
            ("max \\|Δp\\|", "max_abs_dp"),
            ("masks equal", "all_masks_equal"),
            ("files opened under `models/` during the run", "n_files_opened_under_models_during_release_run"),
            ("pass", "pass"),
        )
    ]
    return table(["clean-folder check", "value", "source"], rows)


def t_latency() -> list[str]:
    lat = metrics("p6_latency")

    def cells(r):
        return " / ".join(f"{r[k]:.0f}" for k in ("median", "p90", "min", "max"))

    rows = [
        [
            "wall time of `predict()`",
            cells(lat["gpu"]["wall_ms_per_image"]),
            cells(lat["cpu"]["wall_ms_per_image"]),
            src("p6_latency", "gpu/wall_ms_per_image") + ", `cpu/wall_ms_per_image`",
        ]
    ]
    rows += [
        [
            s,
            cells(lat["gpu"]["stage_ms"][s]),
            cells(lat["cpu"]["stage_ms"][s]),
            src("p6_latency", f"gpu/stage_ms/{s}") + f", `cpu/stage_ms/{s}`",
        ]
        for s in STAGES
    ]
    rows.append(
        [
            "model loading, once per process (median)",
            f"{lat['gpu']['cold_model_load']['median_ms']:.0f}",
            f"{lat['cpu']['cold_model_load']['median_ms']:.0f}",
            src("p6_latency", "gpu/cold_model_load/median_ms") + ", `cpu/cold_model_load/median_ms`",
        ]
    )
    return table(["milliseconds per image: median / p90 / min / max", "GPU (bf16)", "CPU (fp32)", "source"], rows)


def t_cpu_gpu() -> list[str]:
    c = metrics("p6_latency")["cpu_vs_gpu_information_only"]
    total = ", `cpu_vs_gpu_information_only/n`"  # the n of every k/n row
    rows = [
        [label, text, src("p6_latency", f"cpu_vs_gpu_information_only/{key}") + (total if "/" in text else "")]
        for label, key, text in (
            ("decisions agree", "n_decision_agree", f"{c['n_decision_agree']}/{c['n']}"),
            ("planes agree", "n_plane_agree", f"{c['n_plane_agree']}/{c['n']}"),
            ("masks pixel-identical", "n_masks_identical", f"{c['n_masks_identical']}/{c['n']}"),
            ("largest probability difference", "max_abs_dp", f"{c['max_abs_dp']:.3f}"),
        )
    ]
    return table(["CPU against GPU, same images", "value", "source"], rows)


def t_timeline() -> list[str]:
    """The dated headings of the phase log (the P6.5 entry itself is stated in the text)."""
    heads = re.findall(r"(?m)^## (\d{4}-\d\d-\d\d \d\d:\d\d) — (.+)$", LOG.read_text(encoding="utf-8"))
    return table(
        ["time (Cairo)", "log entry"],
        [[when, what.replace("*", "")] for when, what in heads if not what.startswith("P6.5")],
    )


TABLES: dict[str, Callable[[], list[str]]] = {
    name[2:]: fn for name, fn in globals().items() if name.startswith("t_") and callable(fn)
}


# ------------------------------------------------------------------ single derived values
def notumor_images() -> int:
    lat = metrics("p6_latency")
    return lat["n_images"] - lat["gpu"]["n_tumor_decisions"]


def tumor_masks_identical() -> str:
    """Identical masks among tumor decisions: the empty masks of no-tumor images are identical by construction."""
    lat = metrics("p6_latency")
    none = notumor_images()
    return f"{lat['cpu_vs_gpu_information_only']['n_masks_identical'] - none}/{lat['n_images'] - none}"


def highest_note_class() -> str:
    u = metrics("p6_guard_threshold")["upright_rates_by_true_class"]["orientation_sensitivity_note"]
    return CLASS[max(CLASS, key=lambda c: u[c]["rate"])]


CALLS: dict[str, Callable[[], Any]] = {
    "notumor_images": notumor_images,
    "tumor_masks_identical": tumor_masks_identical,
    "highest_note_class": highest_note_class,
    "disclaimer": lambda: DISCLAIMER,
    "cpu_note": lambda: cpu_numerics_note()["message"],
}


def resolve(expr: str) -> str:
    source, _, fmt = expr.strip().partition("|")
    stem, _, path = source.partition(":")
    if stem == "table":
        return "\n".join(TABLES[path]())
    if stem == "call":
        return str(CALLS[path]())
    return FORMATS[fmt](lookup(stem, path))


def render(template: str) -> str:
    return PLACEHOLDER.sub(lambda m: resolve(m.group(1)), template)


def render_documents() -> None:
    for template, document, marker in TARGETS:
        body = render(template.read_text(encoding="utf-8"))
        current = document.read_text(encoding="utf-8") if marker else ""
        document.write_text(merged(current, body, marker), encoding="utf-8")
        print("->", document.relative_to(REPO_ROOT))


def main() -> None:
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    render_documents()


if __name__ == "__main__":
    main()
