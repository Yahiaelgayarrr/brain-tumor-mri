"""P5.6: build the Phase 5 documents from templates, so that no measurement in them is typed by hand.

``python -m btmri.xai.p5_report``

Placeholders are the P3.7 ones (``{{<json stem>:<key>/<key>|<format>}}``, ``{{table:<name>}}``). Every value comes from a JSON file
written by an earlier Phase 5 task: nothing is computed here beyond formatting, min / max of listed values and row sums of saved
confusion counts. No model is loaded, no image is opened and no new metric file is written.
"""

from __future__ import annotations

import argparse
from typing import Any, Callable

from btmri.eval import final_report as F
from btmri.eval.phase_report import PLACEHOLDER, TEMPLATES, lookup, merged, metrics, path_of, table
from btmri.utils.paths import DOCS

REPORT = DOCS / "phases" / "PHASE_5_REPORT.md"
# (template, document, marker): with a marker only the text between <!-- marker:begin/end --> of the document is replaced
TARGETS = (
    (TEMPLATES / "PHASE_5_REPORT.md.tmpl", REPORT, None),
    (TEMPLATES / "DEFENSE_P5.md.tmpl", DOCS / "DEFENSE.md", "p5-defense"),
)
CLASS = {"gl": "glioma", "me": "meningioma", "pi": "pituitary"}
PLANES = ("axial", "coronal", "sagittal")
TERTILES = ("small", "medium", "large")
ROTATIONS = ("rot90cw", "rot90ccw", "rot180", "vflip")
TRANSFORMS = ("identity", "hflip", *ROTATIONS)
METRIC = (("pointing_strict", "pointing strict"), ("pointing_15px", "pointing 15 px"), ("energy", "energy in mask"))
ROWS = (
    ("layer4_bf16", "layer4 bf16 (primary)"),
    ("layer4_fp32", "layer4 fp32 (secondary)"),
    ("layer3_bf16", "layer3 bf16 (secondary; precision-unstable)"),
    ("layer3_fp32", "layer3 fp32 (secondary; precision-unstable)"),
)
REGIONS = ("head_interior", "head_edge_ring", "zeroed_background", "edge_plus_background")
HIGH = 0.99  # A16: derived values at or above this get a LEAKAGE CHECK
# synthetic-case names (btmri.location.selftest) by the rule branch they exercise
BRANCHES = (
    ("side: image left / image right / midline", ("image_left", "image_right", "midline_central")),
    ("midline band: edge counts as midline, one pixel past does not", ("side_band_boundary", "side_just_outside")),
    ("vertical band: edge counts as mid", ("vertical_band_boundary",)),
    ("central / peripheral on each side of the cut", ("central_inside_cut", "peripheral_outside_cut")),
    ("axial anterior / posterior (and the plane alias)", ("axial_anterior", "axial_posterior")),
    ("coronal superior / inferior / mid", ("coronal_superior", "coronal_inferior", "coronal_mid")),
    (
        "sagittal: side not applicable, image-relative horizontal",
        ("sagittal_superior_left", "sagittal_inferior_right", "sagittal_central"),
    ),
    (
        "sagittal anterior/posterior when an anterior side is set (off in the real config)",
        ("sagittal_front_left", "sagittal_front_right", "sagittal_ap_mid"),
    ),
    ("several regions: union centroid", ("two_components",)),
    ("empty mask", ("empty_mask",)),
    ("tumor partly outside the brain mask", ("partly_outside_brain",)),
    ("invalid input raises", ("invalid_plane", "empty_brain_mask", "empty_brain_image")),
    ("brain mask: hole filled, speck dropped", ("brain_mask_hole_and_speck",)),
)


def ci(rec: dict, signed: bool = False, digits: int = 4) -> str:
    if digits == 4:
        return F.ci(rec, signed)
    f = f"{{:{'+' if signed else ''}.{digits}f}}"
    return f"{f.format(rec['point'])} [{f.format(rec['lo'])}, {f.format(rec['hi'])}]"


def ci3(rec: dict) -> str:
    return ci(rec, digits=3)


def sci3(rec: dict) -> str:
    return ci(rec, signed=True, digits=3)


FORMATS: dict[str, Callable[[Any], str]] = {
    "": lambda v: f"{v:.4f}" if isinstance(v, float) else str(v),
    "ci": ci,
    "ci3": ci3,
    "sci": lambda v: ci(v, signed=True),
    "sci3": sci3,
    "signed": lambda v: f"{v:+.4f}",
    "int": lambda v: f"{int(v):,}",
    "d1": lambda v: f"{v:.1f}",
    "d2": lambda v: f"{v:.2f}",
    "d3": lambda v: f"{v:.3f}",
    "s3": lambda v: f"{v:+.3f}",
    "pct0": lambda v: f"{100 * v:.0f}%",
    "sci_e": lambda v: f"{v:.1e}",
}


def concentration_range() -> str:
    """Smallest to largest concentration index over the four non-control transforms (val tumor images)."""
    values = [
        metrics("p5_rotation_counterfactual_val")["transforms"][t]["tumor"]["concentration"]["index"]["point"]
        for t in ROTATIONS
    ]
    return f"{min(values):.2f}–{max(values):.2f}"


def gt_row_total(plane: str, label: str) -> int:
    """How many ground-truth descriptions of a plane carry a vertical word (row sum of the saved confusion counts)."""
    conf = metrics("p5_location_agreement")["rows"]["primary"]["confusion"]["vertical"][plane]
    return sum(conf["counts_gt_rows_pred_cols"][conf["labels"].index(label)])


# ------------------------------------------------------------------ tables
def t_branches() -> list[str]:
    cases = {c["name"]: c for c in metrics("p5_location_tests")["cases"]}
    listed = [n for _, names in BRANCHES for n in names]
    if sorted(listed) != sorted(cases):
        raise ValueError("the branch table does not list every synthetic case exactly once")
    rows = [
        [branch, ", ".join(f"`{n}`" for n in names), f"{sum(cases[n]['pass'] for n in names)}/{len(names)}"]
        for branch, names in BRANCHES
    ]
    return table(["rule branch", "synthetic cases", "passed"], rows, path_of("p5_location_tests"))


def t_orientation() -> list[str]:
    rows = []
    for plane, groups in metrics("p5_orientation_review")["summary"]["planes"].items():
        for group, r in groups.items():
            grids = r["k_n_per_grid"]

            def cell(g):
                return "{}/{}".format(*grids[g]) if g in grids else "—"

            rows.append(
                [
                    plane,
                    "tumor" if group == "tumor" else "no tumor",
                    cell("primary"),
                    cell("supplementary"),
                    f"{r['k']}/{r['n']}",
                    f"[{r['wilson95_lo']:.4f}, {r['wilson95_hi']:.4f}]",
                    str(r["n_unjudgeable"]),
                ]
            )
    return table(
        [
            "plane",
            "group",
            "primary sample",
            "supplementary sample",
            "inconsistent / reviewed",
            "Wilson 95%",
            "unjudgeable",
        ],
        rows,
        path_of("p5_orientation_review") + " → summary",
    )


def _agreement_groups() -> list[tuple[str, dict]]:
    rows = metrics("p5_location_agreement")["rows"]
    primary = rows["primary"]
    return [
        ("primary: all", primary["overall"]),
        *[(f"primary: {CLASS[c]}", primary["per_class"][c]) for c in CLASS],
        *[(f"primary: {p}", primary["per_plane"][p]) for p in PLANES],
        ("pipeline (classifier gate): all", rows["pipeline"]["overall"]),
        ("predicted plane: all", rows["predicted_plane"]["overall"]),
    ]


def _share(block: dict) -> str:
    if block["share"] is None:
        return "—"
    return f"{ci(block['share'])} (n={block['n']})"


ATTRIBUTES = (
    ("side", "side"),
    ("centrality", "central/peripheral"),
    ("vertical", "vertical"),
    ("horizontal", "horizontal (sagittal)"),
    ("joint", "side+central+vertical"),
)


def t_agreement() -> list[str]:
    rows = [
        [name, f"{g['n_compared']}/{g['n_images']}", *[_share(g["agreement"][a]) for a, _ in ATTRIBUTES]]
        for name, g in _agreement_groups()
    ]
    return table(
        ["row", "compared / images", *[v for _, v in ATTRIBUTES]], rows, path_of("p5_location_agreement") + " → rows"
    )


def t_continuous() -> list[str]:
    primary = metrics("p5_location_agreement")["rows"]["primary"]
    groups = [
        ("all", primary["overall"]),
        *[(CLASS[c], primary["per_class"][c]) for c in CLASS],
        *[(p, primary["per_plane"][p]) for p in PLANES],
    ]
    rows = []
    for name, g in groups:
        c = g["continuous"]
        rows.append(
            [
                name,
                str(g["n_compared"]),
                *[
                    f"{ci(c[k]['median'], digits=2)}; mean {c[k]['mean']['point']:.2f}"
                    for k in ("centroid_px", "centroid_pct_width")
                ],
                f"{ci3(c['bbox_iou']['median'])}; mean {c['bbox_iou']['mean']['point']:.3f}",
            ]
        )
    return table(
        [
            "primary row",
            "n",
            "centroid distance px: median [CI]; mean",
            "centroid distance % brain width: median [CI]; mean",
            "bbox IoU: median [CI]; mean",
        ],
        rows,
        path_of("p5_location_agreement") + " → rows.primary",
    )


def t_boundary() -> list[str]:
    rows = [
        [
            name,
            f"{b['n_disagree']}",
            f"{b['n_disagree_near_cut']} ({b['share_disagree_near_cut']:.3f})",
            f"{b['n_all_near_cut']}/{b['n_compared']} ({b['share_all_near_cut']:.3f})",
        ]
        for name, b in metrics("p5_location_agreement")["rows"]["primary"]["boundary"].items()
        if isinstance(b, dict)
    ]
    return table(
        ["attribute", "disagreements", "of them with ground truth near the cut", "all compared images near the cut"],
        rows,
        path_of("p5_location_agreement") + " → rows.primary.boundary",
    )


def t_missed() -> list[str]:
    rows = []
    for key in ("primary", "pipeline", "predicted_plane"):
        m = metrics("p5_location_agreement")["rows"][key]["missed"]
        rows.append(
            [
                key,
                str(m["n"]),
                " / ".join(str(m["by_class"].get(c, 0)) for c in CLASS),
                " / ".join(str(m["by_plane"].get(p, 0)) for p in PLANES),
                str(m["n_gated_out"]),
            ]
        )
    return table(
        [
            "row",
            "missed tumor images",
            "glioma / meningioma / pituitary",
            "axial / coronal / sagittal",
            "closed by the gate",
        ],
        rows,
        path_of("p5_location_agreement") + " → rows.*.missed",
    )


def t_rotation() -> list[str]:
    rows = []
    for name in TRANSFORMS:
        b = metrics("p5_rotation_counterfactual_val")["transforms"][name]["tumor"]
        index = b["concentration"]["index"]
        shown = "—" if index is None or index.get("point") is None else ci3(index)

        def flip(k, n):
            return f"{b[n]}/{b['n_flip_denominator']} ({b[k]['point']:.3f})"

        rows.append(
            [
                name,
                ci(b["mean_dp_no"], signed=True),
                ci(b["mean_dp_true"], signed=True),
                ci(b["mean_dp_other_tumor"], signed=True),
                flip("flip_to_no", "n_flip_to_no"),
                flip("flip_to_other_tumor", "n_flip_to_other_tumor"),
                shown,
                b["concentration"]["reading"],
            ]
        )
    return table(
        [
            "transform",
            "ΔP(no tumor)",
            "ΔP(true class)",
            "ΔP(other two types)",
            "flipped to no tumor",
            "flipped to another type",
            "concentration index",
            "reading (rule fixed in advance)",
        ],
        rows,
        path_of("p5_rotation_counterfactual_val") + " → transforms.*.tumor (fold-0 val)",
    )


def t_rotation_notumor() -> list[str]:
    rows = []
    for name in TRANSFORMS:
        b = metrics("p5_rotation_counterfactual_val")["transforms"][name]["no_tumor"]
        rows.append([name, ci(b["mean_dp_no"], signed=True), f"{b['n_flip_to_tumor']}/{b['n_flip_denominator']}"])
    return table(
        ["transform", "ΔP(no tumor)", "flipped to tumor"],
        rows,
        path_of("p5_rotation_counterfactual_val") + " → transforms.*.no_tumor (fold-0 val)",
    )


def _headline_name(key: str) -> str:
    if key in ("overall", "correct", "misclassified"):
        return {"overall": "all", "correct": "all correct", "misclassified": "all misclassified"}[key]
    c, state = key.split("_")
    return f"{CLASS[c]} {state}"


def t_headline() -> list[str]:
    rows = []
    for key, g in metrics("p5_gradcam_eval")["headline"]["groups"].items():
        for metric, label in METRIC:
            base, diff = g["baselines"], g["paired_difference_cam_minus"]

            def cell(block, b):
                return ci3(block[b][metric]) if metric in block[b] else "—"

            def dcell(b):
                return sci3(diff[b][metric]) if metric in diff[b] else "—"

            rows.append(
                [
                    f"{_headline_name(key)} ({g['n']})",
                    label,
                    ci3(g["cam"][metric]),
                    *[cell(base, b) for b in ("centre_point", "gaussian_0.5r", "uniform_brain")],
                    *[dcell(b) for b in ("centre_point", "gaussian_0.5r", "uniform_brain")],
                ]
            )
    return table(
        [
            "group (n)",
            "measure",
            "Grad-CAM",
            "centre point",
            "centred Gaussian",
            "uniform",
            "CAM − centre",
            "CAM − Gaussian",
            "CAM − uniform",
        ],
        rows,
        path_of("p5_gradcam_eval") + " → headline.groups",
    )


def _cam_row(name: str, r: dict) -> list[str]:
    cam, diff = r["cam"], r["paired_difference_cam_minus"]
    return [
        f"{name} ({r['n']})",
        *[ci3(cam[m]) for m, _ in METRIC],
        sci3(diff["centre_point"]["pointing_strict"]),
        sci3(diff["centre_point"]["pointing_15px"]),
        sci3(diff["gaussian_0.5r"]["energy"]),
        sci3(diff["uniform_brain"]["energy"]),
    ]


CAM_HEADER = [
    "group (n)",
    *[label for _, label in METRIC],
    "strict: CAM − centre",
    "15 px: CAM − centre",
    "energy: CAM − Gaussian",
    "energy: CAM − uniform",
]


def t_breakdown() -> list[str]:
    e = metrics("p5_gradcam_eval")
    row = e["rows"]["layer4_bf16"]
    c1, c2 = e["definitions"]["size_tertiles"]["cutpoints_px"]
    size = {
        "small": f"small (≤ {c1:.0f} px)",
        "medium": f"medium ({c1:.0f} < area ≤ {c2:.0f} px)",
        "large": f"large (> {c2:.0f} px)",
    }
    rows = [
        *[_cam_row(CLASS[c], row["per_class"][c]) for c in CLASS],
        *[_cam_row(p, row["per_plane"][p]) for p in PLANES],
        *[_cam_row(size[t], row["per_size_tertile"][t]) for t in TERTILES],
    ]
    return table(
        CAM_HEADER, rows, path_of("p5_gradcam_eval") + " → rows.layer4_bf16.per_class / per_plane / per_size_tertile"
    )


def t_secondary() -> list[str]:
    rows = []
    for key, name in ROWS:
        o = metrics("p5_gradcam_eval")["rows"][key]["overall"]
        rows.append([*_cam_row(name, o), f"{o['n_all_zero']} / {o['n_tied_max']}"])
    dev = metrics("p5_gradcam_eval_val")["rows"]["layer4_bf16"]["overall"]
    rows.append(
        [
            *_cam_row("**dev rehearsal**: fold-0 val, layer4 bf16 (not a test result)", dev),
            f"{dev['n_all_zero']} / {dev['n_tied_max']}",
        ]
    )
    return table(
        ["row (n)", *CAM_HEADER[1:], "all-zero / tied maps"],
        rows,
        path_of("p5_gradcam_eval", "p5_gradcam_eval_val") + " → rows.*.overall",
    )


def t_sigma() -> list[str]:
    o = metrics("p5_gradcam_eval")["rows"]["layer4_bf16"]["overall"]
    rows = [
        [
            f"{s} × r_eq",
            ci3(o["baselines"][f"gaussian_{s}r"]["energy"]),
            sci3(o["paired_difference_cam_minus"][f"gaussian_{s}r"]["energy"]),
        ]
        for s in ("0.25", "0.5", "1.0")
    ]
    return table(
        ["Gaussian σ", "baseline energy", "CAM − Gaussian (energy)"],
        rows,
        path_of("p5_gradcam_eval") + " → rows.layer4_bf16.overall",
    )


def _regions(name: str, g: dict) -> list[str]:
    def cell(r):
        return f"{g['energy_share'][r]['point']:.3f} ({g['area_share'][r]['point']:.3f})"

    tumor = cell("tumor_mask") if "tumor_mask" in g["energy_share"] else "—"
    return [
        f"{name} ({g['n']})",
        *[cell(r) for r in REGIONS[:3]],
        ci3(g["energy_share"]["edge_plus_background"]),
        f"{g['area_share']['edge_plus_background']['point']:.3f}",
        tumor,
        f"{g['mean_ring_width_px']:.1f}",
    ]


def t_regions() -> list[str]:
    r = metrics("p5_notumor_attention")["rows"]["layer4_bf16"]["ring"]["0.10"]
    rows = [
        _regions("no tumor", r["no_tumor"]),
        _regions("tumor", r["tumor"]),
        *[_regions(f"no tumor, {p}", r["no_tumor_per_plane"][p]) for p in PLANES],
    ]
    return table(
        [
            "group (n)",
            "head interior: energy (area)",
            "head-edge ring: energy (area)",
            "zeroed background: energy (area)",
            "ring + background energy [CI]",
            "ring + background area",
            "inside tumor mask: energy (area)",
            "mean ring width, px",
        ],
        rows,
        path_of("p5_notumor_attention") + " → rows.layer4_bf16.ring.0.10",
    )


def t_rings() -> list[str]:
    rows = []
    for key, name in ROWS:
        for f in ("0.05", "0.10", "0.15"):
            r = metrics("p5_notumor_attention")["rows"][key]["ring"][f]
            d = r["difference_no_tumor_minus_tumor_edge_plus_background"]

            def side(g):
                return (
                    f"{r[g]['energy_share']['edge_plus_background']['point']:.3f} "
                    f"({r[g]['area_share']['edge_plus_background']['point']:.3f})"
                )

            rows.append(
                [
                    name,
                    f,
                    side("no_tumor"),
                    side("tumor"),
                    sci3(d["energy_share"]),
                    sci3(d["area_share"]),
                    f"{r['no_tumor']['n']} / {r['tumor']['n']}",
                ]
            )
    return table(
        [
            "row",
            "ring (× r_eq)",
            "no tumor: ring + background energy (area)",
            "tumor: same",
            "no tumor − tumor, energy",
            "no tumor − tumor, area",
            "n no tumor / tumor",
        ],
        rows,
        path_of("p5_notumor_attention") + " → rows",
    )


def t_specificity() -> list[str]:
    rows = []
    for rule, name in (("a15", "A15 (primary)"), ("argmax", "plain argmax")):
        for measure, label in (
            ("no_tumor_specificity", "no-tumor specificity"),
            ("tumor_sensitivity", "tumor sensitivity"),
        ):
            for plane in ("overall", *PLANES):
                r = metrics("p5_notumor_attention")["specificity_by_plane"][rule][measure][plane]
                rows.append(
                    [
                        name,
                        label,
                        plane,
                        f"{r['k']}/{r['n']}",
                        f"{r['rate']:.4f}",
                        f"[{r['wilson95_lo']:.4f}, {r['wilson95_hi']:.4f}]",
                        ci(r["cluster_bootstrap95"]),
                    ]
                )
    return table(
        ["rule", "measure", "plane", "k/n", "rate", "Wilson 95%", "cluster bootstrap 95%"],
        rows,
        path_of("p5_notumor_attention") + " → specificity_by_plane",
    )


def t_high_derived() -> list[str]:
    rows = []
    spec = metrics("p5_notumor_attention")["specificity_by_plane"]["a15"]
    for measure, label in (
        ("no_tumor_specificity", "no-tumor specificity (A15)"),
        ("tumor_sensitivity", "tumor sensitivity (A15)"),
    ):
        for plane, r in spec[measure].items():
            if r["rate"] >= HIGH:
                rows.append(
                    [
                        label,
                        plane,
                        f"{r['k']}/{r['n']}",
                        f"{r['rate']:.4f}",
                        "`reports/metrics/p5_notumor_attention.json`",
                    ]
                )
    for name, g in _agreement_groups():
        for attribute, label in ATTRIBUTES:
            share = g["agreement"][attribute]["share"]
            if share is not None and share["point"] >= HIGH:
                a = g["agreement"][attribute]
                rows.append(
                    [
                        f"location agreement, {label}",
                        name,
                        f"{a['k_agree']}/{a['n']}",
                        f"{share['point']:.4f}",
                        "`reports/metrics/p5_location_agreement.json`",
                    ]
                )
    return table(
        ["value ≥ 0.99", "group", "k/n", "rate", "JSON"], rows, path_of("p5_notumor_attention", "p5_location_agreement")
    )


TABLES: dict[str, Callable[[], list[str]]] = {
    name[2:]: fn for name, fn in globals().items() if name.startswith("t_") and callable(fn)
}
CALLS: dict[str, Callable[..., Any]] = {"concentration_range": concentration_range, "gt_rows": gt_row_total}


def resolve(expr: str) -> str:
    source, _, fmt = expr.strip().partition("|")
    stem, _, path = source.partition(":")
    if stem == "table":
        return "\n".join(TABLES[path]())
    if stem == "call":
        name, *args = path.split("/")
        return str(CALLS[name](*args))
    return FORMATS[fmt](lookup(stem, path))


def render(template: str) -> str:
    return PLACEHOLDER.sub(lambda m: resolve(m.group(1)), template)


def render_documents() -> None:
    for template, document, marker in TARGETS:
        body = render(template.read_text(encoding="utf-8"))
        current = document.read_text(encoding="utf-8") if marker else ""
        document.write_text(merged(current, body, marker), encoding="utf-8")
        print("->", F.rel(document))


def main() -> None:
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    render_documents()


if __name__ == "__main__":
    main()
