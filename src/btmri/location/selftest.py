"""Synthetic known-answer cases for the location rules -> JSON + one figure (run P5-LOC-001). No dataset image is read.

``python -m btmri.location.selftest [--config configs/location.yaml]``
"""

from __future__ import annotations

import argparse
import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from btmri.location.brain import brain_mask_from_processed
from btmri.location.describe import CAVEAT, describe_location, location_sentence
from btmri.utils.metrics_io import load_config, repo_path, write_metrics_json
from btmri.utils.paths import FIGURES, METRICS

# Synthetic brain: ellipse centred between pixels, so its centroid is exactly (127.5, 127.5), width 200, height 180.
BCX, BCY, SEMI_X, SEMI_Y = 127.5, 127.5, 100.0, 90.0
VMID = "mid (neither clearly superior nor inferior)"
AMID = "mid (neither clearly anterior nor posterior)"


def _grid() -> tuple[np.ndarray, np.ndarray]:
    return tuple(np.mgrid[0:256, 0:256].astype(float))


def brain() -> np.ndarray:
    y, x = _grid()
    return ((x - BCX) / SEMI_X) ** 2 + ((y - BCY) / SEMI_Y) ** 2 <= 1.0


def square(dx: float, dy: float, half: float = 5.0) -> np.ndarray:
    """Square tumor of even side whose centroid is exactly (BCX+dx, BCY+dy) for whole-number dx, dy."""
    y, x = _grid()
    return (np.abs(x - (BCX + dx)) <= half) & (np.abs(y - (BCY + dy)) <= half)


def disc(dx: float, dy: float, r: float = 8.0) -> np.ndarray:
    y, x = _grid()
    return (x - BCX - dx) ** 2 + (y - BCY - dy) ** 2 <= r * r


def brain_image() -> np.ndarray:
    """Synthetic processed image: bright ellipse with a zero hole inside and a detached speck outside."""
    img = np.where(brain(), 100, 0).astype(np.uint8)
    img[disc(0, 0, 10)] = 0
    img[5:9, 5:9] = 200
    return img


def build_cases() -> list[dict]:
    """Each case: inputs + the hand-derived expected fields.

    Boundary offsets: 0.10 * width 200 = 20 px, 0.10 * height 180 = 18 px. r_eq = sqrt(100*90) ≈ 94.9, so cut 0.4 ≈ 38 px.
    """

    def c(name, plane, tumor, expected, **cfg_over):
        return {
            "name": name,
            "plane": plane,
            "tumor": tumor,
            "brain": brain(),
            "cfg_over": cfg_over,
            "expected": expected,
        }

    two = disc(-50, -30) | disc(30, -30)
    outside = square(100, 0, 10)
    return [
        c("image_left", "axial", disc(-50, 0), {"side": "image_left", "centrality": "peripheral", "vertical": AMID}),
        c("image_right", "axial", disc(50, 0), {"side": "image_right", "vertical": AMID}),
        c("midline_central", "axial", disc(0, 0), {"side": "midline", "centrality": "central", "vertical": AMID}),
        c("side_band_boundary", "axial", square(-20, 0, 4.5), {"side": "midline", "dx_norm": -0.1}),
        c("side_just_outside", "axial", square(-21, 0, 4.5), {"side": "image_left"}),
        c("vertical_band_boundary", "axial", square(0, 18, 4.5), {"vertical": AMID, "dy_norm": 0.1}),
        c("central_inside_cut", "axial", square(37, 0, 4.5), {"centrality": "central"}),
        c("peripheral_outside_cut", "axial", square(39, 0, 4.5), {"centrality": "peripheral"}),
        c("axial_anterior", "ax", disc(0, -50), {"plane": "axial", "vertical": "anterior", "side": "midline"}),
        c("axial_posterior", "axial", disc(0, 50), {"vertical": "posterior"}),
        c("coronal_superior", "coronal", disc(-40, -50), {"vertical": "superior", "side": "image_left"}),
        c("coronal_inferior", "co", disc(40, 50), {"plane": "coronal", "vertical": "inferior", "side": "image_right"}),
        c("coronal_mid", "coronal", disc(0, 0), {"vertical": VMID}),
        c(
            "sagittal_superior_left",
            "sagittal",
            disc(-50, -50),
            {
                "side": "not_applicable",
                "vertical": "superior",
                "horizontal": "toward the image left",
                "sagittal_ap": "not_reported",
            },
        ),
        c(
            "sagittal_inferior_right",
            "sa",
            disc(50, 50),
            {
                "plane": "sagittal",
                "vertical": "inferior",
                "horizontal": "toward the image right",
                "sagittal_ap": "not_reported",
            },
        ),
        c(
            "sagittal_central",
            "sagittal",
            disc(0, 0),
            {"side": "not_applicable", "vertical": VMID, "horizontal": "horizontally central"},
        ),
        c(
            "sagittal_front_left",
            "sagittal",
            disc(-50, 0),
            {"sagittal_ap": "anterior", "horizontal": None},
            sagittal_anterior_side="left",
        ),
        c(
            "sagittal_front_right",
            "sagittal",
            disc(-50, 0),
            {"sagittal_ap": "posterior", "horizontal": None},
            sagittal_anterior_side="right",
        ),
        c("sagittal_ap_mid", "sagittal", disc(0, 0), {"sagittal_ap": AMID}, sagittal_anterior_side="left"),
        c(
            "two_components",
            "axial",
            two,
            {"n_components": 2, "centroid": [BCX - 10, BCY - 30], "side": "midline", "vertical": "anterior"},
        ),
        c(
            "empty_mask",
            "axial",
            np.zeros((256, 256), bool),
            {"empty": True, "n_components": 0, "centroid": None, "bbox": None, "side": None},
        ),
        c(
            "partly_outside_brain",
            "axial",
            outside,
            {"outside_brain_px": int((outside & ~brain()).sum()), "side": "image_right"},
        ),
    ]


def _matches(expected, got) -> bool:
    if isinstance(expected, float):
        return got is not None and math.isclose(expected, got, abs_tol=1e-12)
    if isinstance(expected, list):
        return got is not None and len(expected) == len(got) and all(_matches(e, g) for e, g in zip(expected, got))
    return expected == got


def run_case(case: dict, cfg: dict) -> dict:
    """Describe one case and compare the expected fields; the sentence must also end with the caveat."""
    info = describe_location(case["tumor"], case["brain"], case["plane"], {**cfg, **case["cfg_over"]})
    sentence = location_sentence(info)
    got = {k: info[k] for k in case["expected"]}
    ok = all(_matches(v, got[k]) for k, v in case["expected"].items()) and sentence.endswith(CAVEAT)
    return {
        "name": case["name"],
        "plane": case["plane"],
        "config_override": case["cfg_over"],
        "expected": case["expected"],
        "got": got,
        "sentence": sentence,
        "pass": bool(ok),
        "info": info,
    }


def run_other_checks(cfg: dict) -> list[dict]:
    """Error branches and the brain-mask extraction (no tumor geometry to draw)."""
    out = []
    empty = np.zeros((256, 256), bool)
    for name, plane, call in (
        ("invalid_plane", "oblique", lambda: describe_location(disc(0, 0), brain(), "oblique", cfg)),
        ("empty_brain_mask", "axial", lambda: describe_location(disc(0, 0), empty, "axial", cfg)),
        ("empty_brain_image", "-", lambda: brain_mask_from_processed(np.zeros((256, 256), np.uint8))),
    ):
        try:
            call()
            got = "no error"
        except ValueError:
            got = "ValueError"
        out.append({"name": name, "plane": plane, "expected": "ValueError", "got": got, "pass": got == "ValueError"})
    mask = brain_mask_from_processed(brain_image())
    got = {
        "hole_filled": bool(mask[128, 128]),
        "speck_dropped": not bool(mask[6, 6]),
        "equals_ellipse": bool(np.array_equal(mask, brain())),
    }
    expected = {"hole_filled": True, "speck_dropped": True, "equals_ellipse": True}
    out.append(
        {"name": "brain_mask_hole_and_speck", "plane": "-", "expected": expected, "got": got, "pass": got == expected}
    )
    return out


def _label(value) -> str:
    return (
        AMID_SHORT.get(value, value)
        if isinstance(value, str)
        else ("%.2f" % value if isinstance(value, float) else str(value))
    )


AMID_SHORT = {
    AMID: "mid",
    VMID: "mid",
    "toward the image left": "toward left",
    "toward the image right": "toward right",
    "horizontally central": "h-central",
    "not_applicable": "n/a",
    "not_reported": "not rep.",
}


def draw(cases: list[dict], results: list[dict], others: list[dict], cfg: dict, path) -> None:
    """One tile per case so a reader can check each expected answer by eye (Okabe-Ito colours)."""
    ncol = 5
    n = len(results) + len(others)
    nrow = math.ceil(n / ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.4 * ncol, 4.7 * nrow), layout="constrained")
    for ax in axes.flat:
        ax.axis("off")
    theta = np.linspace(0, 2 * math.pi, 200)
    for ax, case, res in zip(axes.flat, cases, results):
        info = res["info"]
        ax.imshow(np.zeros((256, 256)), cmap="gray", vmin=0, vmax=1)
        ax.contour(case["brain"].astype(float), levels=[0.5], colors="white", linewidths=1.2)
        bcx, bcy = info["brain_centroid"]
        if case["tumor"].any():
            ax.imshow(np.ma.masked_where(~case["tumor"], case["tumor"].astype(float)), cmap="autumn", vmin=0, vmax=2)
            ax.plot(*info["centroid"], "x", color="#0072B2", ms=9, mew=2.5)
        for s in (-1, 1):
            ax.axvline(bcx + s * cfg["midline_band"] * info["brain_width"], color="#56B4E9", ls="--", lw=1)
            ax.axhline(bcy + s * cfg["vertical_band"] * info["brain_height"], color="#009E73", ls=":", lw=1.2)
        radius = cfg["central_cut"] * info["r_eq"]
        ax.plot(bcx + radius * np.cos(theta), bcy + radius * np.sin(theta), color="#CC79A7", lw=1.2)
        lines = [f"{'PASS' if res['pass'] else 'FAIL'}  {res['name']} [{case['plane']}]"]
        for k, v in res["expected"].items():
            if k == "centroid" and v is not None:
                v, g = "(%.1f, %.1f)" % tuple(v), "(%.1f, %.1f)" % tuple(res["got"][k])
            else:
                v, g = _label(v), _label(res["got"][k])
            lines.append(f"{k}: {v} / {g}")
        ax.set_title("\n".join(lines), fontsize=8)
        ax.set_xlim(-0.5, 255.5)
        ax.set_ylim(255.5, -0.5)
    for ax, res in zip(list(axes.flat)[len(results) :], others):
        exp = (
            res["expected"]
            if isinstance(res["expected"], str)
            else "\n".join(f"{k}={v}" for k, v in res["expected"].items())
        )
        got = res["got"] if isinstance(res["got"], str) else "\n".join(f"{k}={v}" for k, v in res["got"].items())
        ax.text(
            0.5,
            0.5,
            f"{'PASS' if res['pass'] else 'FAIL'}  {res['name']}\n\nexpected:\n{exp}\n\ngot:\n{got}",
            ha="center",
            va="center",
            fontsize=9,
            transform=ax.transAxes,
        )
    handles = [
        Line2D([], [], color="black", lw=1.2, label="brain outline (white)"),
        Line2D([], [], color="#E69F00", marker="s", ls="", label="tumor"),
        Line2D([], [], color="#0072B2", marker="x", ls="", label="tumor centroid"),
        Line2D([], [], color="#56B4E9", ls="--", label=f"midline band ±{cfg['midline_band']:.2f} of width"),
        Line2D([], [], color="#009E73", ls=":", label=f"vertical band ±{cfg['vertical_band']:.2f} of height"),
        Line2D([], [], color="#CC79A7", label=f"central circle {cfg['central_cut']:.2f} × r_eq"),
    ]
    fig.suptitle(
        "Location rules on synthetic masks: expected / got (axes in pixels of a 256×256 slice, row 0 = top)",
        fontsize=14,
    )
    fig.legend(handles=handles, loc="outside lower center", ncol=3, fontsize=10)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/location.yaml")
    cfg = load_config(repo_path(ap.parse_args().config))
    cases = build_cases()
    results = [run_case(c, cfg) for c in cases]
    others = run_other_checks(cfg)
    rows = [{k: v for k, v in r.items() if k != "info"} for r in results] + others
    n_pass = sum(r["pass"] for r in rows)
    fig_path = FIGURES / "p5_location_tests.png"
    draw(cases, results, others, cfg, fig_path)
    out = METRICS / "p5_location_tests.json"
    write_metrics_json(
        out,
        run_id="P5-LOC-001",
        phase=5,
        task="LOC",
        cfg=cfg,
        split="synthetic",
        metrics={"cases": rows, "n_cases": len(rows), "n_pass": n_pass, "n_fail": len(rows) - n_pass},
        artifacts=[str(out.relative_to(repo_path("."))), str(fig_path.relative_to(repo_path(".")))],
    )
    print(f"{n_pass}/{len(rows)} synthetic cases pass -> {out.name}, {fig_path.name}")
    if n_pass != len(rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
