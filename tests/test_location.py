"""Location rules (D-015, A18) against synthetic masks with known answers. No dataset file is read."""

from __future__ import annotations

import math

import numpy as np
import pytest

from btmri.location.brain import brain_mask_from_processed
from btmri.location.describe import CAVEAT, describe_location, location_sentence
from btmri.location.selftest import (
    AMID,
    BCX,
    BCY,
    VMID,
    brain,
    brain_image,
    build_cases,
    disc,
    run_case,
    run_other_checks,
    square,
)
from btmri.utils.metrics_io import load_config, repo_path

CFG = load_config(repo_path("configs/location.yaml"))


def d(tumor, plane="axial", **over):
    return describe_location(tumor, brain(), plane, {**CFG, **over})


def test_config_holds_the_preregistered_values():
    assert {
        k: CFG[k] for k in ("midline_band", "vertical_band", "central_cut", "sagittal_anterior_side", "edge_ring")
    } == {
        "midline_band": 0.10,
        "vertical_band": 0.10,
        "central_cut": 0.40,
        "sagittal_anterior_side": None,
        "edge_ring": 0.10,
    }


def test_basic_fields_of_a_square():
    info = d(square(-50, 30, 4.5))  # columns 73..82, rows 153..162
    assert info["bbox"] == [73, 153, 82, 162]
    assert info["centroid"] == [BCX - 50, BCY + 30]
    assert info["brain_centroid"] == [BCX, BCY]
    assert (info["brain_width"], info["brain_height"]) == (200, 180)
    assert info["area_px"] == 100 and info["n_components"] == 1 and info["outside_brain_px"] == 0
    assert info["area_pct_brain"] == pytest.approx(100 * 100 / brain().sum())
    assert info["r_eq"] == pytest.approx(math.sqrt(brain().sum() / math.pi))
    assert info["dx_norm"] == pytest.approx(-50 / 200) and info["dy_norm"] == pytest.approx(30 / 180)
    assert info["centrality_ratio"] == pytest.approx(math.hypot(50, 30) / info["r_eq"])


@pytest.mark.parametrize("plane", ["axial", "coronal"])
@pytest.mark.parametrize("dx,side", [(-50, "image_left"), (50, "image_right"), (0, "midline")])
def test_side(plane, dx, side):
    assert d(disc(dx, 0), plane)["side"] == side


@pytest.mark.parametrize("dx", [-20, 20])
def test_side_band_boundary_is_midline(dx):
    info = d(square(dx, 0, 4.5))
    assert abs(info["dx_norm"]) == CFG["midline_band"] and info["side"] == "midline"
    assert d(square(dx + (1 if dx > 0 else -1), 0, 4.5))["side"] != "midline"


@pytest.mark.parametrize("plane,mid", [("axial", AMID), ("coronal", VMID), ("sagittal", VMID)])
@pytest.mark.parametrize("dy", [-18, 18])
def test_vertical_band_boundary_is_mid(plane, mid, dy):
    info = d(square(0, dy, 4.5), plane)
    assert abs(info["dy_norm"]) == CFG["vertical_band"] and info["vertical"] == mid
    assert d(square(0, dy + (1 if dy > 0 else -1), 4.5), plane)["vertical"] != mid


def test_central_and_peripheral():
    assert d(disc(0, 0))["centrality"] == "central"
    assert d(disc(60, 40))["centrality"] == "peripheral"


def test_central_cut_boundary_is_peripheral():
    ratio = d(square(37, 0, 4.5))["centrality_ratio"]
    assert d(square(37, 0, 4.5), central_cut=ratio)["centrality"] == "peripheral"  # strictly "< cut"
    assert d(square(37, 0, 4.5), central_cut=math.nextafter(ratio, 1))["centrality"] == "central"
    assert d(square(37, 0, 4.5))["centrality"] == "central"
    assert d(square(39, 0, 4.5))["centrality"] == "peripheral"


@pytest.mark.parametrize(
    "plane,dy,expected",
    [
        ("axial", -50, "anterior"),
        ("axial", 50, "posterior"),
        ("axial", 0, AMID),
        ("coronal", -50, "superior"),
        ("coronal", 50, "inferior"),
        ("coronal", 0, VMID),
        ("sagittal", -50, "superior"),
        ("sagittal", 50, "inferior"),
        ("sagittal", 0, VMID),
    ],
)
def test_vertical(plane, dy, expected):
    assert d(disc(0, dy), plane)["vertical"] == expected


@pytest.mark.parametrize(
    "dx,expected",
    [
        (-50, "toward the image left"),
        (50, "toward the image right"),
        (0, "horizontally central"),
        (20, "horizontally central"),
    ],
)
def test_sagittal_image_relative_horizontal(dx, expected):
    info = d(square(dx, 0, 4.5), "sagittal")
    assert info["side"] == "not_applicable" and info["side_text"] == "side: not applicable"
    assert info["horizontal"] == expected and info["sagittal_ap"] == "not_reported"
    assert expected in location_sentence(info)
    assert "anterior" not in location_sentence(info) and "posterior" not in location_sentence(info)


@pytest.mark.parametrize(
    "front,dx,expected",
    [
        ("left", -50, "anterior"),
        ("left", 50, "posterior"),
        ("left", 0, AMID),
        ("right", -50, "posterior"),
        ("right", 50, "anterior"),
        ("right", 0, AMID),
    ],
)
def test_sagittal_with_anterior_side(front, dx, expected):
    info = d(disc(dx, 0), "sagittal", sagittal_anterior_side=front)
    assert info["sagittal_ap"] == expected and info["horizontal"] is None
    assert location_sentence(info).split(";")[0].endswith(expected)


def test_invalid_anterior_side_raises():
    with pytest.raises(ValueError):
        d(disc(0, 0), "sagittal", sagittal_anterior_side="up")


def test_multi_component_uses_the_union_centroid():
    info = d(disc(-50, -30) | disc(30, -30))
    assert info["n_components"] == 2 and info["centroid"] == [BCX - 10, BCY - 30]
    assert info["side"] == "midline"
    assert location_sentence(info).startswith("2 separate regions; position of their combined centre: midline")


def test_diagonal_touch_is_one_component():
    mask = np.zeros((256, 256), bool)
    mask[100, 100] = mask[101, 101] = True  # 8-connectivity
    assert d(mask)["n_components"] == 1


def test_empty_mask():
    info = d(np.zeros((256, 256), bool))
    assert info["empty"] and info["n_components"] == 0 and info["area_px"] == 0
    for key in (
        "bbox",
        "centroid",
        "dx_norm",
        "dy_norm",
        "centrality_ratio",
        "side",
        "side_text",
        "centrality",
        "vertical",
        "horizontal",
        "sagittal_ap",
    ):
        assert info[key] is None
    assert location_sentence(info) == "No tumor region found." + CAVEAT


def test_tumor_partly_outside_the_brain():
    tumor = square(100, 0, 10)
    info = d(tumor)
    assert 0 < info["outside_brain_px"] < info["area_px"]
    assert info["outside_brain_px"] == int((tumor & ~brain()).sum())


@pytest.mark.parametrize("alias,full", [("ax", "axial"), ("co", "coronal"), ("sa", "sagittal")])
def test_plane_aliases(alias, full):
    assert d(disc(30, 30), alias) == d(disc(30, 30), full)


@pytest.mark.parametrize("plane", ["oblique", "AX", "", None])
def test_invalid_plane_raises(plane):
    with pytest.raises(ValueError):
        d(disc(0, 0), plane)


def test_empty_brain_raises():
    with pytest.raises(ValueError):
        describe_location(disc(0, 0), np.zeros((256, 256), bool), "axial", CFG)
    with pytest.raises(ValueError):
        brain_mask_from_processed(np.zeros((256, 256), np.uint8))


@pytest.mark.parametrize("bad", [disc(0, 0).astype(np.uint8), disc(0, 0)[:128]])
def test_wrong_mask_type_or_shape_raises(bad):
    with pytest.raises(ValueError):
        describe_location(bad, brain(), "axial", CFG)


def test_side_text_is_exactly_the_a18_wording():
    assert (
        d(disc(-50, 0))["side_text"]
        == "image left (patient right if the image follows the radiological display convention)"
    )
    assert (
        d(disc(50, 0))["side_text"]
        == "image right (patient left if the image follows the radiological display convention)"
    )
    assert d(disc(0, 0))["side_text"] == "midline"
    assert d(disc(0, 0), "sagittal")["side_text"] == "side: not applicable"


def test_every_sentence_ends_with_the_caveat():
    assert CAVEAT == " (approximate, 2D slice; not anatomical lobe localization)"
    masks = [np.zeros((256, 256), bool), disc(-50, -50), disc(0, 0), disc(50, 50), disc(-50, 0) | disc(50, 0)]
    for plane in ("axial", "coronal", "sagittal"):
        for front in (None, "left", "right"):
            for m in masks:
                assert location_sentence(d(m, plane, sagittal_anterior_side=front)).endswith(CAVEAT)


def test_sentence_text():
    area = 100 * 100 / brain().sum()
    assert location_sentence(d(square(-50, -50, 4.5))) == (
        "Tumor region: image left (patient right if the image follows the radiological display convention), peripheral, "
        f"anterior; about {area:.1f}% of the brain area; 1 region" + CAVEAT
    )


def test_brain_mask_fills_the_hole_and_drops_the_speck():
    img = brain_image()
    assert img[128, 128] == 0 and img[6, 6] > 0
    mask = brain_mask_from_processed(img)
    assert mask.dtype == bool and mask[128, 128] and not mask[6, 6]
    assert np.array_equal(mask, brain())


def test_selftest_cases_all_pass():
    assert all(run_case(c, CFG)["pass"] for c in build_cases())
    assert all(r["pass"] for r in run_other_checks(CFG))


def test_supplementary_sample_is_dev_only_and_disjoint_from_the_primary_one():
    import pandas as pd

    from btmri.location.review import assert_dev_only, sample_supplementary

    meta = pd.DataFrame(
        [
            {
                "basename": f"{p}_{c}_{i:03d}",
                "split": "train",
                "role": "dev",
                "plane_code": p,
                "class_code": c,
                "is_excluded": False,
                "plane_label_noisy": False,
            }
            for p in ("ax", "co", "sa")
            for c in ("gl", "me", "pi", "no")
            for i in range(60)
        ]
    )
    used = set(meta["basename"].iloc[::3])
    sample = sample_supplementary(meta, used, per_class=12, seed=42)
    assert list(sample) == ["coronal", "sagittal"]
    for groups in sample.values():
        assert groups["tumor"]["class_code"].value_counts().to_dict() == {"gl": 12, "me": 12, "pi": 12}
        assert groups["notumor"]["class_code"].tolist() == ["no"] * 36
        for rows in groups.values():
            assert not set(rows["basename"]) & used
            assert_dev_only(rows, internal_test=set())


def test_supplementary_verdict_and_orientation_summary():
    import pytest

    from btmri.location.review import apply_supplementary_verdict, orientation_summary

    primary = {
        "coronal": {
            "tiles": [
                {"tile": i, "class_code": "gl" if i <= 3 else "no", "basename": f"p{i}.jpg"} for i in range(1, 6)
            ],
            "inconsistent_tiles": [4, 5],
        }
    }

    def grid(n):
        return {"n_tiles": n, "tiles": [{"tile": i, "basename": f"s{i}.jpg"} for i in range(1, n + 1)]}

    metrics = {"planes": primary, "supplementary": {"coronal": {"tumor": grid(7), "notumor": grid(4)}}}
    verdict = {
        "reviewer": "r",
        "date": "d",
        "planes": {
            "coronal": {
                "tumor": {
                    "verdict": "s2 blurred",
                    "n_inconsistent": 0,
                    "inconsistent_tiles": [],
                    "n_unjudgeable": 1,
                    "unjudgeable_tiles": [2],
                },
                "notumor": {"verdict": "x", "n_inconsistent": 3, "inconsistent_tiles": [1, 2, 3]},
            }
        },
    }
    out = apply_supplementary_verdict(metrics, verdict)
    s = orientation_summary(out)["planes"]["coronal"]
    assert (s["tumor"]["k"], s["tumor"]["n"], s["tumor"]["n_unjudgeable"]) == (0, 10, 1)
    assert s["tumor"]["wilson95_lo"] == pytest.approx(0.0, abs=1e-12)
    assert s["tumor"]["wilson95_hi"] == pytest.approx(0.27753, abs=1e-4)  # 0/10: z^2 / (n + z^2)
    assert s["tumor"]["if_unjudgeable_counted_inconsistent"]["k"] == 1
    assert (s["notumor"]["k"], s["notumor"]["n"]) == (5, 6)
    assert "n_inconsistent" not in metrics["supplementary"]["coronal"]["tumor"]  # input not mutated
    verdict["planes"]["coronal"]["notumor"]["n_inconsistent"] = 2
    with pytest.raises(ValueError):
        apply_supplementary_verdict(metrics, verdict)
