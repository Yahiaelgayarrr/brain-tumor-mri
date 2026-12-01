"""Grad-CAM scoring and no-tumor regions on hand-made 32x32 cases. No project data, no model."""

import math
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from btmri.xai import evaluate as ev
from btmri.xai import figures
from btmri.xai import notumor as nt


def _mask(y0, y1, x0, x1, size=32):
    m = np.zeros((size, size), bool)
    m[y0:y1, x0:x1] = True
    return m


def _peak(x, y, size=32):
    up = np.zeros((size, size), np.float32)
    up[y, x] = 1.0
    return up


def _square_head():
    """Head = a 16x16 square (pixels 8..23): area 256, mean coordinate 15.5, rounded to pixel 16."""
    return ev.head_geometry(_mask(8, 24, 8, 24).astype(np.uint8) * 100)


# ------------------------------------------------------------------ pointing game and energy
def test_strict_hit_tolerance_hit_and_miss():
    gt = _mask(4, 6, 0, 2)  # x 0..1, y 4..5
    d = ev.mask_distance(gt)
    hit = ev.score_map(_peak(1, 4), gt, d, 15)
    assert (hit["pointing_strict"], hit["pointing_15px"], hit["energy"], hit["x"], hit["y"]) == (1.0, 1.0, 1.0, 1, 4)
    near = ev.score_map(_peak(16, 4), gt, d, 15)  # exactly 15 px right of x = 1
    assert (near["pointing_strict"], near["pointing_15px"], near["energy"]) == (0.0, 1.0, 0.0)
    far = ev.score_map(_peak(17, 4), gt, d, 15)  # 16 px
    assert (far["pointing_strict"], far["pointing_15px"]) == (0.0, 0.0)


def test_all_zero_map_is_a_miss_with_zero_energy_even_if_the_mask_covers_the_first_pixel():
    gt = _mask(0, 4, 0, 4)
    s = ev.score_map(np.zeros((32, 32), np.float32), gt, ev.mask_distance(gt), 15)
    assert (s["pointing_strict"], s["pointing_15px"], s["energy"], s["all_zero"], s["tied_max"]) == (
        0.0,
        0.0,
        0.0,
        True,
        False,
    )


def test_energy_is_the_fraction_of_map_mass_and_ties_take_the_first_in_row_major_order():
    gt = _mask(10, 11, 10, 12)  # pixels (10,10) and (11,10)
    up = np.zeros((32, 32), np.float32)
    up[10, 10], up[10, 11], up[3, 30], up[20, 2] = 1.0, 0.5, 1.0, 0.5
    s = ev.score_map(up, gt, ev.mask_distance(gt), 15)
    assert s["energy"] == pytest.approx(1.5 / 3.0)
    assert s["tied_max"] and (s["x"], s["y"]) == (30, 3) and s["pointing_strict"] == 0.0


# ------------------------------------------------------------------ baselines
def test_head_geometry_by_hand():
    head = _square_head()
    assert (
        head["area"] == 256
        and head["centre_xy"] == (16, 16)
        and head["r_eq"] == pytest.approx(math.sqrt(256 / math.pi))
    )


def test_centre_point_and_uniform_baselines_by_hand():
    head, gt = _square_head(), _mask(8, 12, 8, 12)  # 16 px in the head's top-left corner
    b = ev.baseline_scores(gt, ev.mask_distance(gt), head, [0.5], tolerance_px=1)
    # centre (16,16) is outside the mask, sqrt(50) = 7.07 px from pixel (11,11)
    assert b["centre_point"] == {"pointing_strict": 0.0, "pointing_15px": 0.0}
    # dilation by 1 px inside the head adds one column (4 px) and one row (4 px): 24 px
    assert b["uniform_brain"] == pytest.approx(
        {"pointing_strict": 16 / 256, "pointing_15px": 24 / 256, "energy": 16 / 256}
    )
    assert ev.baseline_scores(gt, ev.mask_distance(gt), head, [0.5], 15)["centre_point"]["pointing_15px"] == 1.0
    assert b["gaussian_0.5r"]["pointing_strict"] == b["centre_point"]["pointing_strict"]
    sigma = 0.5 * head["r_eq"]
    inside = sum(
        math.exp(-((x - 16) ** 2 + (y - 16) ** 2) / (2 * sigma**2)) for x in range(8, 12) for y in range(8, 12)
    )
    total = sum(math.exp(-((x - 16) ** 2 + (y - 16) ** 2) / (2 * sigma**2)) for x in range(8, 24) for y in range(8, 24))
    assert b["gaussian_0.5r"]["energy"] == pytest.approx(inside / total)


def test_gaussian_on_a_three_pixel_brain_by_hand():
    brain = _mask(10, 11, 10, 13)  # x 10, 11, 12; centre 11; sigma 1
    g = ev.gaussian_map(brain, (11, 10), 1.0)
    side = math.exp(-0.5)
    assert g.sum() == pytest.approx(1 + 2 * side) and g[10, 12] / g.sum() == pytest.approx(side / (1 + 2 * side))
    assert not g[~brain].any()


# ------------------------------------------------------------------ paired differences, summaries, flags
def test_paired_difference_is_cam_minus_baseline():
    cam = pd.DataFrame({"pointing_strict": [1.0, 0.0], "pointing_15px": [1.0, 1.0], "energy": [0.6, 0.1]})
    base = {
        "centre_point": {"pointing_strict": 0.0, "pointing_15px": 1.0},
        "uniform_brain": {"pointing_strict": 0.2, "pointing_15px": 0.4, "energy": 0.2},
    }
    t = ev.paired_columns(cam, [base, base])
    assert t["diff__uniform_brain__energy"].tolist() == pytest.approx([0.4, -0.1])  # positive = CAM better
    assert t["diff__centre_point__pointing_strict"].tolist() == [1.0, 0.0]
    assert t["ratio_energy_vs_uniform"].tolist() == pytest.approx([3.0, 0.5])
    assert "diff__centre_point__energy" not in t.columns


def _table(cam_energy, uniform_energy, n=40):
    cam = pd.DataFrame({"pointing_strict": np.ones(n), "pointing_15px": np.ones(n), "energy": np.full(n, cam_energy)})
    base = [
        {
            "centre_point": {"pointing_strict": 0.0, "pointing_15px": 0.0},
            "gaussian_0.5r": {"pointing_strict": 0.0, "pointing_15px": 0.0, "energy": 0.1},
            "uniform_brain": {
                "pointing_strict": uniform_energy,
                "pointing_15px": uniform_energy,
                "energy": uniform_energy,
            },
        }
    ] * n
    t = ev.paired_columns(cam, base)
    t["all_zero"], t["tied_max"], t["split_group"] = False, False, [f"g{i // 2}" for i in range(n)]
    return t


def test_group_summary_numbers_and_the_uniform_flag():
    block = ev.group_summary(_table(0.5, 0.1), n_boot=50, seed=42)
    assert (
        block["n"] == 40
        and block["n_clusters"] == 20
        and not block["small_n"]
        and block["n_hits"]["pointing_strict"] == 40
    )
    assert block["cam"]["energy"]["point"] == pytest.approx(0.5)
    assert block["baselines"]["gaussian_0.5r"]["energy"]["point"] == pytest.approx(0.1)
    diff = block["paired_difference_cam_minus"]["uniform_brain"]["energy"]
    assert diff["point"] == pytest.approx(0.4) and diff["lo"] == pytest.approx(0.4)
    assert block["median_ratio_cam_energy_over_uniform"]["point"] == pytest.approx(5.0)
    assert not ev.uniform_flag({"overall": block})["raised"]
    worse = ev.group_summary(_table(0.05, 0.1), n_boot=50, seed=42)
    assert ev.uniform_flag({"overall": worse})["raised"]
    assert ev.group_summary(_table(0.5, 0.1).iloc[:0], 50, 42)["n"] == 0


def _integrity(differ):
    return {
        "run_id": "R",
        "metrics": {
            "n": 2,
            "checkpoint_sha256": "sha",
            "library_version": "1",
            "library_equality": {"max_abs_diff": 0.0},
            "bf16_vs_saved_decision": {"n_differ": differ},
            "fp32_vs_saved_decision": {"n_differ": 3},
        },
    }


def test_scoring_is_refused_when_bf16_decisions_differ_or_the_files_disagree():
    npz = {"basenames": np.array(["a", "b"]), "model_sha256": np.array("sha"), "library_version": np.array("1")}
    assert ev.check_integrity(npz, _integrity(0), 2)["bf16_decisions_differ_from_saved"] == 0
    with pytest.raises(RuntimeError, match="before scoring"):
        ev.check_integrity(npz, _integrity(1), 2)
    with pytest.raises(RuntimeError, match="expected"):
        ev.check_integrity(npz, _integrity(0), 3)
    with pytest.raises(RuntimeError, match="disagree"):
        ev.check_integrity({**npz, "model_sha256": np.array("other")}, _integrity(0), 2)


def test_primary_row_is_layer4_bf16():
    assert (
        ev.PRIMARY == "layer4_bf16" and next(iter(ev.ROWS)) == ev.PRIMARY and ev.ROWS[ev.PRIMARY] == "layer4_low_bf16"
    )


def test_scoring_modules_import_no_model():
    code = (
        "import sys, btmri.xai.evaluate, btmri.xai.notumor, btmri.xai.figures\n"
        "bad = ['btmri.models', 'btmri.xai.model_io', 'btmri.xai.run', 'btmri.eval.runner', 'btmri.train.engine', 'timm',"
        " 'segmentation_models_pytorch']\n"
        "found = [m for m in bad if m in sys.modules]\n"
        "assert not found, found\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_no_model_guard_refuses_module_construction():
    from torch import nn

    with ev.no_model(), pytest.raises(AssertionError, match="model construction"):
        nn.Linear(2, 2)
    nn.Linear(2, 2)


# ------------------------------------------------------------------ regions of a no-tumor image
def test_ring_width_and_region_partition():
    head = _square_head()["brain"]
    parts = nt.regions(head, width_px=3)  # distances 1 and 2 are < 3: a 2-px ring
    assert parts["head_edge_ring"].sum() == 256 - 12 * 12 and parts["head_interior"].sum() == 12 * 12
    assert parts["zeroed_background"].sum() == 32 * 32 - 256
    assert (sum(p.astype(int) for p in parts.values()) == 1).all()
    full = nt.regions(np.ones((32, 32), bool), width_px=2)  # the image border counts as the head boundary
    assert full["head_edge_ring"].sum() == 32 * 32 - 30 * 30


def test_region_shares_sum_to_one_for_energy_and_area():
    parts = nt.regions(_square_head()["brain"], width_px=3)
    up = np.zeros((32, 32), np.float32)
    up[16, 16], up[8, 8], up[0, 0] = 2.0, 1.0, 1.0  # interior, ring, background
    s = nt.region_shares(up, parts)
    assert [s[f"energy__{r}"] for r in nt.REGIONS] == pytest.approx([0.5, 0.25, 0.25])
    assert sum(s[f"energy__{r}"] for r in nt.REGIONS) == pytest.approx(1) and sum(
        s[f"area__{r}"] for r in nt.REGIONS
    ) == pytest.approx(1)
    assert s["energy__edge_plus_background"] == pytest.approx(0.5) and s["area__edge_plus_background"] == pytest.approx(
        880 / 1024
    )
    assert math.isnan(nt.region_shares(np.zeros((32, 32)), parts)["energy__head_interior"])


def test_difference_and_notumor_flag():
    def frame(share, group):
        return pd.DataFrame(
            {
                "energy__edge_plus_background": [share] * 4,
                "area__edge_plus_background": [0.5] * 4,
                "all_zero": [False] * 4,
                "split_group": [f"{group}{i}" for i in range(4)],
            }
        )

    d = nt.difference(frame(0.7, "n"), frame(0.2, "t"), 50, 42)
    assert d["energy_share"]["point"] == pytest.approx(0.5) and d["area_share"]["point"] == pytest.approx(0.0)
    primary = {
        "no_tumor": {
            "energy_share": {"edge_plus_background": {"point": 0.51}},
            "area_share": {"edge_plus_background": {}},
        }
    }
    assert nt.attention_flag(primary, 0.5)["raised"]
    primary["no_tumor"]["energy_share"]["edge_plus_background"]["point"] = 0.5
    assert not nt.attention_flag(primary, 0.5)["raised"]


def test_specificity_by_plane_by_hand():
    pred = pd.DataFrame(
        {
            "true_label": ["no", "no", "no", "gl"],
            "pred_threshold": ["no", "gl", "no", "gl"],
            "pred_argmax": ["no", "no", "no", "no"],
            "plane_code": ["ax", "ax", "co", "sa"],
            "split_group": ["a", "b", "c", "d"],
        }
    )
    out = nt.specificity_by_plane(pred, 50, 42)
    spec = out["a15"]["no_tumor_specificity"]
    assert (spec["overall"]["k"], spec["overall"]["n"], spec["axial"]["k"], spec["axial"]["n"]) == (2, 3, 1, 2)
    assert spec["sagittal"] == {"k": 0, "n": 0}
    assert 0 < spec["axial"]["wilson95_lo"] < 0.5 < spec["axial"]["wilson95_hi"] < 1
    assert (
        out["a15"]["tumor_sensitivity"]["sagittal"]["rate"] == 1.0
        and out["argmax"]["tumor_sensitivity"]["overall"]["k"] == 0
    )


def test_figure_sampling_is_seeded_and_keeps_all_when_few():
    names = [f"n{i}" for i in range(10)]
    assert figures.pick(["b", "a"], 4, np.random.default_rng(42)) == ["a", "b"]
    first = figures.pick(names, 3, np.random.default_rng(42))
    assert len(set(first)) == 3 and first == figures.pick(names[::-1], 3, np.random.default_rng(42))
