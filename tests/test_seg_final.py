"""P4.4: BRISC rows against hand-made masks, headline table == JSON, counterfactual definitions, rank picks, test-set log."""

import json

import numpy as np
import pandas as pd
import pytest

from btmri.eval import gate
from btmri.eval import seg_final as F
from btmri.eval import seg_metrics as sm
from btmri.eval.seg_final_figures import pick_by_rank
from btmri.eval.seg_preflight import small_mask_share
from btmri.utils.paths import REPO_ROOT


def _box(n: int, size: int = 32) -> np.ndarray:
    m = np.zeros(size * size, bool)
    m[:n] = True
    return m.reshape(size, size)


def _hand_table() -> pd.DataFrame:
    # gl: IoU 8/10 and 0/100 -> per-image 0.4, pooled 8/110.  me: IoU 5/5 = 1.0.
    cases = [("gl", _box(8), _box(10)), ("gl", _box(0), _box(100)), ("me", _box(5), _box(5))]
    return pd.DataFrame(
        [{"class_code": c, "is_tumor": True, **sm.per_image_record(p, g, True, 1000)} for c, p, g in cases]
    )


def test_brisc_row_is_the_hand_computed_weighted_miou_times_100():
    d = _hand_table()
    fake = {
        "brisc_weighted_miou": sm.weighted_miou(d),
        "ci95": {
            "brisc_weighted_miou": {
                k: {"point": sm.weighted_miou(d)[k], "lo": 0.1, "hi": 0.9}
                for k in ("per_image_weighted_miou", "pooled_pixel_weighted_miou")
            }
        },
    }
    row = F.brisc_row(fake)
    assert row["per_image"]["point"] == pytest.approx(100 * (2 * 0.4 + 1 * 1.0) / 3)
    assert row["pooled_pixel"]["point"] == pytest.approx(100 * (2 * (8 / 110) + 1 * 1.0) / 3)
    assert row["per_image"]["lo"] == pytest.approx(10) and row["weights"] == {"gl": 2, "me": 1, "pi": 0}


def _rec(v: float) -> dict:
    return {"point": v, "lo": v - 0.01, "hi": v + 0.01}


def _summary() -> dict:
    sets = {}
    for i, name in enumerate(F.SETS):
        rows = {}
        for j, row in enumerate(F.ROWS):
            base = 0.70 + 0.05 * i + 0.001 * j
            rows[row] = {
                "min_area": 42 if row == "primary" else 0,
                "n_tumor": 10 + i,
                "n_no_tumor": 5 + j,
                "ci95": {
                    "mean_dice": _rec(base),
                    "median_dice": _rec(base + 0.02),
                    "mean_iou": _rec(base - 0.1),
                    "fp_rate": _rec(0.02 * (i + 1)),
                },
                "no_tumor": {"n_fp": i + j, "n": 5 + j},
                "weighted_miou_x100": {"per_image": _rec(70 + i + j), "pooled_pixel": _rec(80 + i + j)},
            }
        sets[name] = {"set_label": gate.SPLIT_LABELS[name], "rows": rows}
    return {
        "model": {"run_id": F.RUN, "sigmoid_threshold": 0.5},
        "sets": sets,
        "brisc": {"reference": {"model": "U-Net", "weighted_miou": 75.7, "definition": "d", "source": "s"}},
        "annotation_ceiling": {"mean_dice": 0.978, "n_pairs": 29, "source": "x.json"},
    }


def test_headline_table_values_equal_the_json():
    s = json.loads(json.dumps(_summary()))
    table = F.headline_table(s)
    body = [ln for ln in table.splitlines() if ln.startswith("| ") and "| set |" not in ln]
    assert len(body) == len(F.SETS) * len(F.ROWS)
    it = iter(body)
    for name, m in s["sets"].items():
        for row, r in m["rows"].items():
            cells = [c.strip() for c in next(it).strip("|").split("|")]
            assert cells[0] == (m["set_label"] if name == "official" else name) and cells[1].startswith(row)
            assert (
                cells[2] == f"{r['n_tumor']} / {r['n_no_tumor']}"
                and cells[6] == f"{r['no_tumor']['n_fp']}/{r['no_tumor']['n']}"
            )
            for col, rec, digits in (
                (3, r["ci95"]["mean_dice"], 4),
                (4, r["ci95"]["median_dice"], 4),
                (5, r["ci95"]["mean_iou"], 4),
                (7, r["ci95"]["fp_rate"], 4),
                (8, r["weighted_miou_x100"]["per_image"], 2),
                (9, r["weighted_miou_x100"]["pooled_pixel"], 2),
            ):
                assert cells[col] == f"{rec['point']:.{digits}f} [{rec['lo']:.{digits}f}, {rec['hi']:.{digits}f}]"
    assert "leakage-affected" in table


def test_counterfactual_definitions_by_hand():
    rows = []
    # (identity, original area, cf area, original dice, cf dice)
    for i, (same, a, b, d0, d1) in enumerate(
        [(0, 100, 0, 0.8, 0.0), (0, 100, 150, 0.6, 0.5), (0, 0, 0, 0.0, 0.0), (1, 50, 50, 0.9, 0.9)]
    ):
        r = {"is_tumor": True, "class_code": "gl", "split_group": f"g{i}", "cf_identity": float(same)}
        for p in ("", "pp_"):
            r.update(
                {
                    f"{p}pred_area": a,
                    f"{p}dice": d0,
                    f"cf_{p}pred_area": np.nan if same else b,
                    f"cf_{p}dice": np.nan if same else d1,
                }
            )
        rows.append(r)
    out = F.counterfactual_block(pd.DataFrame(rows), "split_group", n_boot=20)
    o = out["primary"]["overall"]
    assert (out["n_tumor"], out["n_identity"], out["n_non_identity"]) == (4, 1, 3)
    assert o["n_became_empty"] == 1 and o["share_became_empty"]["point"] == pytest.approx(1 / 3)
    assert o["share_empty_counterfactual"]["point"] == pytest.approx(2 / 3)
    assert o["mean_area_change_px"]["point"] == pytest.approx((-100 + 50 + 0) / 3)
    assert o["mean_area_change_pct"]["point"] == pytest.approx(100 * (150 - 200) / 200)
    assert o["median_area_change_pct_per_image"]["point"] == pytest.approx((-100 + 50) / 2)
    assert o["delta_mean_dice"]["point"] == pytest.approx((-0.8 - 0.1 + 0) / 3)


def test_derived_binary_counts():
    df = pd.DataFrame({"is_tumor": [True, True, False, False], "pred_area": [5, 0, 3, 0]})
    b = F.derived_binary(df, "")
    assert (b["tp"], b["fn"], b["fp"], b["tn"]) == (1, 1, 1, 1) and b["accuracy"] == 0.5


def test_partner_split_groups_add_up():
    df = pd.DataFrame(
        {
            "image_id": ["a", "b", "c", "d"],
            "is_tumor": [True, True, True, False],
            "class_code": ["gl", "me", "pi", "no"],
            "split_group_all": ["1", "2", "3", "4"],
            **{f"{p}{k}": [0.9, 0.5, 0.7, np.nan] for p in ("", "pp_") for k in ("dice", "iou")},
        }
    )
    out = F.partner_split(df, pd.Series({"a": "in_model_training_rows"}), n_boot=20)
    assert out["groups"]["in_model_training_rows"]["n"] == 1 and out["groups"]["no_partner"]["n_tumor"] == 2
    assert out["comparison"]["primary"]["difference"] == pytest.approx(0.9 - 0.6)


def test_pick_by_rank_takes_best_median_worst_with_id_ties():
    df = pd.DataFrame(
        {
            "image_id": ["e", "d", "c", "b", "a"],
            "is_tumor": True,
            "class_code": "gl",
            "pp_dice": [0.9, 0.5, 0.7, 0.0, 0.0],
        }
    )
    assert pick_by_rank(df)["gl"] == {"best": "e", "median": "d", "worst": "a"}


def test_small_mask_share():
    s = small_mask_share(np.array([6, 13, 41, 42, 1000]))
    assert (
        s["min_area_px"] == 6
        and s["below_13px"]["n"] == 1
        and s["below_27px"]["n"] == 2
        and s["below_42px"]["share"] == 0.6
    )


def test_one_test_log_row_per_set_for_the_final_unet():
    """At most one row per set ever; exactly one once the P4.4 summary exists."""
    pairs = gate.logged_pairs(REPO_ROOT / "docs" / "03_EXPERIMENTS.md")
    done = (REPO_ROOT / "reports" / "metrics" / "p4_seg_metrics.json").is_file()
    for split in F.SETS:
        n = pairs.count((F.RUN, split))
        assert n == 1 if done else n <= 1, f"{F.RUN} {split}: {n} rows"
