"""P4.5: pipeline gate on synthetic rows, the 1:1 join (979 on the saved files), losses, standardization, graph paths."""

import numpy as np
import pandas as pd
import pytest

from btmri.eval import pipeline as P
from btmri.eval import seg_exploratory as X


def _joined() -> pd.DataFrame:
    # (image, class, decision, U-Net area, U-Net Dice)
    cases = [
        ("t_hit", "gl", "gl", 100, 0.8),
        ("t_missed", "me", "no", 100, 0.9),
        ("n_gate_empty", "no", "pi", 0, np.nan),
        ("n_gate_mask", "no", "pi", 60, np.nan),
        ("n_closed_mask", "no", "no", 60, np.nan),
        ("t_wrong_type", "pi", "gl", 50, 0.7),
    ]
    return pd.DataFrame(
        [
            {
                "image_id": i,
                "class_code": c,
                "plane": "ax",
                "is_tumor": c != "no",
                "split_group": i,
                "pred": d,
                "pp_pred_area": a,
                "pp_dice": v,
                "pp_iou": v,
            }
            for i, c, d, a, v in cases
        ]
    )


def _gated() -> pd.DataFrame:
    return P.apply_gate(_joined(), "pred", "pp_").rename(index=dict(enumerate(_joined()["image_id"])))


def test_classifier_says_no_gives_empty_mask_and_dice_zero():
    r = _gated().loc["t_missed"]
    assert (r["pred_area"], r["dice"], r["iou"], r["unet_dice"]) == (0, 0.0, 0.0, 0.9)


def test_false_mask_needs_both_stages():
    d = _gated()
    assert not d.at["n_gate_empty", "false_mask"]  # classifier yes, U-Net mask empty
    assert d.at["n_gate_mask", "false_mask"]  # classifier yes, U-Net mask non-empty
    assert not d.at["n_closed_mask", "false_mask"]  # U-Net draws, the gate is closed
    block = P.no_tumor_block(d[~d["is_tumor"]], n_boot=20)
    assert block["k_false_mask"] == 1 and block["n"] == 3
    assert block["breakdown"] == {
        "classifier_fp": 2,
        "unet_fp": 2,
        "both": 1,
        "classifier_only_unet_empty": 1,
        "unet_only_gate_closed": 1,
    }


def test_tumor_numbers_match_hand_computation():
    d = _gated()
    s = P.tumor_stats(d[d["is_tumor"]])
    assert s["mean_dice"] == pytest.approx((0.8 + 0.0 + 0.7) / 3)
    assert s["unet_mean_dice"] == pytest.approx(0.8)
    assert s["useful_0.5"] == pytest.approx(2 / 3) and s["unet_useful_0.9"] == pytest.approx(1 / 3)
    assert s["fully_correct"] == pytest.approx(1 / 3)  # t_wrong_type has Dice 0.7 but the wrong type
    lost = P.lost_images(d)
    assert lost["by_cause"] == {"classifier_miss": 1} and lost["images"][0]["image_id"] == "t_missed"


def test_loss_causes():
    assert P.loss_cause(False, 10, 0.9) == "classifier_miss"
    assert P.loss_cause(True, 0, 0.0) == "unet_empty_mask"
    assert P.loss_cause(True, 10, 0.0) == "unet_no_overlap"
    assert P.loss_cause(True, 10, 0.4) == "unet_low_overlap"


def _two_files() -> tuple[pd.DataFrame, pd.DataFrame]:
    cls = pd.DataFrame(
        {
            "image_id": ["a", "b"],
            "true_label": ["gl", "no"],
            "true_idx": [0, 3],
            "pred_argmax": ["gl", "no"],
            "pred_threshold": ["gl", "no"],
            "pred_t_rule": ["gl", "no"],
            "split_group": ["g1", "g2"],
        }
    )
    seg = pd.DataFrame(
        {"image_id": ["b", "a"], "class_code": ["no", "gl"], "is_tumor": [False, True], "split_group": ["g2", "g1"]}
    )
    return cls, seg


def test_join_is_one_to_one_and_stops_on_mismatch():
    cls, seg = _two_files()
    assert len(P.join_predictions(cls, seg)) == 2
    with pytest.raises(ValueError):
        P.join_predictions(cls, seg.iloc[:1])
    with pytest.raises(ValueError):
        P.join_predictions(cls, pd.concat([seg, seg.iloc[:1]]))
    with pytest.raises(ValueError):
        P.join_predictions(cls, seg.assign(class_code=["no", "me"]))


def test_saved_internal_test_files_join_979_to_979():
    cls = P.PREDICTIONS / f"{P.CLS_RUN}_internal_test.parquet"
    seg = P.PREDICTIONS / f"{P.SEG_RUN}_internal_test_seg.parquet"
    if not (cls.is_file() and seg.is_file()):
        pytest.skip("saved predictions not present")
    j = P.join_predictions(pd.read_parquet(cls), pd.read_parquet(seg), P.EXPECTED_N)
    assert len(j) == 979 and int(j["is_tumor"].sum()) == 779


def test_append_section_is_idempotent(tmp_path):
    table = tmp_path / "t.md"
    table.write_text("# head\n\nrow\n", encoding="utf-8")
    for _ in range(2):
        P.append_section(table, f"{P.SECTION} x\n\nbody\n")
    assert table.read_text() == f"# head\n\nrow\n\n{P.SECTION} x\n\nbody\n"


def test_standardization_separates_mix_from_within_class():
    ref = pd.DataFrame({"class_code": ["gl", "me", "pi", "pi"], "d": [0.6, 0.8, 1.0, 1.0]})
    same_scores_other_mix = pd.DataFrame({"class_code": ["gl", "gl", "me", "pi"], "d": [0.6, 0.6, 0.8, 1.0]})
    out = X.decompose(same_scores_other_mix, ref, "d")
    assert out["decomposition"]["within_class"] == pytest.approx(0.0)
    assert out["decomposition"]["class_mix"] == pytest.approx(out["gap_vs_internal"])
    lower = ref.assign(d=ref["d"] - 0.1)
    out = X.decompose(lower, ref, "d")
    assert out["decomposition"]["class_mix"] == pytest.approx(0.0) and out["decomposition"][
        "within_class"
    ] == pytest.approx(-0.1)


def test_shortest_path_through_a_bridge():
    adj, kinds = X.adjacency({"exact": (np.array([0, 1]), np.array([1, 2]))})
    assert X.shortest_path(adj, 0, {2}) == [0, 1, 2]
    assert X.shortest_path({0: set()}, 0, {2}) is None
    assert kinds[(0, 1)] == ["exact"]


def test_partner_by_class_reweights_to_group_e_mix():
    rows = [
        ("a1", "gl", 0.2),
        ("a2", "me", 0.8),
        ("a3", "me", 0.6),
        ("a4", "pi", 0.5),
        ("e1", "gl", 0.4),
        ("e2", "gl", 0.6),
        ("e3", "me", 0.9),
        ("e4", "pi", 0.7),
    ]
    rows += [
        ("b1", "gl", 0.1),
        ("b2", "me", 0.2),
        ("b3", "pi", 0.3),
        ("c1", "gl", 0.1),
        ("c2", "me", 0.2),
        ("c3", "pi", 0.3),
    ]
    df = pd.DataFrame(rows, columns=["image_id", "class_code", "pp_dice"])
    df["is_tumor"], df["split_group_all"] = True, df["image_id"]
    names = {"a": "in_model_training_rows", "b": "else_in_fold0_val", "c": "else_in_internal_test"}
    places = pd.Series({i: names[i[0]] for i in df["image_id"] if i[0] in names})
    out = X.partner_by_class_table(df, places, n_boot=20)
    a, e = out["groups"]["in_model_training_rows"], out["groups"][X.p3.NO_PARTNER]
    assert out["reference_mix"]["n_per_class"] == {"gl": 2, "me": 1, "pi": 1}
    assert a["per_class"]["me"]["n"] == 2 and a["per_class"]["me"]["mean_dice"]["point"] == pytest.approx(0.7)
    assert a["mean_dice_at_group_e_mix"]["point"] == pytest.approx(0.5 * 0.2 + 0.25 * 0.7 + 0.25 * 0.5)
    assert e["mean_dice_at_group_e_mix"]["point"] == pytest.approx(e["mean_dice"]["point"])
