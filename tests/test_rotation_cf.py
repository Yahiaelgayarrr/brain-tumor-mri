"""A19 rotation counterfactual: transforms and statistics on hand-made inputs. No project data or model is read."""
import numpy as np
import pandas as pd
import pytest

from btmri.xai import rotation_cf as rcf

ORDER = ["gl", "me", "pi", "no"]
IMG = np.arange(27, dtype=np.uint8).reshape(3, 3, 3)


def test_transforms_are_exact():
    t = rcf.TRANSFORMS
    assert np.array_equal(t["identity"](IMG), IMG)
    assert np.array_equal(t["rot90cw"](t["rot90ccw"](IMG)), IMG)
    assert np.array_equal(t["rot90ccw"](t["rot90cw"](IMG)), IMG)
    for name in ("vflip", "hflip", "rot180"):
        assert np.array_equal(t[name](t[name](IMG)), IMG)
    assert np.array_equal(t["rot180"](IMG), t["vflip"](t["hflip"](IMG)))
    corner = np.array([[1, 0], [0, 0]])[:, :, None]          # marked pixel top-left
    assert t["rot90cw"](corner)[0, 1, 0] == 1                # clockwise: it moves to the top-right
    assert t["rot90ccw"](corner)[1, 0, 0] == 1               # counter-clockwise: to the bottom-left
    assert t["vflip"](corner)[1, 0, 0] == 1 and t["hflip"](corner)[0, 1, 0] == 1


def _table():
    info = pd.DataFrame({"image_id": list("abc"), "class_code": ["gl", "me", "no"], "plane": "ax", "split_group": ["g1", "g2", "g3"]})
    base = np.array([[0.9, 0.05, 0.05, 0.0], [0.1, 0.8, 0.1, 0.0], [0.0, 0.0, 0.1, 0.9]])
    turned = np.array([[0.3, 0.15, 0.05, 0.5],       # gl: loses 0.6 -> no +0.5, others +0.1; called no (P(tumor) 0.5 -> tumor)
                       [0.6, 0.2, 0.0, 0.2],         # me: loses 0.6 -> no +0.2, others +0.4; now called gl
                       [0.7, 0.0, 0.0, 0.3]])        # no: dP(no) -0.6; now called tumor
    pred = np.array([3, 0, 0])
    return rcf.per_image_table(info, ORDER, "rot90cw", turned, pred, base, np.array([0, 1, 3]))


def test_concentration_index_on_a_hand_made_example():
    t = _table()
    tumor = t[t["population"] == "tumor"]
    np.testing.assert_allclose(tumor["dp_no"] + tumor["dp_true"] + tumor["dp_other_tumor"], 0, atol=1e-12)
    s = rcf.tumor_stats(tumor)
    assert s["mean_dp_no"] == pytest.approx(0.35) and s["mean_dp_true"] == pytest.approx(-0.6)
    assert s["mean_dp_other_tumor"] == pytest.approx(0.25)
    assert s["concentration_index"] == pytest.approx(0.35 / 0.6)
    assert s["flip_to_no"] == pytest.approx(0.5) and s["flip_to_other_tumor"] == pytest.approx(0.5)
    h = rcf.no_tumor_stats(t[t["population"] == "no_tumor"])
    assert h["mean_dp_no"] == pytest.approx(-0.6) and h["flip_to_tumor"] == 1.0


def test_reading_rule_and_undefined_branch():
    share = 1 / 3
    loss = {"point": 0.2, "lo": 0.1, "hi": 0.3}
    assert rcf.concentration_reading(loss, {"point": 0.6, "lo": 0.4, "hi": 0.8}, share)["reading"] == rcf.CONCENTRATED
    assert rcf.concentration_reading(loss, {"point": 0.6, "lo": 0.2, "hi": 0.8}, share)["reading"] == rcf.DIFFUSE
    for lo in (0.0, -0.01):                                  # the loss interval includes zero
        out = rcf.concentration_reading({"point": 0.1, "lo": lo, "hi": 0.2}, {"point": 0.9, "lo": 0.8, "hi": 1.0}, share)
        assert out == {"index": None, "reading": rcf.UNDEFINED}
    same = _table().assign(dp_no=0.0, dp_true=0.0, dp_other_tumor=0.0, pred=lambda d: d["pred_orig"])
    out = rcf.summarize(same, "split_group", 50, 42, share)
    assert out["tumor"]["concentration"]["reading"] == rcf.UNDEFINED
    assert out["tumor"]["flip_to_no"]["point"] == 0.0 and out["no_tumor"]["flip_to_tumor"]["point"] == 0.0
