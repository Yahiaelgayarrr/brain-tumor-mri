"""Selection rules on invented numbers (D-008, D-010)."""
import pytest

from btmri.eval.selection import choose_backbone, choose_downscale, choose_imbalance


def _m(name, f1, params):
    return {"name": name, "macro_f1": f1, "parameters": params}


def _b0(f1):
    return _m("efficientnet_b0", f1, 4_000_000)


def _r50(f1):
    return _m("resnet50", f1, 23_500_000)


@pytest.mark.parametrize("f1_r50", [0.904, 0.896, 0.905, 0.895])     # inside the margin, including exactly 0.005
def test_backbone_tie_goes_to_the_smaller_model(f1_r50):
    out = choose_backbone(_b0(0.900), _r50(f1_r50))
    assert out["winner"] == "efficientnet_b0" and out["branch"].startswith("tie")
    assert out["d"] == pytest.approx(f1_r50 - 0.900)


def test_backbone_clear_win_goes_to_the_higher_f1():
    assert choose_backbone(_b0(0.90), _r50(0.92))["winner"] == "resnet50"
    assert choose_backbone(_b0(0.92), _r50(0.90))["winner"] == "efficientnet_b0"


def _imb(none, cw, ws):
    return {k: {"macro_f1": v[0], "tumor_sensitivity": v[1]} for k, v in
            (("none", none), ("class_weighted_ce", cw), ("weighted_sampler", ws))}


@pytest.mark.parametrize("none_f1", [0.900, 0.905, 0.915])           # exactly 0.005 behind, closer, or the best itself
def test_imbalance_branch_i_keeps_none(none_f1):
    out = choose_imbalance(_imb((none_f1, 0.90), (0.905, 0.99), (0.902, 0.99)))
    assert out["branch"] == "(i)" and out["choice"] == "none"


def test_imbalance_branch_ii_picks_sensitivity_among_candidates():
    out = choose_imbalance(_imb((0.90, 0.999), (0.920, 0.980), (0.917, 0.990)))
    assert out["branch"] == "(ii)" and out["candidates"] == ["class_weighted_ce", "weighted_sampler"]
    assert out["choice"] == "weighted_sampler"                        # "none" is never a candidate here


def test_imbalance_branch_ii_ignores_a_strategy_far_below_the_best():
    out = choose_imbalance(_imb((0.90, 0.95), (0.93, 0.97), (0.91, 0.999)))
    assert out["candidates"] == ["class_weighted_ce"] and out["choice"] == "class_weighted_ce"


def test_imbalance_branch_ii_sensitivity_tie_goes_to_higher_f1():
    out = choose_imbalance(_imb((0.90, 0.95), (0.918, 0.99), (0.920, 0.99)))
    assert out["choice"] == "weighted_sampler"


def test_imbalance_refuses_an_undecidable_tie_and_missing_strategies():
    with pytest.raises(ValueError):
        choose_imbalance(_imb((0.90, 0.95), (0.92, 0.99), (0.92, 0.99)))
    with pytest.raises(ValueError):
        choose_imbalance({"none": {"macro_f1": 0.9, "tumor_sensitivity": 0.9}})


@pytest.mark.parametrize("f1_ds,f1_nods,decision", [
    (0.950, 0.960, "keep"),       # cost exactly 0.010 -> keep
    (0.950, 0.9601, "drop"),      # cost 0.0101 -> drop
    (0.960, 0.950, "keep"),       # Downscale helps: negative cost
    (0.950, 0.950, "keep"),
])
def test_downscale_rule(f1_ds, f1_nods, decision):
    out = choose_downscale(f1_ds, f1_nods)
    assert out["decision"] == decision and out["cost"] == pytest.approx(f1_nods - f1_ds)
