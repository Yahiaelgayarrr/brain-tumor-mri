"""Tests for the JSON flattener used by `python -m btmri.utils.show`."""

from btmri.utils.show import flatten


def test_flatten_nested():
    d = {"a": {"b": 1, "c": [1, 2]}, "d": "x", "e": {}, "f": []}
    assert dict(flatten(d)) == {"a.b": 1, "a.c[0]": 1, "a.c[1]": 2, "d": "x", "e": {}, "f": []}


def test_flatten_truncates_long_lists():
    out = dict(flatten({"x": list(range(25))}))
    assert out["x[19]"] == 19 and "x[20]" not in out
    assert "5 more items" in out["x.__truncated__"] and "total 25" in out["x.__truncated__"]


def test_flatten_list_of_dicts():
    assert dict(flatten({"l": [{"k": 1}]})) == {"l[0].k": 1}
