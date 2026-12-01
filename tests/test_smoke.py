"""P0 smoke tests: package imports, seeding, run-record schema."""

import torch

from btmri.utils.run_meta import REQUIRED_FIELDS, build_run_record
from btmri.utils.seed import set_seed


def test_package_imports():
    import btmri

    for sub in ("audit", "data", "preprocessing", "models", "train", "eval", "xai", "location", "inference", "utils"):
        __import__(f"btmri.{sub}")
    assert btmri


def test_set_seed_reproducible():
    set_seed(42)
    a = torch.rand(5)
    set_seed(42)
    b = torch.rand(5)
    assert torch.equal(a, b)


def test_run_record_has_required_fields():
    rec = build_run_record("P0-ENV-999", 0, "ENV", {"x": 1}, 42, {"m": 1}, [], split=None)
    for f in REQUIRED_FIELDS:
        assert f in rec, f
    assert rec["data_manifest_hash"] is None
    assert rec["timestamp"].endswith(("+02:00", "+03:00"))
    assert {"python", "torch", "cuda", "gpu"} <= set(rec["env"])
