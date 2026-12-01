"""P7.2: the processed-data comparison and the rebuild guard, on tiny temporary folders."""

import json

import pandas as pd
import pytest

from btmri.data.resolution_reference import RESOLUTION_COLS, place_resolution_columns
from btmri.utils.metrics_io import repo_path, sha256_file
from btmri.report.repro_data import (
    classify,
    column_order_diagnostic,
    compare_hashes,
    guard_processed,
    hash_tree,
    strip_volatile,
    summarize_comparison,
)


@pytest.fixture()
def tree(tmp_path):
    root = tmp_path / "processed"
    (root / "crops").mkdir(parents=True)
    (root / "folds.csv").write_text("a,b\n1,2\n")
    (root / "crops" / "x.png").write_bytes(b"\x00\x01")
    (root / "crops" / "y.png").write_bytes(b"\x02")
    return root


def test_identical_tree_passes(tree):
    ref = hash_tree(tree)
    got = summarize_comparison(ref, hash_tree(tree))
    assert got["class_a_identical"] and got["folders"]["crops"]["n_equal"] == got["folders"]["crops"]["n_total"] == 2


def test_changed_byte_is_flagged(tree):
    ref = hash_tree(tree)
    (tree / "crops" / "x.png").write_bytes(b"\x00\x02")
    assert compare_hashes(ref, hash_tree(tree))["different"] == ["crops/x.png"]
    got = summarize_comparison(ref, hash_tree(tree))
    assert (
        not got["class_a_identical"]
        and not got["folders"]["crops"]["manifest_equal"]
        and got["folders"]["crops"]["n_equal"] == 1
    )


def test_missing_file_is_flagged(tree):
    ref = hash_tree(tree)
    (tree / "folds.csv").unlink()
    assert compare_hashes(ref, hash_tree(tree))["missing"] == ["folds.csv"]
    assert not summarize_comparison(ref, hash_tree(tree))["class_a_identical"]


def test_extra_file_is_flagged_and_unlisted_names_are_class_a(tree):
    ref = hash_tree(tree)
    (tree / "surprise.bin").write_bytes(b"1")
    assert compare_hashes(ref, hash_tree(tree))["extra"] == ["surprise.bin"]
    got = summarize_comparison(ref, hash_tree(tree))
    assert got["files"]["surprise.bin"]["class"] == "A" and not got["class_a_identical"]


def test_classes():
    assert classify("metadata.parquet") == classify("crops_z/images/a.png") == "A"
    assert (
        classify("dup_pairs_t1.parquet")
        == classify("tier2_feats_resnet50.names.txt")
        == classify("ct_scores.parquet")
        == "B"
    )
    assert classify("download_info.json") == classify(".gitkeep") == "C"


def test_rebuild_refuses_non_empty_folder_without_force(tree):
    with pytest.raises(SystemExit, match="REFUSED"):
        guard_processed(tree, force=False)
    assert (tree / "folds.csv").exists()


def test_force_moves_the_folder_aside_and_deletes_nothing(tree):
    (tree / "download_info.json").write_text("{}")
    moved = guard_processed(tree, force=True)
    assert (moved / "folds.csv").exists() and (moved / "crops" / "y.png").exists()
    assert [p.name for p in tree.iterdir()] == ["download_info.json"]


def test_the_p71_files_do_not_block(tmp_path):
    for name in (".gitkeep", "manifest.csv", "download_info.json"):
        (tmp_path / name).write_text("x")
    assert guard_processed(tmp_path, force=False) is None


def test_strip_volatile_removes_run_specific_keys_at_any_depth():
    a = {"timestamp": "1", "metrics": [{"runtime_s": 3, "n": 1, "env": {}, "git_hash": "x"}]}
    assert strip_volatile(a) == {"metrics": [{"n": 1}]}


def test_column_order_only_difference_is_recognised(tmp_path):
    a = pd.DataFrame({"x": [1, 2], "y": ["a", "b"]})
    a.to_parquet(tmp_path / "a.parquet", index=False)
    a[["y", "x"]].to_parquet(tmp_path / "b.parquet", index=False)
    got = column_order_diagnostic(tmp_path / "a.parquet", tmp_path / "b.parquet")
    assert (
        got["frames_equal_after_reorder"]
        and got["reordered_copy_equals_reference"]
        and got["n_positions_differing"] == 2
    )
    a.assign(x=[1, 3])[["y", "x"]].to_parquet(tmp_path / "c.parquet", index=False)
    assert not column_order_diagnostic(tmp_path / "a.parquet", tmp_path / "c.parquet")["frames_equal_after_reorder"]


REFERENCE = json.loads(repo_path("reports/metrics/p7_processed_reference.json").read_text())["metrics"]
META = repo_path("data/processed/metadata.parquet")


def _written(meta, path):
    place_resolution_columns(meta, meta["orig_crop_side_px"], meta["orig_side_bin"]).to_parquet(path, index=False)
    return path


@pytest.mark.parametrize("start", ["canonical", "appended_last", "reversed_at_front"])
def test_resolution_columns_land_in_the_canonical_order_from_any_start(tmp_path, start):
    canonical = REFERENCE["metadata_columns"]
    others = [c for c in canonical if c not in RESOLUTION_COLS]
    order = {
        "canonical": canonical,
        "appended_last": [*others, *RESOLUTION_COLS],
        "reversed_at_front": [*RESOLUTION_COLS[::-1], *others],
    }[start]
    meta = pd.DataFrame({c: [i, i + 1] for i, c in enumerate(canonical)})[order]
    first = pd.read_parquet(_written(meta, tmp_path / "1.parquet"))
    assert list(first.columns) == canonical
    pd.testing.assert_frame_equal(first[order], meta)  # no value or dtype changes
    assert _written(first, tmp_path / "2.parquet").read_bytes() == (tmp_path / "1.parquet").read_bytes()


def test_new_resolution_columns_are_inserted_before_the_anchor():
    canonical = REFERENCE["metadata_columns"]
    meta = pd.DataFrame({c: [0] for c in canonical if c not in RESOLUTION_COLS})
    got = place_resolution_columns(meta, pd.Series([1]), pd.Series(["Q1"]))
    assert list(got.columns) == canonical


@pytest.mark.data
@pytest.mark.skipif(not META.exists(), reason="data/processed not built")
def test_writer_on_the_real_table_reproduces_the_reference_bytes(tmp_path):
    meta = pd.read_parquet(META)
    one = _written(meta, tmp_path / "1.parquet")
    two = _written(pd.read_parquet(one), tmp_path / "2.parquet")
    assert one.read_bytes() == two.read_bytes()
    assert list(meta.columns) == REFERENCE["metadata_columns"]
    assert sha256_file(one) == sha256_file(META) == REFERENCE["files"]["metadata.parquet"]["sha256"]
