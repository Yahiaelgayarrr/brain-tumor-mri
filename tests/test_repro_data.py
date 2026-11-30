"""P7.2: the processed-data comparison and the rebuild guard, on tiny temporary folders."""
import pandas as pd
import pytest

from btmri.report.repro_data import classify, column_order_diagnostic, compare_hashes, guard_processed, hash_tree, strip_volatile, summarize_comparison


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
    assert not got["class_a_identical"] and not got["folders"]["crops"]["manifest_equal"] and got["folders"]["crops"]["n_equal"] == 1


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
    assert classify("dup_pairs_t1.parquet") == classify("tier2_feats_resnet50.names.txt") == classify("ct_scores.parquet") == "B"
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
    assert got["frames_equal_after_reorder"] and got["reordered_copy_equals_reference"] and got["n_positions_differing"] == 2
    a.assign(x=[1, 3])[["y", "x"]].to_parquet(tmp_path / "c.parquet", index=False)
    assert not column_order_diagnostic(tmp_path / "a.parquet", tmp_path / "c.parquet")["frames_equal_after_reorder"]
