"""Tests for BRISC filename parsing (CLAUDE.md §4: label parsing must be tested)."""
import pytest

from btmri.data.labels import (CLASS_CODES, FOLDER_TO_CODE, PLANE_CODES, folder_to_code, parse_filename,
                               try_parse_filename)


@pytest.mark.parametrize("split", ["train", "test"])
@pytest.mark.parametrize("cls", list(CLASS_CODES))
@pytest.mark.parametrize("plane", list(PLANE_CODES))
def test_parse_valid_all_classes_planes_splits(split, cls, plane):
    p = parse_filename(f"brisc2025_{split}_00042_{cls}_{plane}_t1.jpg")
    assert (p.split, p.index, p.class_code, p.plane_code, p.ext) == (split, 42, cls, plane, "jpg")
    assert p.stem == f"brisc2025_{split}_00042_{cls}_{plane}_t1"


def test_parse_mask_png():
    assert parse_filename("brisc2025_train_00001_gl_ax_t1.png").ext == "png"


@pytest.mark.parametrize("bad", [
    "brisc2025_train_00001_xx_ax_t1.jpg",   # bad class code
    "brisc2025_train_00001_nt_ax_t1.jpg",   # 'nt' (docs spelling) is not what the files use
    "brisc2025_train_00001_gl_zz_t1.jpg",   # bad plane code
    "brisc2025_val_00001_gl_ax_t1.jpg",     # bad split
    "brisc2025_train_1_gl_ax_t1.jpg",       # index not 5 digits
    "brisc2025_train_00001_gl_ax_t2.jpg",   # wrong sequence
    "brisc2025_train_00001_gl_ax_t1.bmp",   # wrong extension
    "random.jpg", "", "manifest.csv",
])
def test_parse_rejects_bad(bad):
    with pytest.raises(ValueError):
        parse_filename(bad)
    assert try_parse_filename(bad) is None


def test_folder_to_code_map():
    assert folder_to_code("glioma") == "gl"
    assert folder_to_code("meningioma") == "me"
    assert folder_to_code("pituitary") == "pi"
    assert folder_to_code("no_tumor") == "no"
    assert set(FOLDER_TO_CODE) == set(CLASS_CODES.values())
    with pytest.raises(KeyError):
        folder_to_code("tumor")
