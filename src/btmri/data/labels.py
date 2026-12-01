"""Parsing of BRISC 2025 file names and folder names into labels.

Why this module exists: CLAUDE.md §5 says labels come *only* from the folder name and the filename code.
Keeping the regex in one documented place means every later script (audit, splits, training) reads the
same truth, and a disagreement between folder and filename can be detected instead of silently fixed.

Real file names (confirmed from the Kaggle download, not assumed)::

    brisc2025_<split>_<index>_<cls>_<plane>_t1.<ext>
    brisc2025_train_00001_gl_ax_t1.jpg      (classification and segmentation images, .jpg)
    brisc2025_train_00001_gl_ax_t1.png      (segmentation masks, .png)

* split  : train | test
* index  : 5 digits (running number inside the split)
* cls    : gl glioma | me meningioma | pi pituitary | no no-tumor.
           NOTE: the no-tumor code in the files is ``no`` (the project docs say ``nt``).
* plane  : ax axial | co coronal | sa sagittal
"""

from __future__ import annotations

import re
from dataclasses import dataclass

CLASS_CODES: dict[str, str] = {"gl": "glioma", "me": "meningioma", "pi": "pituitary", "no": "no_tumor"}
PLANE_CODES: dict[str, str] = {"ax": "axial", "co": "coronal", "sa": "sagittal"}
SPLITS: tuple[str, ...] = ("train", "test")
FOLDER_TO_CODE: dict[str, str] = {v: k for k, v in CLASS_CODES.items()}

FILENAME_RE = re.compile(
    r"^brisc2025_(?P<split>train|test)_(?P<index>\d{5})_"
    r"(?P<cls>gl|me|pi|no)_(?P<plane>ax|co|sa)_t1\.(?P<ext>jpg|png)$"
)


@dataclass(frozen=True)
class ParsedName:
    """Fields encoded in a BRISC file name."""

    split: str
    index: int
    class_code: str
    plane_code: str
    ext: str

    @property
    def stem(self) -> str:
        """File name without extension: the key linking image, mask and the classification copy."""
        return f"brisc2025_{self.split}_{self.index:05d}_{self.class_code}_{self.plane_code}_t1"


def parse_filename(name: str) -> ParsedName:
    """Parse a BRISC file name (basename only). Raises ValueError if it does not match the pattern."""
    m = FILENAME_RE.match(name)
    if m is None:
        raise ValueError(f"not a BRISC file name: {name!r}")
    return ParsedName(m["split"], int(m["index"]), m["cls"], m["plane"], m["ext"])


def try_parse_filename(name: str) -> ParsedName | None:
    """Like :func:`parse_filename` but returns None on failure (used when listing parse failures)."""
    try:
        return parse_filename(name)
    except ValueError:
        return None


def folder_to_code(folder: str) -> str:
    """Map a classification folder name (glioma, ...) to its code (gl, ...). Raises KeyError if unknown."""
    return FOLDER_TO_CODE[folder]
