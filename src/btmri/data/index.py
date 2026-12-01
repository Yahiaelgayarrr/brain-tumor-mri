"""Index EVERY file under data/raw/brisc2025 into ``data/processed/manifest.csv``.
``python -m btmri.data.index --config configs/audit.yaml``

Why: one deterministic table (sorted by rel_path) that all later audits read. ``data_manifest_hash`` is the sha256
of this CSV, so any change to the data or to our indexing changes the hash that is stamped on every metrics JSON.
Labels come only from folder + filename code (CLAUDE.md §5). ``readable`` is filled for images and masks only
(decoded with PIL ``.load()`` and ``cv2.imread``); for other files it is left empty.
"""

from __future__ import annotations

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import pandas as pd
from PIL import Image

from btmri.data.labels import FOLDER_TO_CODE, try_parse_filename
from btmri.utils.metrics_io import load_config, repo_path

COLUMNS = [
    "rel_path",
    "task",
    "role",
    "split",
    "folder_split",
    "folder_label",
    "class_code",
    "plane_code",
    "index",
    "ext",
    "bytes",
    "sha256",
    "width",
    "height",
    "pil_mode",
    "pil_format",
    "readable",
    "read_error",
    "parse_ok",
]


def classify_path(rel: Path) -> dict:
    """Derive task / role / folder split / folder label from a path relative to the dataset content root.

    Expected layouts: ``classification_task/<split>/<class_folder>/<file>`` and
    ``segmentation_task/<split>/(images|masks)/<file>``; anything else is task='other'.
    """
    parts = rel.parts
    out = {"task": "other", "role": "other", "folder_split": None, "folder_label": None}
    if len(parts) == 4 and parts[0] == "classification_task":
        out.update(task="classification", role="image", folder_split=parts[1], folder_label=parts[2])
    elif len(parts) == 4 and parts[0] == "segmentation_task" and parts[2] in ("images", "masks"):
        out.update(task="segmentation", role="image" if parts[2] == "images" else "mask", folder_split=parts[1])
    return out


def _file_row(args: tuple[str, str]) -> dict:
    root, rel_s = args
    rootp = Path(root)
    path = rootp / rel_s
    rel = path.relative_to(rootp)
    data = path.read_bytes()
    row = {c: None for c in COLUMNS}
    row.update(
        rel_path=rel.as_posix(),
        ext=path.suffix.lstrip(".").lower(),
        bytes=len(data),
        sha256=hashlib.sha256(data).hexdigest(),
    )
    row.update(classify_path(Path(*rel.parts[1:])) if rel.parts[0] == "brisc2025" else classify_path(rel))
    p = try_parse_filename(path.name)
    row["parse_ok"] = p is not None
    if p is not None:
        row.update(split=p.split, class_code=p.class_code, plane_code=p.plane_code, index=p.index)
    if row["role"] in ("image", "mask"):
        errs = []
        try:
            with Image.open(path) as im:
                row.update(width=im.width, height=im.height, pil_mode=im.mode, pil_format=im.format)
                im.load()
        except Exception as e:  # noqa: BLE001 - every failure is recorded
            errs.append(f"PIL: {type(e).__name__}: {e}")
        if cv2.imread(str(path), cv2.IMREAD_UNCHANGED) is None:
            errs.append("cv2.imread returned None")
        row["readable"] = not errs
        row["read_error"] = "; ".join(errs) if errs else None
    return row


def build_manifest(raw_dir: Path, workers: int = 8) -> pd.DataFrame:
    """Hash and inspect every file in ``raw_dir``; rows sorted by rel_path (deterministic)."""
    files = sorted(p.relative_to(raw_dir).as_posix() for p in raw_dir.rglob("*") if p.is_file())
    with ProcessPoolExecutor(workers) as ex:
        rows = list(ex.map(_file_row, [(str(raw_dir), f) for f in files], chunksize=64))
    df = pd.DataFrame(rows, columns=COLUMNS).sort_values("rel_path").reset_index(drop=True)
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/audit.yaml")
    cfg = load_config(ap.parse_args().config)
    df = build_manifest(repo_path(cfg["paths"]["raw_dir"]), cfg["index"]["workers"])
    out = repo_path(cfg["paths"]["manifest_csv"])
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False, lineterminator="\n")
    print(f"wrote {out} ({len(df)} rows)")
    print(df.groupby(["task", "role"]).size())


if __name__ == "__main__":
    main()
