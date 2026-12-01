"""P7.2: recompute ``ct_scores.parquet`` from raw.  ``python -m btmri.preprocessing.ct_scores_only --config configs/splits.yaml``

Why: ``exclusions`` quotes each CT image's ring score and cosine as evidence, but the table was written by the interactive CT-screen
rounds (``ct_screen_r3``), which cannot be replayed. This entry point calls the SAME committed functions (standardization, tier-2
embedding, ``ct_screen.scores``) and writes only the table: no gallery, no verdict, no exclusion, no parameter of its own.

State reproduced (the one ``ct_screen_r3`` saw in P2.3d): exclusions = the original P2.1 list (label conflicts + the c00260 CT
prefixes), reviews = rounds 1 and 2 of ``configs/ct_review.yaml`` (67 confirmed CT). The processed images are written to a
temporary folder and removed; the real ``crops/`` are built later by ``standardize``.

Leakage (L1): all 6,000 images are read class-blind as in P2 (A10); the centering mean uses official-train rows only; nothing is scored.
"""

from __future__ import annotations

import argparse
import tempfile
from copy import deepcopy
from pathlib import Path

import pandas as pd
import torch

from btmri.preprocessing import ct_screen, standardize, tier2
from btmri.utils.metrics_io import load_config, repo_path
from btmri.utils.paths import LOGS, REPO_ROOT
from btmri.utils.seed import set_seed

LAST_ROUND_SEEN = 2  # round-3 verdicts were appended after the final scores table was written (P2.1b)


def original_exclusion_reason(meta: pd.DataFrame, prep_cfg: dict) -> pd.Series:
    """The P2.1 exclusion state (before A10/A11): reason per row, <NA> if the image was not excluded then."""
    ex = prep_cfg["exclusions"]
    reason = pd.Series(pd.NA, index=meta.index, dtype="string")
    conflicts = pd.read_csv(repo_path(ex["label_conflicts_csv"]))["basename"]
    reason[meta["basename"].isin(conflicts)] = "label_conflict"
    for prefix in ex["ct_prefixes"]:
        hit = meta["basename"].str.startswith(f"brisc2025_{prefix}_")
        assert hit.sum() == 1, f"CT prefix {prefix} resolves to {int(hit.sum())} images"
        reason[hit] = "non_mri_ct"
    return reason


def build(cfg: dict) -> pd.DataFrame:
    """Return the scores table computed from raw (columns exactly as ``ct_screen_r3`` saved them)."""
    set_seed(int(cfg["seed"]))
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    prep = load_config(repo_path(cfg["preprocess_config"]))
    meta = pd.read_parquet(repo_path(cfg["paths"]["metadata_parquet"]))
    assert len(meta) == 6000
    reason = original_exclusion_reason(meta, prep)

    LOGS.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="p7_ct_scores_", dir=LOGS) as tmp:
        rel = Path(tmp).relative_to(REPO_ROOT)
        tmp_cfg = deepcopy(prep)
        s = tmp_cfg["standardize"]
        s["out_images"], s["out_masks"] = str(rel / "images"), str(rel / "masks")
        s["zero_background"]["out_images"] = str(rel / "images_z")
        processed = standardize.run_all(meta, tmp_cfg)
        meta = meta.assign(
            processed_path=processed["processed_path"].to_numpy(),
            is_excluded=reason.notna().to_numpy(),
            exclusion_reason=reason.to_numpy(),
        )

        t = cfg["groups"]["tier2"]
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model, _ = tier2.load_model(t)
        feats = tier2.embed(model.to(device), [str(repo_path(p)) for p in meta["processed_path"]], t, device)

        rev = ct_screen.load_reviews(cfg, meta)
        rev = rev[rev["round"] <= LAST_ROUND_SEEN]
        df = ct_screen.scores(meta, feats, rev, cfg, n_confirmed=67)
    return df.drop(columns=["processed_path"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="configs/splits.yaml")
    cfg = load_config(ap.parse_args().config)
    out = repo_path(cfg["ct_screen"]["scores_parquet"])
    df = build(cfg)
    df.to_parquet(out, index=False)
    print(f"wrote {out.relative_to(REPO_ROOT)}: {len(df)} images")


if __name__ == "__main__":
    main()
