"""G11 check on 10 dev images: which "brain area" is the denominator of the false-area percentage?

``python -m btmri.eval.brain_area_check``

No brain mask is stored. Candidate A = 65536·(1 - zeroed_px_frac), candidate B = non-zero pixels of the processed zeroed image.
Rule (G11): if they differ by more than 1% on any checked image, use B. The images are 10 random dev rows (seed 42), half
tumor and half no-tumor so both sources are seen. Writes reports/metrics/p4_brain_area_check.json.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from btmri.data.splits import load_folds
from btmri.eval.seg_runner import brain_area
from btmri.utils.config import load_seg_config
from btmri.utils.metrics_io import repo_path, write_metrics_json
from btmri.utils.paths import METRICS

N_PER_GROUP, TOLERANCE = 5, 0.01


def pick_rows(seed: int = 42) -> list[str]:
    folds = load_folds()
    rng = np.random.default_rng(seed)
    names: list[str] = []
    for tumor in (True, False):
        pool = np.sort(folds.loc[folds["class_code"].ne("no") == tumor, "basename"].to_numpy())
        names += rng.choice(pool, N_PER_GROUP, replace=False).tolist()
    return names


def main() -> None:
    cfg = load_seg_config("configs/seg_base.yaml")
    names = pick_rows(int(cfg["seed"]))
    meta = pd.read_parquet(
        repo_path(cfg["paths"]["metadata_parquet"]),
        columns=["basename", "class_code", "processed_z_path", "zeroed_px_frac"],
    )
    rows = meta.set_index("basename", drop=False).loc[names]
    a, b = brain_area(rows, cfg, "zeroed_frac"), brain_area(rows, cfg, "nonzero")
    diff = np.abs(a - b)
    rel = diff / b
    table = [
        {
            "basename": n,
            "class_code": c,
            "zeroed_frac_area_px": float(x),
            "nonzero_area_px": float(y),
            "abs_diff_px": float(d),
            "rel_diff": float(r),
        }
        for n, c, x, y, d, r in zip(names, rows["class_code"], a, b, diff, rel)
    ]
    metrics = {
        "n_images": len(names),
        "role": "dev",
        "tolerance_rel": TOLERANCE,
        "max_abs_diff_px": float(diff.max()),
        "max_rel_diff": float(rel.max()),
        "n_over_tolerance": int((rel > TOLERANCE).sum()),
        "chosen_source": "nonzero" if rel.max() > TOLERANCE else "zeroed_frac",
        "images": table,
        "note": (
            "zeroed_px_frac measures the area outside the head mask DILATED by 10 px, so candidate A includes a ring around the head; "
            "candidate B counts non-zero pixels (head, skull and any non-zero background noise inside that ring). Neither is brain "
            "tissue only: '% of brain' means '% of the non-zero head area'."
        ),
    }
    out = METRICS / "p4_brain_area_check.json"
    write_metrics_json(
        out,
        run_id="P4-AUD-001",
        phase=4,
        task="AUD",
        cfg=cfg,
        metrics=metrics,
        artifacts=["reports/metrics/p4_brain_area_check.json"],
        split="10 dev images",
    )
    print(
        f"max abs diff {metrics['max_abs_diff_px']:.0f} px, max rel diff {metrics['max_rel_diff']:.2%}, over 1%: "
        f"{metrics['n_over_tolerance']}/{len(names)} -> use {metrics['chosen_source']}"
    )
    assert metrics["chosen_source"] == cfg["eval"]["brain_area_source"], (
        "configs/seg_base.yaml eval.brain_area_source must follow this rule"
    )


if __name__ == "__main__":
    main()
