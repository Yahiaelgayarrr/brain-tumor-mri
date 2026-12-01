"""P2.5b (D-004 amendment A9): zero the background outside the dilated head mask of the processed 256x256 images.

    python -m btmri.preprocessing.zero_background --config configs/preprocess.yaml --stage apply    # crops_z/images + metadata + figure
    python -m btmri.preprocessing.zero_background --config configs/preprocess.yaml --stage safety   # P2-PRE-006 -> p2_zeroing.json safety_after_fixing

Why: P2.5 showed that the black frame of a processed image still carries the source (no-tumor frames are exact zeros,
tumor-class frames keep 3-10 grey levels of JPEG noise): background statistics alone reached 0.89 balanced accuracy.
Zeroing every pixel further than ``d`` px from the head removes that clue while leaving the head (and every tumor pixel) intact.

The rule uses the IMAGE ONLY (threshold 20, 5 px elliptical open+close, largest contour FILLED, dilated by d), so the Streamlit
app can apply it unchanged to an upload; the mask is used here only to CHECK that no tumor pixel is zeroed. ``zero_background``
is also what ``standardize.standardize_one`` calls behind the ``standardize.zero_background.enabled`` flag.

Choice of d (A12 item 5 + CLAUDE.md L1): **d = 10 px is FIXED in configs/preprocess.yaml**. No code path chooses d from masks any more.
History: in P2.5b d was picked with a rule that looked at the masks of every role (incl. one internal-test mask), which is the L1
protocol deviation recorded in p2_zeroing.json -> ``protocol_deviation``. ``rule_d_report`` (the old selection rule) survives
only as a REPORT of what that rule would say; nothing reads its output. The ``safety`` stage checks AFTER the choice is fixed that
no tumor pixel is zeroed, per role, reported separately (L1: "when a safety property must hold for all images, report the
test-side check separately, after the choice is fixed").
"""

from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from btmri.utils.metrics_io import load_config, repo_path, write_metrics_json

CLASSES = ("gl", "me", "pi", "no")
RUN_ID = "P2-PRE-005"
SAFETY_RUN_ID = "P2-PRE-006"
FIXED_D = 10  # A12 item 5; configs/preprocess.yaml must say the same (asserted in apply/safety)
SAFETY_ROLES = ("dev", "internal_test", "official_test", "excluded", "dropped_duplicate")
NEW_COLS = ["processed_z_path", "zeroed_px_frac"]
TEST_ROLES = ("internal_test", "official_test")


# ------------------------------------------------------------------ pure functions
def head_mask(gray: np.ndarray, threshold: int, kernel: int) -> np.ndarray:
    """Head mask = threshold + elliptical open then close (the P2.2 rule) + largest external contour FILLED (holes included).

    Returns an all-False mask when there is no contour."""
    fg = (gray > threshold).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel, kernel))
    m = cv2.morphologyEx(cv2.morphologyEx(fg, cv2.MORPH_OPEN, k), cv2.MORPH_CLOSE, k)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros(gray.shape, np.uint8)
    if cnts:
        cv2.drawContours(out, [max(cnts, key=cv2.contourArea)], -1, 1, thickness=-1)
    return out.astype(bool)


def dilate(mask: np.ndarray, px: int) -> np.ndarray:
    """Dilate by ``px`` pixels with an elliptical element of diameter 2*px+1."""
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px + 1, 2 * px + 1))
    return cv2.dilate(mask.astype(np.uint8), k).astype(bool)


def keep_region(gray: np.ndarray, dilation_px: int, threshold: int, kernel: int) -> np.ndarray:
    """Pixels that survive zeroing (the dilated head). An image with no head contour keeps everything: zeroing it all would
    destroy the image, so it is left unchanged (counted in the JSON)."""
    m = head_mask(gray, threshold, kernel)
    return dilate(m, dilation_px) if m.any() else np.ones(gray.shape, bool)


def zero_background(gray: np.ndarray, dilation_px: int, threshold: int = 20, kernel: int = 5) -> np.ndarray:
    """Copy of ``gray`` with every pixel outside the dilated head mask set to 0 (image-only rule, idempotent)."""
    out = gray.copy()
    out[~keep_region(gray, dilation_px, threshold, kernel)] = 0
    return out


def zeroed_frac(gray: np.ndarray, dilation_px: int, threshold: int = 20, kernel: int = 5) -> float:
    """Share of the image forced to 0 (area outside the dilated head), whether or not those pixels were already 0."""
    return float((~keep_region(gray, dilation_px, threshold, kernel)).mean())


# ------------------------------------------------------------------ dataset driver
def _scan(args: tuple) -> dict:
    """One image: tumor pixels outside the dilated head and zeroed fraction for every candidate d."""
    root, img_rel, mask_rel, cands, thr, ker = args
    gray = cv2.imread(str(Path(root) / img_rel), cv2.IMREAD_GRAYSCALE)
    mask = cv2.imread(str(Path(root) / mask_rel), cv2.IMREAD_GRAYSCALE) > 127 if isinstance(mask_rel, str) else None
    m = head_mask(gray, thr, ker)
    out = {}
    for d in cands:
        keep = dilate(m, d) if m.any() else np.ones(gray.shape, bool)
        out[d] = (int((mask & ~keep).sum()) if mask is not None else 0, float((~keep).mean()))
    return out


def scan_candidates(meta: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Per image x candidate: tumor pixels outside and zeroed fraction (parallel)."""
    s = cfg["standardize"]
    cands = s["zero_background"]["candidates"]
    root = str(repo_path(""))
    work = [
        (
            root,
            r.processed_path,
            r.mask_path if isinstance(r.mask_path, str) else None,
            cands,
            s["threshold"],
            s["morph_kernel"],
        )
        for r in meta.itertuples()
    ]
    with ProcessPoolExecutor(s["workers"]) as ex:
        res = list(ex.map(_scan, work, chunksize=32))
    rows = []
    for d in cands:
        rows.append(
            pd.DataFrame(
                {
                    "d": d,
                    "basename": meta["basename"].to_numpy(),
                    "tumor_px_outside": [r[d][0] for r in res],
                    "zeroed_frac": [r[d][1] for r in res],
                }
            )
        )
    return pd.concat(rows, ignore_index=True)


def candidate_table(scan: pd.DataFrame, meta: pd.DataFrame, cands: list[int]) -> dict:
    """d -> totals over all images, over the selection roles and over the test roles, plus mean zeroed fraction per class."""
    m = meta.set_index("basename")
    scan = scan.assign(
        role=m.loc[scan["basename"], "role"].to_numpy(), cls=m.loc[scan["basename"], "class_code"].to_numpy()
    )
    out = {}
    for d in cands:
        g = scan[scan["d"] == d]
        sel, tst = g[~g["role"].isin(TEST_ROLES)], g[g["role"].isin(TEST_ROLES)]
        out[str(d)] = {
            "all_images": {
                "n_images": int(len(g)),
                "n_tumor_images": int(m.loc[g["basename"], "mask_path"].notna().sum()),
                "tumor_px_outside": int(g["tumor_px_outside"].sum()),
                "n_images_affected": int((g["tumor_px_outside"] > 0).sum()),
            },
            "selection_roles_(dev,excluded,dropped)": {
                "tumor_px_outside": int(sel["tumor_px_outside"].sum()),
                "n_images_affected": int((sel["tumor_px_outside"] > 0).sum()),
            },
            "verification_roles_(internal_test,official_test)": {
                "tumor_px_outside": int(tst["tumor_px_outside"].sum()),
                "n_images_affected": int((tst["tumor_px_outside"] > 0).sum()),
            },
            "mean_zeroed_fraction_per_class": {c: float(g.loc[g["cls"] == c, "zeroed_frac"].mean()) for c in CLASSES},
            "mean_zeroed_fraction_all": float(g["zeroed_frac"].mean()),
            "offending_images": g.loc[g["tumor_px_outside"] > 0]
            .sort_values("tumor_px_outside", ascending=False)
            .head(20)[["basename", "role", "tumor_px_outside"]]
            .to_dict("records"),
        }
    return out


def rule_d_report(table: dict, cands: list[int]) -> tuple[int | None, dict]:
    """REPORT ONLY (A12 item 5: d is fixed at 10, nothing calls this to choose d). The P2.5b rule: the SMALLEST candidate with 0 tumor pixels zeroed in EVERY image (all 4,793 masks).

    Disclosure (CLAUDE.md L1): that rule reads test-role masks. ``smallest_d_zero_loss_selection_roles`` shows what the
    train-side masks alone would give; when it differs from the chosen d, a test mask decided between the two (a safety
    constraint 'never zero a tumor pixel', not a performance criterion) and the JSON says so."""
    sel = next(
        (d for d in sorted(cands) if table[str(d)]["selection_roles_(dev,excluded,dropped)"]["tumor_px_outside"] == 0),
        None,
    )
    everyone = next((d for d in sorted(cands) if table[str(d)]["all_images"]["tumor_px_outside"] == 0), None)
    return everyone, {
        "chosen_rule": "smallest d with 0 tumor pixels outside in every image (brief P2.5b step 2)",
        "smallest_d_zero_loss_selection_roles": sel,
        "smallest_d_zero_loss_all_images": everyone,
        "agree": sel == everyone,
        "disclosure": None
        if sel == everyone
        else "a test-role mask forced d above what the train-side masks alone allow (safety constraint, not performance)",
    }


def apply_zeroing(meta: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Write crops_z/images/<stem>.png for all images and return the two metadata columns (aligned with meta)."""
    s = cfg["standardize"]
    z = s["zero_background"]
    out_dir = repo_path(z["out_images"])
    out_dir.mkdir(parents=True, exist_ok=True)
    work = [
        (
            str(repo_path("")),
            r.processed_path,
            str(out_dir),
            Path(r.basename).stem,
            z["out_images"],
            z["dilation_px"],
            s["threshold"],
            s["morph_kernel"],
        )
        for r in meta.itertuples()
    ]
    with ProcessPoolExecutor(s["workers"]) as ex:
        rows = list(ex.map(_write_one, work, chunksize=32))
    return pd.DataFrame(rows, columns=NEW_COLS)


def _write_one(args: tuple) -> tuple[str, float]:
    root, img_rel, out_dir, stem, rel_dir, d, thr, ker = args
    gray = cv2.imread(str(Path(root) / img_rel), cv2.IMREAD_GRAYSCALE)
    cv2.imwrite(
        str(Path(out_dir) / f"{stem}.png"), zero_background(gray, d, thr, ker), [cv2.IMWRITE_PNG_COMPRESSION, 6]
    )
    return str(Path(rel_dir) / f"{stem}.png"), zeroed_frac(gray, d, thr, ker)


def mask_loss_check(meta: pd.DataFrame, cfg: dict) -> dict:
    """On the WRITTEN zeroed images: tumor pixels (processed masks) that are zero in the zeroed image but were non-zero in the
    unzeroed one, summed over all masks. Must be 0."""
    root = repo_path("")
    lost = affected = 0
    for r in meta[meta["mask_path"].notna()].itertuples():
        a = cv2.imread(str(root / r.processed_path), cv2.IMREAD_GRAYSCALE)
        b = cv2.imread(str(root / r.processed_z_path), cv2.IMREAD_GRAYSCALE)
        m = cv2.imread(str(root / r.mask_path), cv2.IMREAD_GRAYSCALE) > 127
        n = int((m & (a > 0) & (b == 0)).sum())
        lost, affected = lost + n, affected + (n > 0)
    return {
        "tumor_px_zeroed_total": lost,
        "images_affected": affected,
        "n_masks_checked": int(meta["mask_path"].notna().sum()),
    }


PROTOCOL_DEVIATION = {
    "what_happened": (
        "In P2.5b the dilation d was chosen with the brief's rule 'smallest d in {5, 10, 15} with 0 tumor pixels zeroed in every image', "
        "evaluated on the masks of ALL roles. That read one internal-test mask (train_00687_gl_co): at d = 5 it loses 124 tumor pixels, so d = 10 "
        "was chosen instead of 5 (the train-side masks alone would have allowed d = 5). CLAUDE.md L1 (as tightened in A12) forbids choosing or "
        "checking any parameter with internal-test or official-test masks."
    ),
    "decision": "A12 item 5/6: d = 10 px is kept (the more conservative value) and is now FIXED in configs/preprocess.yaml; no code path chooses d from masks.",
    "impact": (
        "nil on fitted objects and scores: nothing was fitted, scored or selected on any internal-test image or label; d is a safety margin that can only "
        "keep more of the image, and no model had been trained when it was chosen. The only test-role information used was the single fact "
        "'d = 5 would clip one image'."
    ),
    "recorded_in": [
        "docs/02_DECISIONS.md D-004 A12 item 6",
        "docs/phases/PHASE_2_LOG.md (P2.5b DISCLOSURE, P2.5c)",
        "this file",
    ],
}


def _role_check(args: tuple) -> tuple[str, int, int, int]:
    """One mask: (role, tumor px zeroed in the written image, tumor px outside the dilated head, 1)."""
    root, role, img_rel, z_rel, mask_rel, d, thr, ker = args
    a = cv2.imread(str(Path(root) / img_rel), cv2.IMREAD_GRAYSCALE)
    b = cv2.imread(str(Path(root) / z_rel), cv2.IMREAD_GRAYSCALE)
    m = cv2.imread(str(Path(root) / mask_rel), cv2.IMREAD_GRAYSCALE) > 127
    return role, int((m & (a > 0) & (b == 0)).sum()), int((m & ~keep_region(a, d, thr, ker)).sum()), 1


def safety_by_role(meta: pd.DataFrame, cfg: dict) -> dict:
    """Tumor pixels lost at the FIXED d, per role, reported separately (A12 item 5, L1).

    Two measures per role, both must be 0: (a) pixels of the processed tumor mask that are non-zero in the unzeroed image and 0 in the
    WRITTEN zeroed image; (b) mask pixels outside the dilated head mask (the geometric rule, recomputed from the unzeroed image).
    'excluded' is the D-019 role; 'dropped_duplicate' (D-019 item 3) is listed too so every metadata role is covered."""
    s = cfg["standardize"]
    d = s["zero_background"]["dilation_px"]
    root = str(repo_path(""))
    rows = meta[meta["mask_path"].notna()]
    work = [
        (root, r.role, r.processed_path, r.processed_z_path, r.mask_path, d, s["threshold"], s["morph_kernel"])
        for r in rows.itertuples()
    ]
    with ProcessPoolExecutor(s["workers"]) as ex:
        res = list(ex.map(_role_check, work, chunksize=32))
    df = pd.DataFrame(res, columns=["role", "zeroed", "outside", "n"])
    out = {}
    for role in SAFETY_ROLES:
        g = df[df["role"] == role]
        out[role] = {
            "n_masks_checked": int(g["n"].sum()),
            "tumor_px_zeroed_written_images": int(g["zeroed"].sum()),
            "images_affected_zeroed": int((g["zeroed"] > 0).sum()),
            "tumor_px_outside_dilated_head": int(g["outside"].sum()),
            "images_affected_outside": int((g["outside"] > 0).sum()),
        }
    assert sum(v["n_masks_checked"] for v in out.values()) == len(rows), "a metadata role is missing from SAFETY_ROLES"
    return out


def _provenance(cfg: dict) -> dict:
    from datetime import datetime
    from zoneinfo import ZoneInfo

    from btmri.utils.run_meta import git_state

    h, dirty = git_state()
    return {
        "run_id": SAFETY_RUN_ID,
        "timestamp": datetime.now(ZoneInfo("Africa/Cairo")).isoformat(timespec="seconds"),
        "git_hash": h,
        "git_dirty": dirty,
    }


def run_safety(cfg: dict, meta: pd.DataFrame, out_json: Path) -> dict:
    """P2-PRE-006: write ``metrics.safety_after_fixing`` and ``metrics.protocol_deviation`` into p2_zeroing.json (merged in place;
    the P2-PRE-005 content keeps its own provenance)."""
    import json

    from btmri.utils.metrics_io import json_safe

    d = cfg["standardize"]["zero_background"]["dilation_px"]
    assert d == FIXED_D, f"A12 item 5: dilation_px must be {FIXED_D}, config says {d}"
    per_role = safety_by_role(meta, cfg)
    total_z = sum(v["tumor_px_zeroed_written_images"] for v in per_role.values())
    total_o = sum(v["tumor_px_outside_dilated_head"] for v in per_role.values())
    block = {
        **_provenance(cfg),
        "fixed_dilation_px": d,
        "fixed_by": "A12 item 5 (configs/preprocess.yaml standardize.zero_background.dilation_px)",
        "per_role": per_role,
        "total_tumor_px_zeroed": total_z,
        "total_tumor_px_outside_dilated_head": total_o,
        "expected": 0,
        "pass": bool(total_z == 0 and total_o == 0),
        "l1_note": "internal_test / official_test rows are masks read AFTER d was fixed, only to verify a safety property; reported separately; nothing depends on them",
    }
    rec = json.loads(out_json.read_text())
    rec["metrics"]["safety_after_fixing"] = json_safe(block)
    rec["metrics"]["protocol_deviation"] = json_safe(PROTOCOL_DEVIATION)
    rec["metrics"]["selection_status"] = (
        "HISTORICAL (P2.5b): `chosen_dilation_px`, `selection` and `table` record how d = 10 was found; superseded by A12 item 5 "
        "(d fixed at 10, see `safety_after_fixing`). No code path chooses d from masks."
    )
    out_json.write_text(json.dumps(rec, indent=2, default=str, ensure_ascii=False) + "\n")
    return block


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/preprocess.yaml")
    ap.add_argument("--stage", choices=["apply", "safety"], required=True)
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    z = cfg["standardize"]["zero_background"]
    assert z["dilation_px"] == FIXED_D and z["enabled"], (
        f"A12 item 5: zero_background must be enabled with dilation_px = {FIXED_D}"
    )
    meta_path = repo_path(cfg["paths"]["metadata_parquet"])
    meta = pd.read_parquet(meta_path)
    out_json = repo_path(cfg["paths"]["metrics_dir"]) / "p2_zeroing.json"
    if a.stage == "safety":
        b = run_safety(cfg, meta, out_json)
        for role, v in b["per_role"].items():
            print(
                f"{role:18s} masks {v['n_masks_checked']:5d} | tumor px zeroed {v['tumor_px_zeroed_written_images']} | outside dilated head {v['tumor_px_outside_dilated_head']}"
            )
        print(
            f"d = {b['fixed_dilation_px']} fixed; total zeroed {b['total_tumor_px_zeroed']}, outside {b['total_tumor_px_outside_dilated_head']} -> {'PASS' if b['pass'] else 'FAIL'}"
        )
        if not b["pass"]:
            sys.exit(2)
        return
    import json

    d_cfg = z["dilation_px"]
    rec = json.loads(out_json.read_text())["metrics"]
    newc = apply_zeroing(meta, cfg)
    meta = meta.drop(columns=[c for c in NEW_COLS if c in meta.columns])
    meta = pd.concat([meta.reset_index(drop=True), newc], axis=1)
    chk = mask_loss_check(meta, cfg)
    if chk["tumor_px_zeroed_total"] != 0:
        print(
            f"===== QUESTION =====\nTASK: P2.5b\nBLOCKER: written zeroed images lose tumor pixels: {chk}\n===================="
        )
        sys.exit(2)
    meta.to_parquet(meta_path, index=False)
    # idempotence on a seeded sample: zeroing a zeroed image changes nothing
    idx = np.random.default_rng(cfg["seed"]).choice(len(meta), 20, replace=False)
    idem = all(
        np.array_equal(
            zero_background(
                g := cv2.imread(str(repo_path("") / meta["processed_z_path"].iat[i]), cv2.IMREAD_GRAYSCALE), d_cfg
            ),
            g,
        )
        for i in idx
    )
    rec2 = dict(
        rec,
        applied={
            "dilation_px": d_cfg,
            "n_written": len(meta),
            "tumor_px_zeroed_check_on_written_images": chk,
            "idempotent_on_sample_of_20": bool(idem),
            "mean_zeroed_px_frac_per_class": {
                c: float(meta.loc[meta["class_code"] == c, "zeroed_px_frac"].mean()) for c in CLASSES
            },
            "max_zeroed_px_frac": float(meta["zeroed_px_frac"].max()),
            "out_images": z["out_images"],
            "image_variant_default": cfg["data"]["image_variant"],
        },
    )
    write_metrics_json(
        out_json,
        run_id=RUN_ID,
        phase=2,
        task="PRE",
        cfg=cfg,
        metrics=rec2,
        split="all_6000",
        artifacts=["data/processed/metadata.parquet", z["out_images"], "reports/figures/p2_zeroing_review.png"],
    )
    if (
        "role" in meta.columns
    ):  # the review figure samples dev images; on a fresh build `splits` has not created roles yet (P7.2)
        from btmri.preprocessing.zeroing_figure import make_figure

        make_figure(meta, cfg)
    else:
        print("review figure skipped: metadata has no `role` column yet (written by `make splits`)")
    print(
        f"wrote {len(meta)} zeroed images to {z['out_images']}; tumor px zeroed {chk['tumor_px_zeroed_total']}; idempotent {idem}"
    )


if __name__ == "__main__":
    main()
