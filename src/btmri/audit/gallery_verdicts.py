"""P1.6 step 0: record the Sub-Director's visual verdicts on the outlier gallery.
``python -m btmri.audit.gallery_verdicts`` edits two existing JSONs in place (idempotent, nothing else changes):

* ``reports/metrics/p1_outlier_gallery.json``  -> ``metrics.tiles[i].visual_verdict`` filled for all 36 tiles;
* ``reports/metrics/p1_outliers.json``         -> ``metrics.recommended_p2_actions`` extended (no key removed).

Why a script and not a hand edit: ``btmri.audit.outliers`` re-creates both files with ``visual_verdict = null`` every time
``make audit`` runs, so the verdicts must be re-applied by code after it, otherwise a rebuild would silently lose them.
The verdict TEXT is the Sub-Director's visual impression (looking at ``p1_outlier_gallery.png``); this module only stores it.
"""

from __future__ import annotations

import json

from btmri.utils.metrics_io import repo_path

GALLERY_JSON = "reports/metrics/p1_outlier_gallery.json"
OUTLIERS_JSON = "reports/metrics/p1_outliers.json"
VERDICT_BY = "Sub-Director (visual review of reports/figures/p1_outlier_gallery.png), recorded in P1.6"

_RESCALED = (
    "genuine MRI; the same meningioma slice at 4 resolutions (rescaled copies across train/test; already clustered)"
)
_LOWRES = "genuine MRI; low-res / high-contrast / saturated; handled by D-004 standardization"
_NARROW = (
    "genuine MRI; narrow-frame vertex/orbit-level slice (brain_frac 0.11-0.13); D-004 crop fallback (<30% -> full image) "
    "would keep the black frame - P2 must check"
)

VERDICTS: dict[str, str] = {
    "O27": (
        "appears to be a CT scan, not MRI (flat grey brain, thick uniformly white skull, homogeneous lesion) - content outside "
        "dataset definition; recommend exclusion - Director decision (phase-end escalation)"
    ),
    **{f"O{i}": _RESCALED for i in (1, 4, 6, 12, 13, 18, 21, 22)},
    "O9": "FLAIR-like appearance - possibly not T1-CE; flag only",
    **{
        f"O{i}": (
            "no-tumor: appears non-contrast T1 / FLAIR-like - possible sequence-level shortcut (RF-1); "
            "visual impression, not confirmed"
        )
        for i in (11, 35, 36)
    },
    "O23": _NARROW + "; labelled coronal but appears axial (plane-label doubt, cf. E-1)",
    "O24": _NARROW,
    "O25": _NARROW,
    "O26": _NARROW + "; labelled coronal but appears axial (plane-label doubt, cf. E-1)",
    **{f"O{i}": _LOWRES for i in (2, 3, 5, 7, 8, 10, 14, 15, 16, 17, 28)},
    **{f"O{i}": _LOWRES + "; another train<->test copy" for i in (19, 20)},
    **{f"O{i}": "typical" for i in range(29, 35)},
}
VERDICTS["O1"] = _RESCALED + "; O1 has burned-in text annotations"

P2_ACTIONS_UPDATE = {
    "content_outliers": (
        "gallery verdicts recorded (P1.6, visual): O27 / cluster c00260 (train_01303, train_01384, test_00261, test_00314) appears "
        "to be a CT scan -> recommend exclusion, Director decision at phase end; O9 FLAIR-like (flag only); O11, O35, O36 no-tumor "
        "images look non-contrast T1/FLAIR-like (possible sequence shortcut, RF-1, unconfirmed); O23-O26 narrow-frame slices, "
        "O23/O26 plane-label doubt, D-004 crop fallback must be checked in P2; all other flagged images are genuine MRI "
        "(rescaled train<->test copies already clustered, or low-res/saturated, handled by D-004). None removed in P1."
    ),
    "ct_candidate_cluster_c00260": (
        "recommend exclusion from training/dev/internal-test/clean sets if the Director agrees; "
        "not applied in P1 (nothing is removed in P1)"
    ),
    "narrow_frame_slices": "P2 must test the D-004 crop fallback (<30% brain -> full image) on O23-O26 (it keeps the black frame)",
    "possible_sequence_shortcut": "O11, O35, O36 (no-tumor, T1/FLAIR-like): P2 to check sequence-level look of no-tumor class (RF-1)",
}


def apply(gallery: dict, outliers: dict) -> tuple[dict, dict]:
    """Return both records with verdicts / actions filled. Asserts every tile gets exactly one verdict."""
    tiles = gallery["metrics"]["tiles"]
    ids = {t["id"] for t in tiles}
    assert ids == set(VERDICTS), f"verdict ids differ from tiles: {sorted(ids ^ set(VERDICTS))}"
    for t in tiles:
        t["visual_verdict"] = VERDICTS[t["id"]]
    gallery["metrics"]["visual_verdict_by"] = VERDICT_BY
    gallery["metrics"]["visual_verdict_instructions"] = "filled by the Sub-Director in P1.6 (see visual_verdict_by)"
    acts = outliers["metrics"]["recommended_p2_actions"]
    before = set(acts)
    acts.update(P2_ACTIONS_UPDATE)
    assert before <= set(acts), "no recommended action may be removed"
    return gallery, outliers


DOC = "docs/04_DATA_AUDIT.md"
D_START, D_END = "<!-- p1.6-gallery:start -->", "<!-- p1.6-gallery:end -->"
PENDING = (
    "*Figure `reports/figures/p1_outlier_gallery.png`: 36 numbered tiles #O1–#O36 in sections (a)–(e); **visual verdict pending** "
    "(Sub-Director fills `visual_verdict` in `p1_outlier_gallery.json`).*"
)


def verdict_table_md(gallery: dict) -> str:
    """Markdown block: caption + one row per tile (id, file, class/plane, why shown, verdict), generated from the JSON."""
    rows = [
        "| tile | image | class / plane | size | why shown | visual verdict (Sub-Director) |",
        "|---|---|---|---|---|---|",
    ]
    for t in gallery["metrics"]["tiles"]:
        rows.append(
            f"| #{t['id']} | `{t['basename']}` | {t['class']} / {t['plane']} | {t['width']}×{t['height']} | {t['reason']} | {t['visual_verdict']} |"
        )
    return (
        f"{D_START}\n*Figure `reports/figures/p1_outlier_gallery.png`: 36 numbered tiles #O1–#O36 in sections (a)–(e) "
        f"({gallery['metrics']['sections']['a']}; (b) {gallery['metrics']['sections']['b']}; (c) {gallery['metrics']['sections']['c']}; "
        f"(d) {gallery['metrics']['sections']['d']}; (e) {gallery['metrics']['sections']['e']}).*\n\n"
        f"**Visual verdicts** (Sub-Director, looking at the gallery; recorded in P1.6; source: `{GALLERY_JSON}` → `metrics.tiles[].visual_verdict`; "
        f"these are visual impressions, not confirmed by any metadata). Nothing is removed in P1; the CT candidate is escalated to the Director "
        f"at phase end.\n\n" + "\n".join(rows) + f"\n{D_END}"
    )


def update_doc(gallery: dict) -> None:
    """Replace the 'verdict pending' caption (first run) or the generated block (re-runs) in 04_DATA_AUDIT §4."""
    path = repo_path(DOC)
    t = path.read_text()
    block = verdict_table_md(gallery)
    if D_START in t:
        a, b = t.index(D_START), t.index(D_END) + len(D_END)
        t = t[:a] + block + t[b:]
    else:
        assert PENDING in t, "pending caption not found in 04_DATA_AUDIT"
        t = t.replace(PENDING, block, 1)
    path.write_text(t)


def main() -> None:
    gp, op = repo_path(GALLERY_JSON), repo_path(OUTLIERS_JSON)
    g, o = json.loads(gp.read_text()), json.loads(op.read_text())
    g, o = apply(g, o)
    for p, rec in ((gp, g), (op, o)):
        p.write_text(json.dumps(rec, indent=2, default=str, ensure_ascii=False) + "\n")
    update_doc(g)
    print(
        f"verdicts written for {len(g['metrics']['tiles'])} tiles; recommended_p2_actions keys: {sorted(o['metrics']['recommended_p2_actions'])}"
    )


if __name__ == "__main__":
    main()
