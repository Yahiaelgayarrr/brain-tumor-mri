# Project Plan

Last updated: 2026-12-03 02:00 (Cairo) · Plan version 1.3 (P8a accepted, A28)
Main-work deadline: **2026-12-01** · Final deadline: **2026-12-15**
Schedule note: the original plan started 2026-11-22; Director setup ran 2026-11-23 evening; P0 starts 2026-11-24 afternoon.
All dates below are re-based. The lost time is absorbed by the cut list, never by rigor.

## 1. Timeline
| Phase | Name | Dates | Sub-Director (model / effort) | Builder default effort | Status | Git tag |
|---|---|---|---|---|---|---|
| Setup | Director Steps A–D (charter, plan, decisions, CLAUDE.md, briefs) | Nov 23 | — | — | Done | — |
| P0 | Repo scaffolding, docs, environment check | Nov 24 (PM, ≤ 2 h) | None: Director gives the Claude Code prompt directly | medium | Done ✅ (accepted 2026-11-24) | `p0` |
| P1 | Data acquisition + audit (8 rules, duplicates, shortcut probe) | Nov 24 (evening) – Nov 25 (midday) | Opus 5.5 / high | high for duplicate & probe code, medium otherwise | Done ✅ (accepted 2026-11-25 ~00:20, ~12 h early) | `p1` |
| P2 | Preprocessing, split groups, internal-test, dev folds, clean lists, probes, data loaders | Nov 25 – Nov 26 12:00 (aim: Nov 25 night) | Opus 5.5 / high (raised from medium: leakage-critical splits, D-018/D-019) | high for split/leakage/probe code, medium otherwise | Done ✅ (accepted 2026-11-25 ~21:10, ~15 h early) | `p2` |
| P3 | Classification (Model A) + plane classifier (Model C), calibration, threshold, shortcut checks | Nov 26 – Nov 27 18:08 | Opus 5.5 / high | high for training loop & metrics | Done ✅ (accepted 2026-11-28 ~02:45) | `p3` |
| P4 | Segmentation (Model B) + end-to-end pipeline metrics | Nov 28 – Nov 29 12:00 (aim: Nov 28 night) | Opus 5.5 / high | high for training loop & metrics | Done ✅ (accepted 2026-11-28 ~07:00, ~29 h early) | `p4` |
| P5 | Location logic + Grad-CAM evaluation (+ no-tumor attention) | Nov 28 PM – Nov 29 18:00 (aim: Nov 28 night) | Opus 5.5 / high (raised: XAI metrics define a headline claim) | medium; high for Grad-CAM metrics | Done ✅ (accepted 2026-11-30 ~02:45; +8.5 h vs plan) | `p5` |
| P6 | Inference pipeline, Streamlit app with safety guards (D-020), tests, model release (D-021) | Nov 30 – Nov 30 20:00 | Sonnet 5.5 / high | medium; high for inference parity + inverse mapping | Done ✅ (accepted 2026-11-30 ~21:00; +45 min) | `p6` |
| P7 | Reproduction (data hashes, final-model retrain, released-weights verification) + RESULTS.md + README + v1.0 | Nov 30 night – Dec 1 23:59 | Opus 5.5 / high | high for R2/R4 | Done ✅ (accepted 2026-12-01 ~03:30, main deadline met) | `v1.0` |
| P8a | Engineering: tiered CPU CI + policy-as-code + model contract (D-022); hardened offline CPU container on GHCR with SBOM/provenance (D-023); release v1.1.0 | Dec 1 – Dec 3 (accept by Dec 4 12:00) | Sonnet 5.5 / high | medium; high for CPU env, golden contract, Dockerfile/smoke | Done ✅ (accepted 2026-12-03 ~02:00, ~34 h before the hard stop; A28) | `v1.1.0` |
| P8 | Report, slides, video, defense (+ remaining extras) | Dec 4 – Dec 15 | see §2 P8 table | low–medium | Next: starts Dec 4; brief issued once the five P8 inputs arrive (A28) | `final` |

**Why these model choices:** high effort where a silent error would corrupt every later number
(P1 leakage audit, P3/P4 training and metrics, P7 final evaluation). Medium where the methods are already
fixed by decisions (P2, P5). Sonnet where the work is UI and wiring with low scientific risk (P6).

**Parallelism rule:** while a model trains on the GPU, the Builder writes and unit-tests the next phase's
code (P3 training ↔ P4 code; P4 training ↔ P5 code). Only one GPU job runs at a time.

## 2. Phases and acceptance criteria
Each phase ends with `docs/phases/PHASE_N_REPORT.md`, DEFENSE.md entries (concepts + 8–12 Q&As),
GLOSSARY terms, updated `03_EXPERIMENTS.md` / `06_RUBRIC_MAP.md`, a commit per task and a phase tag.
A phase is **done** only when the Director gives ACCEPT.

### P0 — Scaffolding (Nov 24 PM)
- [ ] Repo layout created: `configs/ data/raw data/processed src/ notebooks/ models/ reports/figures reports/metrics reports/env app/ logs/ docs/ docs/phases/ tests/`
- [ ] `git init`; `.gitignore` excludes `data/`, `models/*.pt`, `logs/`, caches, `kaggle.json`
- [ ] All Director docs installed (charter, plan, decisions, rubric map, CLAUDE.md, skeletons, Phase 1 brief and Sub-Director prompt)
- [ ] Environment check script → `reports/metrics/env_check.json`: torch + CUDA versions, GPU name, compute capability (expect sm_120), AMP matmul test passes, RAM visible to WSL, free disk, library versions
- [ ] Dependency lock (`requirements.txt` without torch pins that could trigger a reinstall + `pip freeze` snapshot)
- [ ] Private GitHub repo `brain-tumor-mri` created and pushed (if `gh` is authenticated)
- [ ] Commit (+ tag `p0` after Director review)
- **Prerequisite for P1 (done by Yahia, not the Builder):** Kaggle API token installed in `~/.kaggle/` with `chmod 600`.

### P1 — Data acquisition + audit (Nov 24 evening – Nov 25 midday)
- [ ] BRISC downloaded to `data/raw/` (WSL filesystem); MD5 manifest saved
- [ ] Counts verified against the paper (6,000 / 5,000 / 1,000; 4,793 segmentation pairs) or discrepancy documented
- [ ] Mapping between `classification_task` and `segmentation_task` images established (same files? same pixels?)
- [ ] Metadata table (one row per image) saved in `data/processed/` with all features from Charter §10, step 1
- [ ] Rubric steps 1–6 each have ≥ 1 figure + JSON; ≥ 7 visualizations total
- [ ] Folder label = filename label for 100% of files, or every conflict listed
- [ ] Duplicate audit: MD5 exact + NCC near-duplicates (64×64, flips + 90° rotations); within-train, within-test, train↔test; counts and %; threshold sweep 0.90–0.995 figure; visual grid of ≥ 20 pairs around the chosen threshold; cluster IDs saved
- [ ] Shortcut probe on raw images: metadata-only model (size, aspect, colour mode, file size, JPEG quality) and 8×8-thumbnail model, grouped CV, balanced accuracy for 4-class and binary
- [ ] `docs/04_DATA_AUDIT.md` filled; `06_RUBRIC_MAP.md` steps 1–6 point to real files

### P2 — Preprocessing + splits + clean test (Nov 25 – Nov 26 12:00) — full contract in `docs/phases/PHASE_2_BRIEF.md`
- [ ] `exclusions.csv` (6 label conflicts + 4 CT-like, D-019); `plane_label_noisy` flag (43 images); exact within-dev duplicates dropped keep-first (`p2_dedup_actions.json`)
- [ ] Standardization pipeline (D-004 as amended) applied to images and masks with the same crop box; crop boxes saved per image; fallback only if contour < 5% or mask loss
- [ ] Mask pixels lost by cropping: 0 (or every exception listed)
- [ ] Before/after figure grid, including failure cases and the 24 brain_frac < 0.20 images
- [ ] Probes re-run on processed images (D-004 amendment): metadata sanity, source-trace probe (criterion ≤ 0.65 binary / ≤ 0.40 4-class), cropped thumbnail baseline; dev grouped CV + one official audit run; never on internal-test; per-image predictions saved
- [ ] Split groups built (D-018): tier-1 ∪ split-grouping NCC threshold chosen in [0.93–0.97] from sweep + visual review ∪ tier-2 if no chaining; largest group ≤ 2% of train
- [ ] `label_conflicts.csv` (6 images) saved and excluded from training, dev, internal-test and clean sets
- [ ] Internal-test (≈ 1,000, one StratifiedGroupKFold fold of official train) saved as `internal_test.csv`; per-class n ≥ 150; class shares within ±2 pp of dev
- [ ] StratifiedGroupKFold (5 folds) on the dev set with split groups; automated tests assert no group spans folds or crosses dev/internal-test; per-fold class % within ±2 pp of overall
- [ ] Clean test tier 1 and tier 2 lists (official test) saved with counts per class × plane (sensitivity analyses, D-007 as amended)
- [ ] Dataloaders + albumentations (image + mask together); augmentation sanity figure
- [ ] Unit tests for leakage assertions pass

### P3 — Classification + plane classifier (Nov 26 – Nov 27)
- [ ] Baselines: shortcut probe (processed images), logistic regression on downsampled pixels, small CNN
- [ ] EfficientNet-B0 vs ResNet50 on the selection fold; imbalance strategies compared (none / class weights / weighted sampler) within D-008 ranges
- [ ] Final model = fold-0 model (D-011); grouped 5-fold CV reports the recipe's mean ± std; bootstrap 95% CIs on test metrics (D-012)
- [ ] Epoch curves (train/val loss and metric), train–val gap table, training-size learning curve (e.g., 10/25/50/100%)
- [ ] Temperature scaling fitted on validation only; ECE before/after; reliability diagram
- [ ] Tumor threshold chosen on validation for the target sensitivity (D-011)
- [ ] Final evaluation on internal-test (headline) + official (paper-comparable, leakage-affected) + official clean-t1/t2: every metric in Charter §9a, per class, per plane; confusion matrices; ROC curves; binary metrics derived from the 4-class output
- [ ] Shortcut checks (A12): scale-only probe baseline row; resolution counterfactual test on internal-test tumor images (flip rate, ΔP(no tumor), CIs); per-class results by original-scale bin where populated
- [ ] Model C (plane classifier): test accuracy + confusion matrix
- [ ] Any result ≥ 99% has a written leakage check in the phase report
- [ ] Every run logged in `03_EXPERIMENTS.md`

### P4 — Segmentation (Nov 28 – Nov 29 AM)
- [ ] U-Net (ResNet34 encoder, ImageNet weights), Dice + BCE, AMP; split consistent with P2 groups
- [ ] Comparison: tumor-only training vs adding no-tumor images with empty masks (D-013)
- [ ] Per-image Dice and IoU (mean, median, per class, per plane) on official + clean test
- [ ] BRISC-comparable metric computed under their stated definition, side by side with ours, or non-comparability explained
- [ ] False-positive rate on no-tumor images (% with any predicted tumor pixels; mean false area)
- [ ] Best / median / worst qualitative figure; epoch curves and train–val gap

### P5 — Location + Grad-CAM evaluation (Nov 29)
- [ ] Location module with unit tests on synthetic masks with known answers: 100% pass
- [ ] Radiological convention test (image left = patient right); sagittal returns "side: not applicable"
- [ ] Location text produced for all test tumor images; spot-check figure
- [ ] Grad-CAM on Model A (test tumor images): pointing-game hit rate + energy inside mask, per class, vs centre-point and uniform baselines
- [ ] Figures: Grad-CAM vs mask overlays, including failure cases

### P6 — Pipeline + app + tests (Nov 30)
- [ ] One inference function (image → result dict) shared by the app and the tests; crop box maps outputs back to the original image
- [ ] Streamlit app shows every Charter §3 output + disclaimer; handles wrong format / unreadable upload gracefully
- [ ] End-to-end test on ≥ 10 test images; output schema test; latency per image on GPU and CPU → JSON
- [ ] Model hosting decided (Git LFS vs release assets), decision record written

### P7 — Reproduction + consolidation (Nov 30 night → Dec 1)
- [ ] Fresh clone + one command (e.g., `make reproduce`) rebuilds data prep, training and evaluation
- [ ] CT screen rebuildable: `ct_scores.parquet` and candidate rankings recomputed from raw and identical; recorded visual verdicts (`configs/ct_review.yaml`) re-applied (A13, P2 Q4)
- [ ] Headline numbers within tolerance of P3–P5 (accuracy ±0.5 pp, Dice ±0.01) or deviation explained
- [ ] Consolidated results table generated from JSON (no hand-typed numbers)
- [ ] README: overview, setup, reproduce, results, limitations, disclaimer
- [ ] All docs consistent; tag `v1.0`

### P8a — Engineering (Dec 1 – Dec 3) — full contract in `docs/phases/PHASE_8A_BRIEF.md`
- [ ] V1 visibility gate → repo public (A27); V2 security settings
- [ ] CI (D-022): test tiers, CPU env (A26), lint, policy-as-code (L1 lint, hygiene, secrets, claims, decision refs), model contract, workflow security, Dependabot, `make ci`
- [ ] Container (D-023): multi-stage, digest-pinned, sha256-verified weights, non-root, offline, read-only; smoke test; size budget; GHCR with SBOM + provenance; vulnerability scan; release automation; public-only jobs skipped while private
- [ ] GPU val parity unchanged (K11); docs (ENGINEERING.md, README, release notes, rubric map, DEFENSE/GLOSSARY); `v1.1.0` after ACCEPT

### P8 — Extras + communication (Dec 4 – Dec 15; dates below shift right by ~2 days, re-planned when the five P8 answers arrive)
| Dates | Work | Sub-Director |
|---|---|---|
| Dec 2–4 | Extras by priority: error analysis (glioma vs meningioma, label-noise candidates) → BDNeuro external test → figshare patient-ID recovery → ablations. BDNeuro-MRI: 72% of its images duplicate the Kaggle composite (arXiv 2611.11793) — screening against all BRISC images is mandatory before use; expect only ~30% to remain. Check whether the patient mapping released with arXiv 2610.00421 can be reused for BRISC patient-ID recovery. | Opus 5.5 / medium (high for the external test) |
| Dec 5–8 | Technical report (every number from JSON) | Opus 5.5 / medium |
| Dec 9–10 | Slides | Sonnet 5.5 / high |
| Dec 11 | Demo video (script + recording) | Sonnet 5.5 / high |
| Dec 12–14 | Defense prep: DEFENSE.md review, 2 timed rehearsals, examiner Q&A drill | Opus 5.5 / medium |
| Dec 15 | Buffer + submission | — |

## 3. Cut list (apply in this order if a phase slips)
1. BDNeuro external test
2. Figshare patient-ID recovery
3. Segmentation input-size ablation / any extra ablation
4. ResNet50 run reduced to the selection fold only (no CV for the losing backbone)
5. Clean test tier 2 (keep tier 1)
6. Training-size learning curve reduced to 3 points

**Never cut:** duplicate/leakage audit, grouped splits, clean test tier 1, the full metric set, test isolation,
documentation, reproducibility, the disclaimer.

## 4. Risk register
| ID | Risk | Likelihood | Impact | Mitigation | Owner |
|---|---|---|---|---|---|
| R1 | Schedule slip | High | High | Cut list; parallel coding during training; daily status check | Director |
| R2 | Same-patient leakage not caught by deduplication | High | High | Two-tier clean test; disclosure; optional patient-ID recovery | P1/P2 |
| R3 | Source shortcut | Medium | High | Standardization + before/after probe | P1/P2 |
| R4 | Crop removes tumor pixels | Medium | High | Mask-pixel-loss check = 0 | P2 |
| R5 | U-Net draws a tumor on healthy brains | Medium | Medium | Empty-mask training option; false-positive metric | P4 |
| R6 | Metric mismatch with BRISC paper | Medium | Medium | Replicate their definition or state non-comparability | P4 |
| R7 | WSL memory limit / dataloader crashes | Medium | Medium | Check `.wslconfig` in P0; tune `num_workers` | P0 |
| R8 | Nondeterminism breaks P7 reproduction | Medium | Low | Seeds, deterministic flags where possible, stated tolerance | P7 |
| R9 | Unverified citations in the report | Medium | Medium | Link-verify each; mark unverified; exclude from report | Director |
| R10 | Model files near GitHub 100 MB limit | Medium | Low | Git LFS or release assets | P6 |

## 5. Working rhythm
- **Per phase:** Director brief → Sub-Director chat → Builder prompts one at a time → verify each SUMMARY → Phase Report → Director ACCEPT / REQUEST FIXES → docs updated → next brief.
- **After each phase:** upload `CLAUDE.md`, `01_PLAN.md`, `02_DECISIONS.md`, `DIRECTOR_STATE.md` to the claude.ai Project.
- **Daily:** each Director response starts with status vs these dates.

## 6. Status log
| Date | Event |
|---|---|
| 2026-11-23 | Director session started; dates re-based (−1 day); Steps A–D delivered (charter, plan, decisions, rubric map, CLAUDE.md, skeletons, P0 prompt, Phase 1 brief + Sub-Director prompt); literature verified |
| 2026-11-24 | Docs packaged by Director with amendments A1–A6 applied; P0 started (afternoon) |
| 2026-11-24 | P0 accepted (commit 3824139 + env provenance fix, tag p0); amendment A7 (project .venv); P1 starts |
| 2026-11-24 | P1 escalation: 56.6% of official test has a train near-duplicate → D-018 internal grouped hold-out as headline test (amendment A8) |
| 2026-11-25 | P1 accepted (~00:20; tag p1 had been pushed before review — ratified); amendment A9: D-004 fallback + shortcut criterion, D-018 correction + cluster bootstrap, D-019 exclusions/label policy, CLAUDE.md acceptance rule; PHASE_2_BRIEF issued |
| 2026-11-25 | P2 escalations: A10/A11 CT exclusion (67 images), A12 resolution fingerprint → criterion redefined, residual documented, counterfactual test + Downscale aug in P3 |
| 2026-11-25 | P2 accepted (~21:10); A13: A12 wording fix, outlier share 6.96% accepted as justified, CT-screen rebuild → P7, FLAIR check stays P8; PHASE_3_BRIEF issued |
| 2026-11-26 | A14: scale-only probe once on internal-test (fitted on fold-0 train); bootstrap clusters = split_group_all for official/clean |
| 2026-12-03 | P8a accepted (~02:00, A28): CI green on main with no secrets, every policy check has a failing-case test, model contract golden Δ 5.96e-6 in CI, hardened offline CPU image on GHCR (public) with SBOM + max provenance + verified attestation, K11 GPU val parity exact, K12 780/784 = P6; repo public. Tag v1.1.0 on the acceptance merge commit → tag run publishes image + release. D-021/D-022/D-023 outcomes; CLAUDE.md §3/§9 (PR flow on protected main, allowlist and evasion rules) |
| 2026-12-01 | A27 (~05:45): repo goes public in P8a after the V1 gate (full-history secret/data scan, licences, AI-assistance statement, AMIT OK); Yahia flips; public-repo jobs (CodeQL, attestations, Scorecard) active. Director handover prompt written (new Director session) |
| 2026-12-01 | A26 (~05:30): Yahia puts report/slides/video on hold and starts P8a engineering (CI + container); D-022, D-023, CLAUDE.md §3 A26 exception, PHASE_8A_BRIEF + Sub-Director prompt issued; tag v1.1.0 replaces v1.1 |
| 2026-12-01 | v1.0 tagged + released (2f69662); A25: docs-only patch v1.0.1 (final release notes/report status), archive from v1.0.1 |
| 2026-12-01 | P7 accepted (~03:30): data byte-identical, retrain bit-identical, released weights reproduce 18/18 prediction sets, make reproduce 59 min; v1.0; MAIN DEADLINE MET; A24 |
| 2026-11-30 | P6 accepted (~21:00): exact val parity at evaluated batch sizes, guard t = 0.30 (FW 4.5%), latency GPU 160 ms; models-v1 released; A23 |
| 2026-11-30 | A21 rotation guard redesign; A22 P6 local decisions accepted (evaluated batch sizes, CPU fp32 note); P6 ETA Dec 1 ~01:00; PHASE_7_BRIEF pre-issued |
| 2026-11-30 | P5 accepted (~02:45): location agreement 0.908 (all three), Grad-CAM beats baselines overall (pituitary below centre), orientation shortcut measured on val; A18–A20; D-020 app guards, D-021 model hosting; PHASE_6_BRIEF issued |
| 2026-11-28 | P4 accepted (~07:00): seg Dice 0.861 internal, healthy-brain false masks 2/200, pipeline useful 95.9%; A17: D-013 outcome (BCE, + empty, min-area 42), D-008 wording; PHASE_5_BRIEF issued |
| 2026-11-28 | P3 accepted (~02:45): internal-test macro-F1 0.971 [0.958, 0.983], official 0.970, counterfactual 0 flips; A16: L8 scope, L9 one Builder session, D-018 outcome note; PHASE_4_BRIEF issued |
| 2026-11-27 | A15: D-011 threshold rule corrected on val evidence (P(tumor) ≥ 0.5 primary; argmax + pre-registered t as secondary rows); P3 report expected ~21:00 (≈ 3 h past 18:00, within buffer) |
