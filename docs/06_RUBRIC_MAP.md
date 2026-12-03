# Rubric Map — "Rules for Data Preprocessing" → image data → evidence

Rationale for the mapping: D-003. Paths are the planned names; the Builder must use them exactly.
Status: Planned / Done (+ commit) / N/A (with reason). "Demo" = labelled demonstration on tabular metadata,
not a pipeline action.

## Step 1 — Load & explore
| Rubric requirement | Image-data equivalent | Evidence | Phase | Status |
|---|---|---|---|---|
| Load data | Index all files into a per-image metadata table; verify against manifest sha256 and paper counts | `data/processed/metadata.parquet`; `reports/metrics/p1_dataset_summary.json` | P1 | Done (P1.1 5a9ba02, P1.2 efa1e03) |
| Shape / types / summary stats | Columns + dtypes; describe() of numeric features (H, W, aspect, channels, file size, mean/std intensity, brain-area fraction, mask area) | `p1_metadata_describe.json`; 04_DATA_AUDIT §1 table | P1 | Done (P1.2 efa1e03) |
| Inspect samples | Grid per class × plane; mask overlays | `reports/figures/p1_sample_grid_class_plane.png`, `p1_sample_masks_overlay.png` | P1 | Done (P1.2 efa1e03) |
| Detect type mismatches | RGB-stored grayscale (identical channels?), colour mode, file format vs extension, folder label vs filename label, plane-code validity, image/mask size mismatch | `p1_type_checks.json` | P1 | Done (P1.2 efa1e03) |

## Step 2 — Duplicates
| Rubric requirement | Image-data equivalent | Evidence | Phase | Status |
|---|---|---|---|---|
| Detect on all columns/keys | Exact: sha256/MD5. Near: NCC 64×64 with 8 dihedral transforms (D-005); tier-2 CNN-embedding neighbours | `p1_duplicates_exact.json`, `p1_duplicates_near.json`, `p2_duplicates_tier2.json` | P1, P2 | Done (P2.3 fef5a73, P2.3b ae2e51d final split groups; P1.3 2ec981f, P1.3b ede9496) |
| Report count & % | Within-train, within-test, train↔test; per class and plane; threshold sweep 0.90–0.995 | `p1_dup_threshold_sweep.png`, `p1_dup_pairs_random.png`; 04_DATA_AUDIT §2 table | P1 | Done (P1.3 2ec981f, P1.3b ede9496, P1.3c 3c1ada9) |
| Drop (keep first/last) | Within-split duplicates: keep first by index; train↔test: test images kept in the official row and handled by the clean lists (clean-t1 / clean-t2: no look-alike in official train, D-007), not dropped | `p2_dedup_actions.json`; `p2_splits.json` (clean-list tables), `data/processed/clean_test_t1.csv`, `clean_test_t2.csv` | P2 | Done (P2.1 ec5fcd6; refreshed P2.1b 2b5be21; clean lists P2.4 af9af4a) |
| Investigate causes | Flip/rotation vs identical; classes/planes involved; source overlap; classification vs segmentation copies mapped (not counted) | `p1_dup_pairs_boundary.png`, `p1_dup_causes.json` | P1 | Done (P1.3 2ec981f, P1.3b ede9496) |

## Step 3 — Missing values
| Rubric requirement | Image-data equivalent | Evidence | Phase | Status |
|---|---|---|---|---|
| % missing per column | Metadata table missingness; image issues: unreadable/corrupt, tumor image without mask, mask without image, empty mask, non-binary mask values, size-mismatched mask, label conflict | `p1_missing_summary.json`; `p1_missing_heatmap.png` | P1 | Done (P1.4 d2fac4a) |
| Delete if < 5% | Drop affected images if < 5% per category; list each | `p2_missing_actions.json` | P2 | Done (P2.1 ec5fcd6; refreshed P2.1b 2b5be21) |
| Impute (mean/median/mode, KNN) | Demo: 10% MCAR on numeric metadata → mean vs median vs KNN, RMSE compared | `p1_imputation_demo.json`, `p1_imputation_demo.png` | P1 | Done (P1.4 d2fac4a) |
| Compare techniques | Demo table above; for real mask issues (if any): repair (nearest resize) vs drop | 04_DATA_AUDIT §3 | P1 | Done (P1.4 d2fac4a) |

## Step 4 — Outliers
| Rubric requirement | Image-data equivalent | Evidence | Phase | Status |
|---|---|---|---|---|
| Z-score (> 3) | On metadata features (size, aspect, brightness, contrast, brain fraction, mask area %) | `p1_outliers.json` (per feature, per method) | P1 | Done (P1.4 d2fac4a) |
| IQR (1.5×IQR) | Same features | `p1_outliers.json` | P1 | Done (P1.4 d2fac4a) |
| Isolation Forest | Multivariate on same features | `p1_outliers.json`; `p1_outlier_scatter_iforest.png` | P1 | Done (P1.4 d2fac4a) |
| Boxplots / scatter | Per feature by class | `p1_outlier_boxplots.png`; `p1_outlier_gallery.png` (flagged images viewed) | P1 | Done (P1.4 d2fac4a) |
| Remove / cap / transform | Transform via standardization (D-004); remove only corrupt/non-brain images | `p2_outliers_after.json`; `p2_outliers_before_after.png` | P2 | Done (P2.6 97ad768) |
| Retain < 5% outliers | Flagged share after preprocessing < 5% (or justified) | `p2_outliers_after.json` | P2 | Done (justified: 6.96% ≥ 2 methods, see p2_outliers_after.json verdict) (P2.6 97ad768; P2.7 8229411) |
| (Image-specific) extreme mask areas | Tiny/huge masks per class | `p1_mask_area_hist.png` | P1 | Done (P1.4 d2fac4a) |

## Step 5 — Visualizations (≥ 7 required; 10 planned)
| # | Type | Evidence | Phase | Status |
|---|---|---|---|---|
| 1 | Univariate hist/KDE | `p1_hist_kde_features.png` | P1 | Done (P1.5 6786b75) |
| 2 | Bivariate scatter | `p1_scatter_size_brightness.png` | P1 | Done (P1.5 6786b75) |
| 3 | Correlation heatmap | `p1_corr_heatmap.png` | P1 | Done (P1.5 6786b75) |
| 4 | Multivariate pairplot | `p1_pairplot_by_class.png` | P1 | Done (P1.5 6786b75) |
| 5 | Class balance bars (class × split, class × plane) | `p1_class_balance_bars.png` | P1 | Done (P1.5 6786b75) |
| 6 | Missing heatmap | `p1_missing_heatmap.png` | P1 | Done (P1.4 d2fac4a) |
| 7 | Outlier boxplots | `p1_outlier_boxplots.png` | P1 | Done (P1.4 d2fac4a) |
| 8 | Duplicate flags (pair grid) | `p1_dup_pairs_boundary.png` | P1 | Done (P1.3 2ec981f) |
| 9 | Mask area distribution | `p1_mask_area_hist.png` | P1 | Done (P1.4 d2fac4a) |
| 10 | Tumor centroid heatmap per class | `p1_mask_centroid_heatmap.png` | P1 | Done (P1.5 6786b75) |

## Step 6 — Imbalance
| Rubric requirement | Image-data equivalent | Evidence | Phase | Status |
|---|---|---|---|---|
| Check class % (70/30 rule) | 4-class: 22.9/26.6/29.1/21.3% train → balanced. Binary: 78.7/21.3 train, 86/14 test → imbalanced. Pixel level: tumor fraction per image | `p1_class_balance.json`; `p1_pixel_balance.json`, `p1_pixel_balance.png` | P1 | Done (P1.5 6786b75) |
| Handle (SMOTE/undersampling/ADASYN/class weights) | Images: none vs class-weighted CE vs WeightedRandomSampler (D-008); threshold (D-011); pixel level: Dice + BCE vs plain BCE compared on fold 0 (P4); plain BCE + empty-mask training selected by pre-registered rule (D-013/A17); evidence p4_loss_ablation.json, p4_trainset_comparison.json. SMOTE/ADASYN on shortcut-probe tabular features (valid use) | `p3_imbalance_comparison.json`; `p1_probe_smote.json`; `p4_loss_ablation.json`, `p4_trainset_comparison.json` (pixel level) | P1, P3, P4 | P1 part (`p1_probe_smote.json`): Done (P1.6 61eaa26); P3 part (`p3_imbalance_comparison.json`): Done (P3.3 b033f21); P4 part (`p4_loss_ablation.json`, `p4_trainset_comparison.json`): Done (P4.2 fe4dbd9) |
| Visualize before/after | Samples seen per class per epoch; probe class counts before/after SMOTE | `p3_imbalance_before_after.png`; `p1_probe_smote_before_after.png` | P1, P3 | P1 part (`p1_probe_smote_before_after.png`): Done (P1.6 61eaa26); P3 part (`p3_imbalance_before_after.png`): Done (P3.3 b033f21) |

## Step 7 — Over/underfitting
| Rubric requirement | Image-data equivalent | Evidence | Phase | Status |
|---|---|---|---|---|
| Train/test gap | Train vs val gap (test never used for this) per model | `p3_train_val_gap.json/.png`; `p4_train_val_gap.json/.png` (segmenter, P4.3) | P3, P4 | P3 part (`p3_train_val_gap.json/.png`): Done (P3.4 c7f9101); P4 part (`p4_train_val_gap.json/.png`): Done (P4.3 c62b54d) |
| Cross-validation | Grouped 5-fold CV of the chosen recipe | `p3_cv5_<model>.json` | P3 | Done (P3.5 071699f; `p3_cv5_resnet50.json`) |
| Learning curves | Epoch curves; training-size curve (10/25/50/100%) | `p3_learning_curve_epochs.png`, `p3_learning_curve_size.png`, `p4_learning_curve_epochs.png` (segmenter, P4.3; Dice+BCE early-stop numbers `p4_epoch_curves.json`) | P3, P4 | P3 part (`p3_learning_curve_epochs.png`, `p3_learning_curve_size.png`): Done (P3.4 c7f9101); P4 part (`p4_learning_curve_epochs.png`): Done (P4.3 c62b54d) |
| Regularization (L1/L2, dropout, pruning) | L2 = weight decay; dropout before head; augmentation; early stopping; label smoothing. "Pruning" (trees) → early stopping as the neural-net analogue, stated | `p3_regularization_ablation.json` (aug vs no-aug at minimum) | P3 | Done (P3.4 c7f9101) |
| Add complexity if underfitting | Baseline ladder → small CNN → B0 → R50 | `p3_baseline_vs_final.json` | P3 | Done (P3.6 4d03cea runs, 0975947 summaries); fold-0 val ladder `p3_baselines.json` (P3.2 b1b76ca) |

## Step 8 — Metrics
| Rubric requirement | Image-data equivalent | Evidence | Phase | Status |
|---|---|---|---|---|
| Accuracy, precision, recall, F1, ROC-AUC | Full panel on the D-018/D-012 test sets — internal-test (headline), official (paper-comparable, leakage-affected), clean-t1, clean-t2 — per class, per plane, bootstrap CIs | `p3_eval_<testset>.json` with testset ∈ {internal_test, official, clean_t1, clean_t2}; official labelled "paper-comparable, leakage-affected" | P3 | Done (P3.6 4d03cea runs, 0975947 summaries) |
| Confusion matrix / ROC curve | Counts + normalized; per-class ROC; binary ROC + PR | `p3_cm_<testset>.png`, `p3_roc_<testset>.png` (testset as above), `p3_pr_binary.png` | P3 | Done (P3.6 4d03cea runs, 0975947 summaries) |
| Baseline vs final | Ladder table | `p3_baseline_vs_final.json` | P3 | Done (P3.6 4d03cea runs, 0975947 summaries); val baselines `p3_baselines.json` (P3.2 b1b76ca) |
| (Added) Calibration | ECE before/after temperature scaling; reliability diagram | `p3_calibration.json`, `p3_reliability.png` | P3 | Val part: Done (P3.5 2aeb4f6; fold-0 val `p3_calibration.json`, `p3_reliability.png`); test-set ECE: Done (P3.6 4d03cea runs, 0975947 summaries; `p3_eval_<testset>.json` → ece) |
| (Added) Dice / IoU | Per image, per class/plane; BRISC-comparable weighted mIoU; no-tumor FP rate | `p4_seg_metrics.json`, `p4_qualitative.png`, `p4_brisc_comparison.json`, `p4_pipeline_metrics.json`; also `p4_seg_eval_<testset>.json`, `p4_brisc_comparison.json`, `p4_seg_headline_table.md`, `p4_dice_by_class_plane.png`, `p4_notumor_fp.png` (produced in P4.4, code 0b3ef37) | P4 | Done (P4.4 7a55d93; pipeline P4.5 541fd3f) |
| (Added) Plane classifier | Accuracy, macro-F1, CM | `p3_plane_eval.json`, `p3_plane_cm.png` | P3 | Val part: Done (P3.5 071699f; `p3_plane_eval.json`, `p3_plane_cm_val.png`); test part: Done (P3.6 4d03cea runs, 0975947 summaries; `p3_plane_eval.json` → sections, `p3_plane_cm.png`) |
| (Added) Grad-CAM vs masks | Pointing game, energy-in-mask vs baselines | `p5_gradcam_eval.json`, `p5_gradcam_overlays.png` | P5 | Done (P5.5 4be81ac; `p5_gradcam_eval.json`, `p5_notumor_attention.json`, `p5_gradcam_overlays.png`, `p5_gradcam_vs_baselines.png`, `p5_notumor_attention.png`; primary row layer4 bf16; randomized-weights sanity check deferred to P8) |
| (Added) Latency | ms per image on GPU and CPU (D-012) | `p6_latency.json` | P6 | Done (P6.4 7bbd5d3; run P6-APP-003, code 06bd725) |
| (Added) Consolidated | Final table from all JSON | `p7_final_results.json` | P7 | Done (P7.6-fix1, commit 1e30541; `p7_final_results.json`, `docs/RESULTS.md`) |

P1.7 additions (not rubric rows): `p1_probe_error_analysis.json` (why the header probes miss part of the test meningioma) and `p1_reproducibility_check.json` (P1 chain rebuilt from `data/raw`, metrics identical) — produced in P1.7.

P2.5c additions (not rubric rows; shortcut-probe evidence): `p2_probe_cv.json` (A12 criterion `criterion_a12`, `residual_shortcut`), `p2_probe_test_audit.json` + `p2_probe_predictions_official.parquet` (official audit, 24 audit probes, logged in 03_EXPERIMENTS), `p2_probe_comparison.json` + `p2_probe_comparison.png` (P1 vs P2, official columns), `p2_zeroing.json` (`safety_after_fixing`, `protocol_deviation`) — Done (P2.5c 68914a9).

P2.6b + P2.6b-fix1 additions (not rubric rows; A12 evidence): `p2_counterfactual_validity.json` (run P2-PRB-008, raw-space counterfactual validity on dev), `p2_resolution_reference.json` (dev-only resolution reference, run P2-PRE-007), `p2_loader_smoke.json` (P2-SPL-008), `p2_augmentation_pairs.png` (redrawn), `p2_resolution_counterfactual_examples.png` — Done (P2.6b f692f32; fix1 92bbd2d).

P2.7 additions (not rubric rows): `p2_reproducibility_check.json` (run P2-REP-001: the P2 chain rebuilt from `data/raw` with `make p2-reproduce`, every P2 JSON `metrics` section compared with the committed version, split / exclusion file hashes compared) and `scripts/p2_report_tables.py` (generates the Results table of `docs/phases/PHASE_2_REPORT.md`) — 8229411. The Step-8 rows above already name the four test sets internal-test / official / clean-t1 / clean-t2 (confirmed in P2.7).

P3.7 audit (phase-final): every P3 row or P3 part of steps 6–8 above is Done with its commit. Parts that belong to P4, P5 and P7 stay Planned (they are still to be done, so not N/A). Added evidence (not a rubric row): `p3_eval_official.json` → leakage_by_partner_location and `p3_report_facts.json` (P3.7, see `docs/phases/PHASE_3_REPORT.md`).

## Engineering (extra)
Phase 8a (`docs/phases/PHASE_8A_BRIEF.md`; D-022, D-023). Not a rubric requirement: evidence that the project checks itself.
A row is added only when its item is Done; the full item list (C1–C7, V1–V2, K1–K12) is in the Brief.
The checks run locally through `make ci`; the CI workflow that runs them on push is item C3.

| ID | Item | Evidence | Status |
|---|---|---|---|
| V1 | Pre-publication gate before the repository went public (A27) | `docs/phases/PHASE_8A_LOG.md` (V1 gate and the P8a.3 addendum), `reports/metrics/p8a_engineering.json` → v1_gate (verdict as measured, before Yahia's decision on item c), p8a3_ci.v2_settings.visibility | Done (P8a.2b a04f88f; item c accepted by Yahia, public since 2026-12-01) |
| C1 | Test tiers (unit / models / data / gpu), strict markers | `tests/conftest.py`, `pyproject.toml`, `reports/metrics/p8a_engineering.json` → test_tiers, clean_room_unit | Done (P8a.1 9920fb1) |
| C2 | CPU environment from the `.venv` snapshot + drift check | `requirements/venv-freeze.txt`, `requirements/ci-cpu.txt`, `scripts/ci/gen_ci_requirements.py`, `scripts/ci/check_ci_requirements.py`, `scripts/ci/check_cpu_env.py` | Done (P8a.1 9920fb1) |
| C3 | `ci.yml` on push and pull request: lint, policy, tests, workflow security, one aggregate check (the model-contract job joins with C5) | `Makefile`, `scripts/ci/setup_ci_env.sh`, `scripts/ci/test_summary.py`, `reports/metrics/p8a_engineering.json` → p8a3_ci (run URLs, job times, CPU environment, zizmor and actionlint lines) | Done (P8a.3 367eef5) |
| C4a | L1 test-isolation lint with allowlist | `scripts/ci/policy/policy_l1.py`, `configs/policy/l1_allowlist.yaml`, `tests/policy/test_policy_l1.py`, `reports/metrics/p8a_engineering.json` → p8a2_policy.l1_isolation | Done (P8a.2 0c01bd4) |
| C4b | Repository hygiene: tracked files and full history | `scripts/ci/policy/policy_hygiene.py`, `tests/policy/test_policy_hygiene.py`, `reports/metrics/p8a_engineering.json` → p8a2_policy.hygiene_head, p8a2_policy.hygiene_history | Done (P8a.2 0c01bd4) |
| C4c | Secret scan of the full history (gitleaks image pinned by digest) | `scripts/ci/policy/policy_secrets.py`, `tests/policy/test_policy_secrets.py`, `reports/metrics/p8a_engineering.json` → p8a2_policy.secrets | Done (P8a.2 0c01bd4) |
| C4d | Claims integrity (RESULTS↔JSON, `check_docs` strict, listed local-only paths) | `scripts/ci/policy/policy_claims.py`, `configs/policy/local_only_paths.yaml`, `tests/policy/test_policy_claims.py`, `reports/metrics/p8a_engineering.json` → p8a2_policy.claims, p8a2_claims_clean_clone | Done (P8a.2 0c01bd4) |
| C4e | Decision references exist | `scripts/ci/policy/policy_decisions.py`, `tests/policy/test_policy_decisions.py`, `reports/metrics/p8a_engineering.json` → p8a2_policy.decision_refs | Done (P8a.2 0c01bd4) |
| C6 | Dependabot: GitHub Actions and Python, weekly, grouped, 7-day cooldown, torch family ignored and Docker (python and uv base images; python stays on 3.11) | `docs/phases/PHASE_8A_LOG.md` (configuration, handling, first pull request), `reports/metrics/p8a_engineering.json` → p8a3_ci.pull_requests, p8a3_ci.failed_runs | Done (P8a.3 739e2da; Docker entry P8a.5 a8837ee) |
| C5 | Model contract on synthetic inputs: schema, determinism, golden file (probabilities atol 1e-3, mask Dice >= 0.99), guard behaviour, weights from Hugging Face at the pinned revision with sha256 verified; CI job `model-contract` | `src/btmri/contract/`, `scripts/ci/make_golden.py`, `tests/golden/contract_v1.json`, `tests/contract/`, `.github/workflows/ci.yml`, `reports/metrics/p8a_engineering.json` → p8a4_contract_golden, p8a4_contract_local, p8a4_contract_ci (cases, largest deviation, smallest Dice, job time) | Done (P8a.4 059df22) |
| C7 | Local parity: `make ci` runs the CI jobs (ci-env, lint, policy, secrets-scan, workflow-lint, unit tests, contract) | `Makefile` (CI_STEPS, `contract`), `docs/phases/PHASE_8A_LOG.md` (P8a.4: `make ci` green locally, CI green on the pull request) | Done (P8a.4 059df22) |
| V2 | Repository settings: secret scanning, push protection, Dependabot alerts, private vulnerability reporting, `SECURITY.md`, ruleset on `main` requiring `all-green` | `reports/metrics/p8a_engineering.json` → p8a3_ci.v2_settings (before the ruleset), p8a4_v2_ruleset (ruleset 28506312: active, pull request required, check `all-green`, no bypass); `docs/phases/PHASE_8A_LOG.md` | Done (settings P8a.3 367eef5; ruleset by Yahiaelgayarrr 2026-12-01, read back P8a.4) |
| K1 | Multi-stage Dockerfile: bases pinned by tag and digest, runtime requirements installed with `--require-hashes` (no `--no-deps`), weights stage that fails on a sha256 mismatch (negative proof), no compiler, `uv` or `git` in runtime, `.dockerignore` allowlist; build from `git archive HEAD` | `Dockerfile`, `.dockerignore`, `requirements/runtime-cpu.txt`, `configs/ci/runtime_roots.yaml`, `scripts/docker/build.sh`, `scripts/docker/negative_weights_check.sh`, `reports/metrics/p8a_engineering.json` → p8a5_base_images, p8a5_requirements, p8a5_negative_weights_check, p8a5_buildkit_check, p8a5_build_times | Done (P8a.5 2581372) |
| K2 | Hardening: uid 1000, `PORT`, Streamlit headless, healthcheck without curl, runs under `--read-only --tmpfs /tmp --cap-drop ALL --security-opt no-new-privileges` | `Dockerfile`, `scripts/docker/smoke.sh`, `reports/metrics/p8a_engineering.json` → p8a5_container.hardening, p8a5_container.cold_start | Done (P8a.5 2581372) |
| K3 | Offline by design: `HF_HUB_OFFLINE=1`, smoke test passes with `--network none`, privacy statement | `docs/DOCKER.md` (Privacy), `scripts/docker/smoke.sh`, `reports/metrics/p8a_engineering.json` → p8a5_container.hardening.outbound_blocked | Done (P8a.5 2581372) |
| K4 | Provenance surface: OCI and `io.btmri.*` labels generated from the config files; labels = `btmri about` = `configs/models.yaml` | `scripts/docker/labels.py`, `scripts/docker/check_labels.py`, `docs/DOCKER.md`, `reports/metrics/p8a_engineering.json` → p8a5_container.labels, p8a5_container.about_build | Done (P8a.5 2581372; CLI and About panel P8a.4) |
| K5 | Smoke test script used locally and in CI: K2 flags, `--network none`, healthy, uid, golden file through the CLI, contents, latency | `scripts/docker/smoke.sh`, `.github/workflows/docker.yml` (job `build, smoke, scan`), `reports/metrics/p8a_engineering.json` → p8a6_smoke_ci, p8a6_smoke_local, p8a5_container | Done (P8a.6 364ec8b) |
| K6 | Size budget enforced in CI (layer sum against `configs/docker_budget.yaml`; both measures recorded) | `scripts/docker/size_budget.py`, `configs/docker_budget.yaml`, `reports/metrics/p8a_engineering.json` → p8a6_image_ci, p8a6_image_local | Done (P8a.6 364ec8b) |
| K7 | `docker.yml`: pull request = clean-runner build, smoke test, pinned Grype scan, no push; push to `main` = the same, then `:edge` and `:sha-<short>` pushed to GHCR with an SPDX SBOM and max provenance; narrow expiring ignore entries. (The `v*` tag path is written and unit-tested; it has not run, there is no tag yet.) | `.github/workflows/docker.yml`, `scripts/docker/grype.sh`, `scripts/docker/grype_report.py`, `configs/docker/grype-ignore.yaml`, `docs/DOCKER.md`, `reports/metrics/p8a_engineering.json` → p8a6_scan_ci, p8a6_runs, p8a7_published_image, p8a7_sbom_provenance, p8a7_main_runs | Pull-request build, smoke and scan: Done (P8a.6 364ec8b); push of main with SBOM and provenance: Done (run on main after the P8a.6 merge) |
| K8 | Release automation: `release.yml` (reusable, with a dry-run mode), tag guard, release assets (SBOM, scan report, digest), release notes for v1.1.0. | Built and unit-tested: the release job `.github/workflows/release.yml` (its structure only: triggers, permissions, dry-run default, publish guard; `tests/ci/test_docker_workflows.py`), the tag guard `scripts/ci/check_release_tag.py` and the assets script `scripts/ci/release_assets.py` (`tests/ci/test_release_scripts.py`), the notes `docs/release/RELEASE_NOTES_v1.1.0.md`. Dry run on `e030f1f` passed (Release workflow run 46996171598; publish job skipped; placeholder scan report by design). Release v1.1.0, created by tag run 47003128840 and checked against the post-release list: https://github.com/Yahiaelgayarrr/brain-tumor-mri/releases/tag/v1.1.0 | Done (https://github.com/Yahiaelgayarrr/brain-tumor-mri/releases/tag/v1.1.0) |
| K9 | `compose.yaml` with the hardening flags, a memory limit and the image healthcheck; `docker compose up` works | `compose.yaml`, `scripts/docker/compose_check.sh`, `reports/metrics/p8a_engineering.json` → p8a5_compose | Done (P8a.5 2581372) |
| K10 | Public-repo jobs: CodeQL (Python and Actions), GitHub attestation of the image (verifies), OpenSSF Scorecard with README badge; every open alert listed with a triage proposal, none dismissed | `.github/workflows/public-only.yml`, `README.md`, `docs/phases/PHASE_8A_LOG.md`, `reports/metrics/p8a_engineering.json` → p8a7_attestation, p8a7_code_scanning, p8a7_main_runs | Done (P8a.7 abbbd28) |
| K11 | Science unchanged: released weights re-run on GPU over fold-0 validation with the P7 R4 comparison, exact equality | `reports/metrics/p8a_k11_parity.json`, `tests/ci/test_k11_parity.py`, `docs/03_EXPERIMENTS.md` (P8a-REP-002) | Done (P8a.7 05d76c9) |
| K12 | Container CPU decisions on fold-0 validation against the documented P6 CPU-fp32 counts (read-only mount, no network) | `reports/metrics/p8a_k12_container_cpu.json`, `scripts/ci/k12_container_cpu.py`, `tests/ci/test_k12_container.py` | Done (P8a.7 3786d4c; image built from 9b1dd94) |
