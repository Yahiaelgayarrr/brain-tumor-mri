# Director State — snapshot for handover

Last updated: 2026-12-03 ~02:20 (Cairo). Director session 2. P8a accepted (A28, corrected A29–A30); P8 (report, slides, video, defense) starts Dec 4.

## 1. Where we are
- Director setup: Step A ✅ (charter, plan), Step B ✅ (decisions D-001–D-017, rubric map), Step C ✅ (CLAUDE.md, skeletons, literature verification), Step D ✅ (P0 prompt, Phase 1 brief, Sub-Director prompt).
- All docs packaged by the Director with amendments A1–A6 already applied; P0 started 2026-11-24 afternoon.
- Repo location: `~/projects/brain-tumor-mri` inside WSL (not the Windows folder `C:\Users\yahia\projects`). GitHub repo `brain-tumor-mri` created in P0 via `gh` (private until P8a; public since P8a, A27/A28).
- Schedule re-based: P0 Nov 24 PM; P1 Nov 24 evening – Nov 25 midday. Main deadline Dec 1, final Dec 15 (unchanged).
- P0 accepted 2026-11-24 (tag `p0`). Repo: https://github.com/Yahiaelgayarrr/brain-tumor-mri (public since P8a; `main` protected by a ruleset, changes via PR). Env: .venv Python 3.11.18, torch 2.15.0+cu132, bf16 OK, RAM 23.5 GiB, peak VRAM ≤ 2.1 GiB for B0/R50 at batch 32.

## 2. Phase status
| Phase | Dates | Status |
|---|---|---|
| P0 | Nov 24 PM | Accepted ✅ |
| P1 | Nov 24 evening – Nov 25 00:05 | Accepted ✅ (tag p1, 8002e15) |
| P2 | Nov 25 | Accepted ✅ (090487e) |
| P3 | Nov 26 – Nov 27 18:08 | Accepted ✅ (1093eef) |
| P4 | Nov 28 | Accepted ✅ (f74f73a) |
| P5 | Nov 30 00:07–02:26 | Accepted ✅ (5679ffe) |
| P6 | Nov 30 – 20:45 | Accepted ✅ (de604f4; release models-v1) |
| P7 | Nov 30 night – Dec 1 03:08 | Accepted ✅ → tag v1.0 (main deadline met) |
| P8a | Dec 1 – Dec 3 01:40 | Accepted ✅ 2026-12-03 ~02:00 (A28; e030f1f; tag v1.1.0 on the acceptance merge commit) |
| P8 | Dec 4 – 15 | Next: report/slides/video/defense; brief after the five P8 inputs |

## 3. Key decisions (one line each; full records in 02_DECISIONS.md)
- D-001 BRISC only for training; BDNeuro optional external; figshare only for optional patient-ID recovery.
- D-002 PyTorch + timm + smp + albumentations + pytorch-grad-cam; never reinstall torch.
- D-003 Rubric mapped via per-image metadata table; demonstrations labelled; never invent problems.
- D-004 Contour crop → grayscale → pad-square → 256²; PNG; crop box stored; 0 mask pixels lost.
- D-005 sha256 + NCC ≥ 0.98 (8 dihedral) tier 1; CNN-embedding cosine tier 2; union-find clusters.
- D-006 StratifiedGroupKFold(5, seed 42); fold 0 = selection; test isolation; shared folds across tasks.
- D-007 Report official / clean-t1 (headline) / clean-t2.
- D-008 4-class balanced, binary 79/21 imbalanced; compare none / class-weighted CE / weighted sampler; SMOTE only on tabular probe.
- D-009 Single 4-class classifier; cascade only as ablation.
- D-010 EfficientNet-B0 vs ResNet50, identical recipe; baseline ladder.
- D-011 Final model = fold-0 model; temperature + threshold (sensitivity ≥ 0.98) on fold-0 val.
- D-012 Full metric panel; bootstrap CIs; BRISC-comparable weighted mIoU both variants; red flag ≥ 99%.
- D-013 U-Net-R34, Dice+BCE, 256²; compare tumor-only vs + empty masks; FP rate on no-tumor.
- D-014 Plane classifier + user override in app.
- D-015 Rule-based location; side only for axial/coronal; orientation verified on sample.
- D-016 Grad-CAM vs masks: pointing game + energy, vs centre and uniform baselines.
- D-017 Scripts + YAML + JSON + git (GitHub repo, public since P8a); run IDs P<phase>-<TASK>-<NNN>.
- D-019 exclusions.csv = 6 label conflicts + 4 CT-like (excluded everywhere but official row); filename planes = truth, 43 plane_label_noisy excluded from plane classifier; exact within-dev duplicates dropped keep-first; suspected non-T1-CE = limitation.
- D-020 App guards (rotation-consistency/missed-tumor warning t = 0.30, uncertainty < 0.6, input checks, disclaimer); D-021 weights = GitHub Release models-v1 + public HF mirror; repo public since P8a (A27, outcome A28; AMIT consent = Yahia's decision).
- D-022 Tiered CPU CI (unit + model contract), policy-as-code (L1 lint, hygiene, gitleaks, claims, decision refs), SHA-pinned actions, no secrets, Dependabot (torch ignored). Outcome A28: CI green, 1,248 tests, 2 L1 allowlist categories ratified, setuptools deviation ratified.
- D-023 CPU-only hardened offline container (non-root, read-only, --network none, sha256-verified baked weights), GHCR + SBOM + max provenance + vuln scan + attestation (active, repo public); GPU image deferred. Outcome A28: 2.26 GB, budget 2.5 GB, 2 FFmpeg CRITICALs ignored until 2027-01-01.
- D-018 Headline test = internal grouped hold-out (≈1,000 from official train, split groups = tier-1 ∪ NCC≥0.95 [0.93–0.97] ∪ tier-2); dev ≈4,000 → 5 folds; official = paper-comparable (leakage-affected); clean-t1/t2 = sensitivity; 6 label-conflict images excluded.

## 4. Verified facts (do not re-research)
- BRISC counts: train gl 1,147 / me 1,329 / pi 1,457 / nt 1,067; test 254 / 306 / 300 / 140. Planes train ax 1,550 / co 1,660 / sa 1,790; test 387 / 316 / 297. Seg = 4,793 tumor images only.
- BRISC IoU is foreground-only; weighted mIoU weighted by tumor-type sample counts; U-Net 75.7, best SaberNet 80.6. EfficientNet-B0 99.20% (official test), ResNet50 98.20%.
- BRISC: dedup before split; same-subject cases separated across splits "as much as possible"; same-subject images may remain within a split; manifest has sha256 + dimensions.
- arXiv 2610.00421 and 2611.11793 verified (see 05_LITERATURE). BDNeuro v8 verified; 72% of it duplicates the Kaggle composite.
- **P1 finding (2026-11-24):** 566/1,000 official test images (56.6%) have a train near-duplicate at NCC ≥ 0.98 (flat 0.97–0.99);
  per leaked image 462 mirrored / 101 pixel-identical (byte-different, RGB/RGB) / 3 rescaled; 477/616 pairs are mirrors. Per class: gl 27.2%,
  me 90.8%, pi 73.0%, nt 0%. Within train largest tier-1 cluster = 6. 3 cross-label pairs (6 images, me vs pi). NCC 0.96–0.98 =
  neighbouring slices. Sources: p1_duplicates_near.json, p1_duplicates_exact.json, p1_dup_causes.json.
- **P1 other facts:** cls↔seg 4,793 byte-identical; 0 missing/corrupt/empty masks; tumor = 1.62% of pixels; probes (BA, CV | official):
  metadata binary 0.997 | 0.933, metadata 4-class 0.770 | 0.624, +intensity 0.837 | 0.740, 8×8 thumbnail 0.915 | 0.936; no-tumor all RGB with
  own JPEG tables (RF-1); split-grouping largest group 14 @0.95, 22 @0.93; plane codes differ from paper ≤ 3.48% (E-1).
- **P2 facts (accepted 2026-11-25):** 0 fallbacks, 0 mask px lost; 67 CT (train no 56, train me 3, test no 5, test me 3), screen
  closed (yields 45/18/0); exclusions 73 (train 63, test 10); exact dups dropped 38; groups = NCC 0.93 (raw ∪ crop) ∪ tier-2 cosine 0.87,
  largest 34, 63.2% non-singleton; dev 3,920 (gl 918 / me 1,046 / pi 1,154 / no 802; 5 folds 783–785); internal-test 979
  (229 / 261 / 289 / 200); clean-t1 424 (185/25/80/134); clean-t2 294 (146/23/20/105); A12 criterion PASS (0.529/0.549 binary);
  residual scale-only probe 0.781/0.804; zeroing d = 10; Downscale p 0.4; outliers ≥ 2 methods 6.96% (IForest 2.0%), accepted as
  justified; annotation agreement on 29 identical images Dice 0.978 (useful upper reference for P4).
- **P3 results (accepted 2026-11-28):** final classifier P3-CLS-006 = ResNet50, fold 0, imbalance none, aug + Downscale p 0.4,
  lr 2e-4, wd 1e-2, dropout 0.3, ls 0.05; T = 0.776; rule P(tumor) ≥ 0.5 (A15). Internal-test macro-F1 0.9712 [0.9582, 0.9831],
  bal. acc 0.9714, acc 0.9704, tumor sens 0.9974, spec 0.9950, ECE 0.0422 → 0.0205. Official 0.9702 (Δ −0.0011); official
  by copy location: seen copy 1.000 (n 372) vs no copy 0.952. Clean-t1 0.928, clean-t2 0.900 (tiny me/pi). Counterfactual 0
  flips / 731, ΔP +0.0005. Ladder (internal): majority 0.114, scale-only 0.529, thumb8 0.857, LR32 0.780, small CNN 0.916,
  R50 0.971. CV 0.9728 ± 0.0077. Size curve still rising (0.868/0.931/0.945/0.964). Plane P3-PLN-002 (B0) internal 0.9990.
  Meningioma weakest (F1 0.948). Derived binary ≥ 99% → likely partly source confound (thumb8 binary high) — framed as
  dataset-bound, not clinical. Checkpoint ≈ 94 MB.
- **P4 results (accepted 2026-11-28):** final segmenter P4-SEG-005 = U-Net R34, plain BCE, tumor + empty masks, min-area 42.
  Internal-test Dice 0.8611 [0.8427, 0.8757], median 0.918, IoU 0.784; gl 0.771 / me 0.920 / pi 0.880; FP 2/200. Official
  0.8534; BRISC-style mIoU 77.98 / 78.94 vs 75.7. Clean-t1/t2 0.760 / 0.744 (class mix explains half+). G6 counterfactual 0/731
  masks lost. Pipeline (A15 gate → U-Net): Dice 0.8586, useful (≥ 0.5) 95.9%, false masks 1/200, 32 lost (gl 24). Seed check:
  loss rule within noise. 26 internal-test images linked to dev only via official-test bridges → limitation. Checkpoints
  seg 97.9 MB + cls 94.4 MB.
- **P5 results (accepted 2026-11-30):** location tests 26/26; agreement (774) side 0.949, central 0.954, vertical 0.956, all three
  0.908 (glioma 0.827); Grad-CAM layer4 bf16 strict 0.304 vs centre 0.151, 15 px 0.610 vs 0.448, energy 0.118 vs 0.045/0.029;
  pituitary below centre; no-tumor energy 93% in brain interior; specificity by plane 199/200; orientation shortcut (A20).
- **Platform facts (verified 2026-12-01, for P8a):** GitHub Free = 2,000 Actions min/month for private repos (Pro 3,000); GHCR
  container storage/bandwidth currently free; artifact attestations and CodeQL need a public repo on Free/Pro; docker/build-push-action
  defaults to provenance mode=min on private repos (set mode=max; no secrets in build args); trivy-action tags were force-pushed to
  malware on 2026-03-19 (→ SHA pinning, zizmor); Dependabot supports uv (lower-bound rewrite caveat); Streamlit health = /_stcore/health;
  HF Docker Spaces expect port 7860, uid 1000.
- **P8a results (accepted 2026-12-03, A28; `reports/metrics/p8a_engineering.json`, `p8a_k11_parity.json`, `p8a_k12_container_cpu.json`):**
  tests 1,248/1,248, 0 skipped (unit 1,087 · models 42 · data 132 · gpu 7, overlapping markers); coverage 38.7%; CI ≈ 19.3 min
  per PR run, 24.5 min on main (ci.yml 46989814679, docker.yml 46989814732); golden deviation CI 5.96e-6 (tol 1e-3), laptop
  container 0.0; image (main e030f1f)
  sha256:f90010ad…, 2,264,084,071 B vs budget 2,500,000,000 B, SBOM SPDX-2.3 199 pkgs, provenance mode=max, attestation verified;
  laptop (p8a5_container): cold start 6.0 s, CLI predict median 6.45 s wall / 2.12 s pipeline; CI runner: pipeline 0.78–0.88 s
  (always name machine + scope; not comparable to P6's 1.08 s otherwise); L1 allowlist 232 entries / 121 files, one file each;
  Grype 0.122.1: Critical 2 (ignored, FFmpeg in opencv wheel, expiry 2027-01-01) · High 123 (11 fixable) · Medium 201 · Low 19;
  K11 5/5 exact; K12 780/784 = P6; Scorecard 6.1 (2026-12-02); CodeQL 1 false positive (`cvv`). Release dry run 46996171598.
  `.venv` setuptools 84.2.1 (was 78.1.0); torch 2.15.0+cu132 unchanged. Docker data on D: after a C: disk-full incident.
- Unverified (⛔): Diagnostics 16(21):3485, Research Square rs-11078963, Zenodo 23988849, ardayunianta repo, plus claims listed in 05_LITERATURE §6.

## 5. Document amendments (all applied by the Director before P0, 2026-11-24; P0 only verifies them)
- **A1** `01_PLAN.md` P3: "Final model = fold-0 model (D-011); grouped 5-fold CV reports the recipe's mean ± std; bootstrap 95% CIs on test metrics (D-012)" — applied.
- **A2** `00_PROJECT_CHARTER.md` §6: "Class counts verified from paper Table 1 (D-001)" — applied.
- **A3** `02_DECISIONS.md` D-007 Consequences: "Published evidence goes both ways…" — applied.
- **A4** `02_DECISIONS.md` D-001 Consequences and `01_PLAN.md` P8 row: "72% of its images duplicate the Kaggle composite…" — applied.
- **A5** `01_PLAN.md` P8 row: "Check whether the patient mapping released with arXiv 2610.00421 can be reused…" — applied.
- **A6** this file updated to Step D ✅ — applied.
- **A7** (2026-11-24, in response to P0 QUESTION): project gets its own `.venv` (Python 3.11, uv) with torch/torchvision/torchaudio
  pinned to the versions verified in `~/projects/raff/.venv` (torch 2.15.0+cu132), installed from the PyTorch cu132 index;
  pins in `requirements-torch.txt`; raff's venv is read only for version lookup, never modified. CLAUDE.md §3 and D-002 updated — applied by Builder in P0.
- **A8** (2026-11-24, P1 escalation): D-018 added; D-001 revisit outcome; D-006, D-007, D-012 amended; D-010 flip note; charter v1.1
  (§2, §8, §9, §12); CLAUDE.md §4 and L1/L2/L5; plan P2/P3 criteria + status log. Applied by the Director; delivered to the repo as
  updated files (`docs_A8.zip`), committed by the user. Pending: 06_RUBRIC_MAP step-8 wording → updated by the Builder in P1.7.

- **A9** (2026-11-25, P1 review): D-004 amended (fallback < 5% contour; shortcut criterion = source-trace probe ≤ 0.65 / ≤ 0.40;
  optional background zeroing); D-018 context corrected (Q5) + cluster bootstrap + exclusions.csv; D-019 added; CLAUDE.md §9
  acceptance rule (tags only after the Director's written ACCEPT) and exclusions.csv; plan P1 done / P2 Opus high; PHASE_2_BRIEF +
  Sub-Director prompt. Delivered as docs_A9.zip.

- **A10** (2026-11-25 ~16:50, P2 escalation): second CT series (≥ 15 train no-tumor) → D-019 amended: class-blind CT screen over
  all 6,000 images, visually confirmed CT added to exclusions.csv (non_mri_ct), bridges kept in groups, stop if > 5% of a class;
  BRISC-contains-CT is a reported finding. PHASE_2_BRIEF criterion → 10 + n rows. Delivered as text via the Sub-Director.

- **A11** (2026-11-25 ~17:20): CT stop fired (train no-tumor 56 = 5.25%) → exclude all confirmed CT; CT limit raised to 10% per
  class; screen closes when a round of ≥ 50 top unreviewed candidates yields 0 new CT; no batch/filename rule; CT finding
  (≈ 67 images, 1–2 batches) is a headline data-quality result; FLAIR check moved up in P8.

- **A12** (2026-11-25 ~19:35): binary source-trace probe 0.709/0.702 after zeroing; residual = original-resolution fingerprint
  (scale-only 0.781/0.804). Criterion redefined to removable traces (bg + 8-px JPEG grid: pass); background zeroing d = 10 kept;
  no blur; P3 must report the scale-only probe row, a resolution counterfactual test on internal-test tumor images and
  per-scale bins; D-010 adds Downscale aug (scale 0.5–1.0, p 0.3–0.5); L1 protocol deviation (d chosen with one internal-test
  mask) recorded, d = 10 kept; CLAUDE.md L1 tightened (no parameter chosen or checked on test images).

- **A13** (2026-11-25 ~21:10, P2 review): A12 criterion wording corrected to probe BAs; outlier share 6.96% accepted as justified
  (size/aspect outliers gone, remaining = no-tumor content variety, IForest 2.0%); CT-screen rebuild added to P7; FLAIR check stays
  P8; official 4-class (ii*) 0.338 left undiagnosed (< 0.40, no re-scoring). PHASE_3_BRIEF + Sub-Director prompt issued.

- **A14** (2026-11-26 ~17:55, P3 escalation): Q1 scale-only probe runs once under --final on internal-test (fitted on fold-0
  train, same as other baselines; thumbnail probe optional likewise; metadata probe not needed); A9 "none on internal-test" scoped
  to P2. Q2 official/clean bootstrap uses split_group_all (D-018 text corrected).

- **A15** (2026-11-27 ~16:55, P3 escalation): D-011 rule failed its own intent (argmax val sens 0.9984 > target) → primary
  rule P(tumor) ≥ 0.5 after T-scaling; argmax and pre-registered t = 0.969 as labelled secondary rows from the same --final
  predictions; t_keep rejected. P3 deadline slips ~3 h (escalation waited overnight) → P3 report ~21:00 Nov 27, within buffer.
- **P3 interim facts (val):** ResNet50 chosen (0.9639 vs B0 0.9550), imbalance none, Downscale kept (cost 0.003); CV 0.9728 ± 0.0077;
  T = 0.776, ECE 0.0327 → 0.0112; val counterfactual flip 0/594, ΔP(no tumor) +0.0012 (no reliance on resolution on val);
  plane val acc 0.9974; final models P3-CLS-006, P3-PLN-002.

- **A16** (2026-11-28 ~02:45, P3 review): CLAUDE.md L8 scope (stop = 4-class internal ≥ 99%; others incl. binary and Dice ≥ 0.95
  → leakage paragraph) + L9 one Builder session; D-018 wording 64% of 4,899 pool + outcome note (partner-location split =
  post-hoc exploratory; headline model fixed as P3-CLS-006). PHASE_4_BRIEF + Sub-Director prompt issued.

- **A17** (2026-11-28 ~07:00, P4 review): D-013 outcome (plain BCE won by pre-registered rule; seed noise stated; min-area 42 kept
  fixed; min-area-0 rows for transparency); D-008 pixel wording; Q4 indirect links = limitation; Q5 DEFENSE fix confirmed.
  Builder to update 06_RUBRIC_MAP step-6 pixel row. PHASE_5_BRIEF + Sub-Director prompt issued.

- **A18** (2026-11-30 ~00:15, P5 escalation): full P5 scope kept (sanity check optional as briefed; layer3 + tertiles stay);
  D-015 orientation review on dev images (text fix); side wording image-based with radiological-convention caveat.

- **A19** (2026-11-30 ~00:50, P5 escalation): orientation inconsistent only in no-tumor coronal (7/36) / sagittal (8/36) dev
  tiles; tumor 0/27 → keep anatomical vertical words for tumor text, conditional on 63-tile tumor-only review (> 10% → image-
  relative for that plane); no-tumor rotation/inversion = new data-quality + source-cue finding; label-free orientation
  counterfactual on fold-0 val now; internal-test version optional P8 with approval.

- **P5 FYI (2026-11-30 01:17): orientation shortcut confirmed on fold-0 val** (P3-CLS-006 frozen): share of lost true-class
  probability going to no-tumor rot90cw 0.908, rot90ccw 0.858, rot180 0.691, vflip 0.698 (uniform 0.33; hflip control 0.004);
  flips to no-tumor 77/51/18/14 of 624 tumor images. No-tumor dev images top≠superior: coronal 37/45, sagittal 41/45; tumor 0/63.
  Director: P6 MUST include an orientation guard (upload guidance + rotate control + rotation-consistency check, warning when
  P(tumor) changes strongly across 0/90/180/270°); report frames detection as partly orientation-driven on no-tumor images;
  P8 candidate: rotation-augmented / re-oriented retrain as an ablation (headline stays P3-CLS-006).

- **A20** (2026-11-30 ~02:45, P5 review): Q1 bf16 primary accepted; Q2 pituitary framing accepted (stated as is); Q3 sanity
  check → P8; Q4 headline-effect wording corrected (tumor-only measures unaffected; specificity/accuracy may be helped);
  Q5 recorded: D-020 app guards (rotation-consistency check etc.), D-021 GitHub Release hosting. PHASE_6_BRIEF issued.

- **A21** (2026-11-30 ~02:55, P6 escalation): rotation guard redesigned (degenerate "largest t" rule; symmetric triggers
  ~10% noise). Missed-tumor warning only when upright = no tumor (rotation → tumor or ΔP ≥ t; t = smallest in 0.20–0.50 with FW
  ≤ 5% on val true-negatives); catch rate on the val rotation counterfactual; orientation-sensitivity note informational.

- **A22** (2026-11-30 ~18:50, P6 FYI): local decisions accepted: evaluated batch sizes on CUDA with copy padding (exact parity;
  batch-1 fallback disclosed if latency > 2 s); CPU fp32 + in-app numerics note (4/784 val decisions differ in fp32); configs
  shipped in models-v1; "borderline images are precision-sensitive" as a report finding. P6 ETA ~00:00–01:00 Dec 1.
  PHASE_7_BRIEF + Sub-Director prompt pre-issued (reproduction scope = final pipeline; E-P7 reproduction rows).

- **A23** (2026-11-30 ~21:00, P6 review): Q1 parity scope accepted (full batches exact; single-image path ≤ 0.0016, 0 decisions,
  disclosed); Q2 A22 written into D-021 + guard outcome into D-020; Q3 replace demo no-tumor sample train_02965 (looks axial,
  labelled coronal → suspected plane mislabel, noted for P8) with the next fixed-rule candidate that is visually unambiguous;
  Q4 repo visibility = Yahia's decision in P7 (Director recommends public; else HF mirror); Q5 t = 0.30 accepted, CI upper
  8.1% + axial concentration disclosed.

- **A24** (2026-12-01 ~03:30, P7 review): ACCEPT. Q1 tag p6 → c27de8b (acceptance-record commit, consistent with p0–p5);
  Q2 keep all 26 `reproduction` rows unchanged (audit trail). Correction A25: all 26 rows carry the ID P7-REP-004;
  13 of them were produced by the R8 run P7-REP-005 — clarified by a note under the log table, rows not edited; Q3 D-021 outcome recorded
  (repo private until grading, weights public on HF rev 14ba37fa, access = invite or v1.0 archive; MIT / CC BY 4.0); Q4 v1.0 tag
  on the P7 acceptance-record commit → GitHub release from RELEASE_NOTES_v1.0.md → make archive REF=v1.0. D-017 outcome recorded.

- **A25** (2026-12-01 ~03:40, P7 close): release v1.0 published (tag 2f69662) but its notes say "DRAFT" and PHASE_7_REPORT says
  "awaiting review" → docs-only patch **v1.0.1** (final release notes, report status line, log note); v1.0 tag NOT moved; archive
  rebuilt from v1.0.1. Working clone = ~/projects/brain-tumor-mri only (btmri-repro retired after copying dist/ archive).

- **v1.0.1 done** (2026-12-01 03:41): commit/tag feb2e35, releases v1.0 (notes fixed) + v1.0.1 (Latest); archive
  ~/projects/brain-tumor-mri/dist/brain-tumor-mri-v1.0.1.zip (sha256 dd8abfd1…, 772 files, no weights/data/secrets). Open for P8:
  README still says `make archive REF=v1.0` → v1.0.1; decide AI-assistance statement (keep workflow files, disclose per AMIT policy).

- **A26** (2026-12-01 ~05:30): Yahia puts P8 items 1–3 (report, slides, video) on hold and asks for CI + Docker done
  "very professionally, in a way that stands out". Issued: D-022 (tiered CPU CI + policy-as-code + model contract), D-023 (hardened
  offline CPU container, GHCR, SBOM/provenance, scan, public-only jobs), CLAUDE.md §3 exception (CPU torch only in CI/Docker; ruff,
  pytest-cov dev tools) + §9 CI/CD rules, plan v1.2 (P8a row; tag v1.1.0), PHASE_8A_BRIEF + Sub-Director prompt (Sonnet 5.5 high).
  Still pending from Yahia for the P8 plan: report template/limits, presentation length, defense date/format, submission method,
  availability Dec 4–15. README REF=v1.0 → v1.0.1 fix folded into P8a docs.

- **A27** (2026-12-01 ~05:45): Yahia: "if making the repo public is better for the free tier, let's do it". Decision: public in
  P8a, after the **V1 gate** (full-history gitleaks + history-wide data/weights/size scan, LICENSE + credits, AI-assistance
  statement in the README, Yahia confirms AMIT allows it); Yahia flips himself; V2 settings (ruleset requiring CI, secret
  scanning + push protection, Dependabot alerts, private vulnerability reporting, SECURITY.md). Public-repo jobs (CodeQL,
  attestations verified with `gh attestation verify`, Scorecard) become active. D-021 amendment, D-023 wording, Brief V1/V2/K10,
  Sub-Director prompt step P8a.2b updated. Director session 1 ended (context length); handover prompt `docs/DIRECTOR_PROMPT.md`.

- **A28** (2026-12-03 ~02:00, P8a review): **ACCEPT**. Q1 K8 row = "workflow + dry run done; release created by the v1.1.0 tag
  run", set to Done with the release URL in a post-release record. Q2 stale "private repo" lines fixed (CLAUDE.md §9, this file).
  Q3 tag v1.1.0 on the **merge commit of the acceptance-record PR** on `main` (ruleset: no direct pushes), pushed alone; tag run
  publishes `:1.1.0 :1.1 :latest` + the release; post-release checklist; defects → v1.1.1, never move the tag. Q4 V2 evidence via
  the API accepted; K12 classifier-only accepted. Ratified: setuptools 84.2.1 upgrade (process deviation), L1 allowlist
  categories "isolation test"/"claims check" (named files only, never training/selection/calibration/inference code), FFmpeg
  CRITICAL ignores (expiry 2027-01-01), budget re-baseline on the CI measure. Recorded: AMIT consent for publication = Yahia's
  decision; Builder glob-rename attempt (blocked) → CLAUDE.md §9 anti-evasion + allowlist rule; CLAUDE.md §3 build tools are
  packages; latency scope note for the report. Outcomes in D-021, D-022, D-023; plan v1.3. Acceptance task prompt
  `docs/phases/PHASE_8A_8_ACCEPT_PROMPT.md`. Delivered as docs_A28.zip.

- **A29** (2026-12-03 ~02:15, P8a.8 QUESTION): the Builder stopped correctly at record check 3a. Q1 the A28 allowlist condition
  was written before reading `configs/policy/l1_allowlist.yaml` and was wrong → reworded in D-022 (one file per entry; outside
  `tests/` only refusal / assertion / docstring references or the Brief's original categories; nothing may feed a held-out row
  into training, selection, calibration, thresholding, post-processing or inference); Builder's line-by-line review of the 15
  `src/` files recorded in the log; no code or allowlist change. Q2 new `reports/env/pip_freeze_p8a.txt` via `uv pip freeze`
  (read-only); old snapshots untouched; `requirements/venv-freeze.txt` already shows setuptools 84.2.1. Q3 tag v1.1.0
  **lightweight**, like every earlier tag; the ACCEPT note lives in the log and release notes. Q4 "(1,000)" in D-001 was lost
  when the Director re-typed the file (the Project mirror lacked it) → restored; the Builder audits every A28/A29 hunk against
  e030f1f. Corrections: D-022 CI run = ci.yml 46989814679 (46989814732 is docker.yml); D-023 laptop vs CI-runner figures
  separated. Lesson: before ratifying with conditions, read the artefact; mirror docs can drift from the repo. Delivered as
  docs_A29.zip.

- **A30** (2026-12-03 ~02:20, PR #9 review before merge): merge approved. (1) K8 status "…: Done (… release created by the
  v1.1.0 tag run — recorded post-release)" accepted: the claim outside the brackets is true; it becomes plain Done + URL in the
  release record. (2) `report/repro_weights.py` confirmed as E-P7 reproduction (A24), not a metric path. (3) CT screen reading
  test images (seeds test_00261/test_00314 of c00260) confirmed as the D-019 design, under L1's audit clause, using modality
  only; disclosed as a design choice in the report and DEFENSE. (4) D-022 text corrected: the Builder read 7 references before
  A29 and all 79 allowlisted `src/` files after. Applied in the release-record PR (docs_A30.zip), after the tag.

## 6. Open questions / watch list
- BRISC image sizes and whether its "standardization" already equalized sizes (affects the shortcut probe) — P1 answers.
- Size of the tier-2 clusters (chaining risk) — P2.
- Process: P1 tag/acceptance was recorded by the Builder before Director review (ratified); rule added to CLAUDE.md §9.
- 06_RUBRIC_MAP step-8 wording for D-018 test names — check done in P1.7, verify in P2 report.
- Duplicate P3.5 launch origin unconfirmed (likely a second Claude Code session) → L9 rule.
- Hosting candidates for the 94 MB checkpoint: GitHub Release asset or Hugging Face Hub model repo (user has an HF account) — P6.
- Model hosting (Git LFS vs release) — decided P6 (D-021). Repo visibility — public since P8a (A27/A28).
- **Post-P8a watch list (A28):** FFmpeg CRITICAL ignore expires 2027-01-01 (bump opencv when a wheel with FFmpeg ≥ 9.1 exists);
  GitHub 2FA before 2027-01-15; 11 fixable HIGH CVEs (Dependabot, after the defense); live HF model card still says "private"
  (Yahia edits the card text); first real Grype report attached only by the v1.1.0 tag run (check on the release page);
  coverage 38.7% (do not oversell); report must state the scope of any latency figure.
- Final model size vs GitHub's 100 MB limit.
- Kaggle token format: if Kaggle issues a token string instead of `kaggle.json`, P1 task 1 handles it (user installs; Builder never reads it).

## 7. Conventions
- Figures `reports/figures/<phase>_<topic>.png`; metrics `reports/metrics/<run_id>.json` or named phase JSONs from 06_RUBRIC_MAP.
- Package `src/btmri`; folds `data/processed/folds.csv`; clean tests `data/processed/clean_test_t1.csv`, `clean_test_t2.csv`; metadata `data/processed/metadata.parquet`.
- Test-set evaluations logged in 03_EXPERIMENTS "Test-set evaluation log".
- Prompts that drove each phase are stored in `docs/phases/` (PHASE_0_PROMPT.md, PHASE_1_SUBDIRECTOR_PROMPT.md, …).

## 8. Next actions
0. Next amendment number = **A31**; next decision = **D-024**; last zip = docs_A30.zip.
1. Yahia: unzip docs_A29.zip; Claude Code continues P8a.8 from step 3 with the A29 answers (A29 commit on docs/p8a-accept, diff
   audit, record checks, acceptance record → PR → Yahia merges → lightweight tag v1.1.0 on the merge commit → tag run →
   post-release checklist → release-record PR).
2. Yahia: dismiss CodeQL alert (false positive, `cvv`); fix the live HF model card text ("repository is private" → public repo link).
3. P8 (Dec 4–15): report, slides, demo video, defense rehearsal; extras by priority (HF Space P8b first). Director needs from
   Yahia: AMIT report template/length, presentation length/slide limit, defense date and format, submission method/contents,
   availability Dec 4–15 (GUC finals late Dec – mid Jan).
4. Director writes PHASE_8 brief + Sub-Director prompt once those answers arrive (or on stated defaults if Yahia says so).
