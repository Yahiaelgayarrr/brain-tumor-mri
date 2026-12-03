# P8a.8 — Director ACCEPT record, amendment A28, tag v1.1.0, release check (Builder prompt, issued by the Director 2026-12-03)

Yahia: first run `cd ~/projects/brain-tumor-mri && unzip -o /mnt/c/Users/yahia/Downloads/docs_A28.zip -d .`, then tell Claude Code:
"Execute docs/phases/PHASE_8A_8_ACCEPT_PROMPT.md". Stay nearby: you merge the PRs and approve pushes.

```
[EFFORT: medium]
TASK P8a.8 — Record the Director's ACCEPT (A28), tag v1.1.0, verify the release
CONTEXT: Read CLAUDE.md (A28 version, now in the working tree) and docs/phases/PHASE_8A_BRIEF.md. Respect D-021, D-022, D-023 and
their A28 outcomes. No test-set access. No code, model, threshold, golden-file or reported-number changes in this task.
Director's written ACCEPT for Phase 8a: 2026-12-03 ~02:00 Cairo (amendment A28).
GOAL: (1) commit amendment A28 and the acceptance record through a PR; (2) after Yahia merges, tag v1.1.0 on the merge commit;
(3) verify the tag run's image and GitHub Release against the post-release checklist; (4) record the release in a second PR.

INPUTS: the A28 files already unzipped in the working tree: CLAUDE.md, docs/01_PLAN.md, docs/02_DECISIONS.md,
docs/DIRECTOR_STATE.md, docs/phases/PHASE_8A_8_ACCEPT_PROMPT.md.

STEPS:
1. Preconditions (print each):
   a. `.venv/bin/python -c "import torch; print(torch.__version__, torch.cuda.is_available())"` → 2.15.0+cu132 True.
   b. `git fetch origin`; `git status --short` shows ONLY the five A28 files. HEAD == origin/main. If origin/main has moved past
      e030f1f, list the new commits; continue only if they are Dependabot or docs commits that Yahia merged, otherwise QUESTION.
2. `git switch -c docs/p8a-accept`. `git diff --stat` must list only the four existing A28 files (+ the new prompt file as
   untracked). Commit: "docs: apply Director amendment A28 (P8a ACCEPT; D-021/D-022/D-023 outcomes; CLAUDE.md §3/§9)".
3. Record checks (print the evidence; if any check fails → QUESTION, no tag):
   a. Print the full L1 allowlist with reasons. (Condition corrected by A29 — see D-022 outcome.) Every entry names exactly one
      file, no globs. Outside tests/, an entry is allowed only where the reference refuses a held-out row/file, asserts that
      held-out names are absent, documents the gate (docstring/comment), or belongs to split creation, audit, the
      `btmri.eval --final` gate or report generation. No reference may feed a held-out image/label/mask into training,
      selection, calibration, thresholding, post-processing or inference. Read each src/ entry and log one line per file
      (file — role — why it is safe). Do not edit the allowlist or code in this task.
   b. (A29) Write `reports/env/pip_freeze_p8a.txt` with `uv pip freeze --python .venv/bin/python` (read-only, no install);
      confirm it lists setuptools 84.2.1 and torch 2.15.0+cu132; leave the older snapshots untouched.
   c. `make ci` passes locally (lint + policy + unit + model contract).
4. Acceptance record (Builder-owned docs only):
   - docs/phases/PHASE_8A_LOG.md: entry "P8a ACCEPTED by the Director, 2026-12-03 ~02:00 Cairo (A28)" with: final reviewed commit
     e030f1f; Q1–Q4 answers (K8 recorded after release; stale private-repo lines fixed by A28; tag on the merge commit of this PR;
     V2 API evidence and K12 classifier-only accepted); ratified items (setuptools 84.2.1; L1 categories with conditions; FFmpeg
     ignores to 2027-01-01; budget re-baseline); the glob-rename incident as recorded in D-022.
   - docs/phases/PHASE_8A_REPORT.md: status line → "Accepted by the Director 2026-12-03 ~02:00 (A28)".
   - docs/06_RUBRIC_MAP.md K8 row: "Workflow, tag guard, assets: Done (dry run 46996171598); release: created by the v1.1.0 tag
     run — recorded post-release".
   Commit: "docs(p8a): record Director ACCEPT (A28)". Push the branch.
5. `gh pr create --base main --head docs/p8a-accept --title "P8a: Director ACCEPT + amendment A28" --body <summary of A28 + the
   record>`. Wait for all required checks (`gh pr checks --watch`). Then STOP and ask Yahia to merge with a **merge commit**.
   Never merge yourself.
6. After Yahia confirms the merge: `git switch main && git pull --ff-only`. M = the merge commit of this PR (print `git log -1 M`
   showing both parents). Verify: pyproject version == 1.1.0; `gh run list --commit M` shows ci.yml green (docker.yml may be
   skipped by the docs path filter, which is fine).
   Tag **lightweight**, like every earlier tag (A29): `git tag v1.1.0 M`; then `git push origin v1.1.0`.
7. Watch the tag runs (`gh run list --event push --branch v1.1.0` / `gh run watch`): docker build + smoke + scan + push and the
   release job must all pass.
8. Post-release checklist — print each output:
   a. `gh release view v1.1.0` → marked Latest; assets include the image digest, sbom.spdx.json and the REAL Grype report (its
      counts match the tag run's scan summary; not the dry-run placeholder); the body has the docker pull/run lines with the digest.
   b. `docker buildx imagetools inspect ghcr.io/yahiaelgayarrr/brain-tumor-mri:1.1.0` and the same for `:1.1` and `:latest` →
      one identical index digest; print it. `--format '{{json .Provenance}}'` shows mode=max provenance; SBOM present.
   c. `gh attestation verify oci://ghcr.io/yahiaelgayarrr/brain-tumor-mri:1.1.0 -R Yahiaelgayarrr/brain-tumor-mri` → verified;
      print the signer workflow and ref (expect refs/tags/v1.1.0).
   d. `docker pull ghcr.io/yahiaelgayarrr/brain-tumor-mri:1.1.0` (pulling is allowed; pushing from the laptop is not) and run
      `scripts/docker/smoke.sh` against the pulled image → pass under --network none --read-only --cap-drop ALL, uid 1000,
      golden deviation within tolerance.
   e. Labels: `docker inspect` version label = 1.1.0 and revision label = M.
   If ANY item fails → STOP with a QUESTION. Never move, delete or re-push the tag; a fix becomes v1.1.1 after Director approval.
9. Release record: `git switch -c docs/v1.1.0-release-record`. PHASE_8A_LOG entry with the release URL, tag commit M, image
   index digest, attestation result, Grype counts of the tag run, smoke result; 06_RUBRIC_MAP K8 → "Done" + release URL;
   README: any `make archive REF=…` line → `REF=v1.1.0`. Optional: `make archive REF=v1.1.0` → dist/ (not committed), print
   sha256 and file count in the log. Commit "docs(p8a): record v1.1.0 release", push, open a PR, wait for checks, ask Yahia to
   merge.

OUTPUTS: 2 merged PRs, tag v1.1.0, GitHub Release v1.1.0, image tags 1.1.0 / 1.1 / latest on GHCR.
TESTS: `make ci` (step 3c); CI on both PRs; smoke on the pulled release image (8d).
SELF-CHECKS: .venv torch unchanged (print before/after); no code/golden/allowlist edits; tag on M only; no force-push; git status
clean at the end.
DOCS: PHASE_8A_LOG.md, PHASE_8A_REPORT.md status line, 06_RUBRIC_MAP.md K8 row, README archive line.
COMMIT: as in steps 2, 4 and 9 (three commits, two PRs).
END WITH: the SUMMARY block of CLAUDE.md §12, including the release URL, M, the image digest and the attestation verdict.
```
