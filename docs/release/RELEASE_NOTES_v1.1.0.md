<!-- generated from docs/templates/RELEASE_NOTES_v1.1.0.md.tmpl by `make public-docs` -->
# v1.1.0 — engineering release

> **Research prototype for education. Not a medical device. Not for diagnosis or treatment decisions.**

Same three models and the same reported results as v1.0. This release adds the machinery that checks the project on every
change and a container to run it.

## What is new

- **CI** on every push and pull request: lint, policy checks, secret scan, tests on a clean CPU machine, a model contract
  (released weights against a golden file on synthetic inputs) and workflow security checks.
- **Policy-as-code:** test isolation (L1), no data, weights or secrets in git, reported numbers trace to JSON, cited
  decisions exist. Each check has a test that shows it can fail.
- **Container:** CPU-only, offline, non-root, read-only root file system, weights verified by sha256 at build time; a
  command line (`btmri about`, `btmri predict`) and the app.
- **Supply chain:** every action pinned to a commit SHA, no repository secrets, SPDX SBOM, max-mode provenance, a GitHub
  attestation, a pinned vulnerability scan, CodeQL, OpenSSF Scorecard, Dependabot.

How it fits together: [ENGINEERING.md](https://github.com/Yahiaelgayarrr/brain-tumor-mri/blob/main/docs/ENGINEERING.md).

## The science is unchanged

No model was retrained and no threshold or reported number changed. After all code changes, the released weights were run
again on the GPU over the fold-0 validation images: 5 of
5 comparisons with the saved outputs exact,
0 differences, largest absolute difference
0.0 (`reports/metrics/p8a_k11_parity.json`). No test set was opened.

## Pull, run and verify

The release page states the image digest and the pull and run lines. Always pull by digest to get exactly this build, then:

```bash
gh attestation verify oci://ghcr.io/yahiaelgayarrr/brain-tumor-mri@DIGEST -R Yahiaelgayarrr/brain-tumor-mri
docker run --rm --network none --read-only --tmpfs /tmp --cap-drop ALL --security-opt no-new-privileges \
           ghcr.io/yahiaelgayarrr/brain-tumor-mri@DIGEST btmri about
```

Replace `DIGEST` with the digest of the release. The SBOM (SPDX JSON) and the scan report are attached to the release.
Commands for the SBOM and provenance:
[DOCKER.md](https://github.com/Yahiaelgayarrr/brain-tumor-mri/blob/main/docs/DOCKER.md#verify-an-image-you-pulled).

## Known findings

Two **Critical** findings of the image scan are accepted for now, each by a narrow entry in
`configs/docker/grype-ignore.yaml`:

| id | package | version | fixed in | entry expires |
|---|---|---|---|---|
| CVE-2026-135736 | ffmpeg | 9.0.2 | 9.1 | 2027-01-01 |
| CVE-2026-135743 | ffmpeg | 9.0.2 | 9.1 | 2027-01-01 |

Conditions: the FFmpeg libraries inside the OpenCV wheel match by version string only; both flaws are in `libavfilter`,
which the image does not contain (the smoke test fails if it ever does), and the app never decodes video. No wheel with the
fixed FFmpeg existed at the time of the scan. After the expiry date the scan gate goes red until the entries are renewed or
removed. The scan also lists High findings in the same FFmpeg with a fix; they are shown and do not gate.

## Limitations

- **CPU-only image.** No GPU image.
- **linux/amd64 only.** arm64 is not built or tested.
- **Numerics.** CPU fp32 is not the GPU bf16 of the reported results: on the
  784 validation images the container decided differently from the saved GPU
  decision on 4
  (`reports/metrics/p8a_k12_container_cpu.json`).
- Everything listed under "Limitations" in the README still holds. Not a medical device, not externally validated.

## Credits and licences

Data: BRISC 2025, CC BY 4.0. Code: MIT. Released model weights: CC BY 4.0.
