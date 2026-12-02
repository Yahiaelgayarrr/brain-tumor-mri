# Security policy

This is a research and education project. **It is not a medical device** and must not be used for diagnosis or treatment.

## Supported versions

| version | supported |
|---|---|
| latest release | yes |
| `main` branch | yes |
| older tags and releases | no |

## Reporting a vulnerability

Report privately through GitHub's private vulnerability reporting:
<https://github.com/Yahiaelgayarrr/brain-tumor-mri/security/advisories/new> (or open this repository's **Security** tab and
choose **Report a vulnerability**). Do not put the details of a vulnerability in a public issue or pull request.

This is a solo student project: reports are acknowledged on a best-effort basis, with no guaranteed response time (no SLA).

## Scope

In scope:

- the code in this repository (package, app, scripts);
- the GitHub Actions workflows;
- the published container image (`ghcr.io/yahiaelgayarrr/brain-tumor-mri`).

Out of scope:

- model accuracy, wrong or uncertain predictions, and any clinical use: this is not a medical device;
- vulnerabilities in third-party dependencies that do not affect this project (report those upstream).

## Secrets

CI is designed to use no repository secrets: the model weights are public, and publishing uses only the built-in
`GITHUB_TOKEN` (decisions D-022 and D-023 in [docs/02_DECISIONS.md](docs/02_DECISIONS.md)).
