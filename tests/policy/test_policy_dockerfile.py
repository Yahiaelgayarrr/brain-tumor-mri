"""Policy (f), Dockerfile rules: each rule has a Dockerfile that breaks it and must fail with the line (P8a.5).

Local extension of C4. Pure Python: the check reads text, so no Docker is needed.
"""

from __future__ import annotations

import pytest

SCRIPT = "policy_dockerfile.py"
DIGEST = "sha256:" + "a" * 64
IGNORE = "*\n!src/\n"
GOOD = f"""FROM python:3.11-slim@{DIGEST} AS base
FROM base AS builder
RUN echo build
FROM base AS runtime
ARG GIT_SHA=unknown
ENV PORT=8501 HF_HUB_OFFLINE=1
USER 1000:1000
HEALTHCHECK --interval=10s CMD ["true"]
CMD ["true"]
"""


def run(repo, run_policy, dockerfile: str, dockerignore: str = IGNORE):
    repo.write("Dockerfile", dockerfile)
    repo.write(".dockerignore", dockerignore)
    repo.commit()
    return run_policy(SCRIPT, "--root", str(repo.root))


def test_a_compliant_dockerfile_passes(repo, run_policy):
    code, output = run(repo, run_policy, GOOD)
    assert code == 0 and "3 stages" in output


def test_the_real_dockerfile_passes(run_policy):
    from btmri.utils.paths import REPO_ROOT

    assert run_policy(SCRIPT, "--root", str(REPO_ROOT))[0] == 0


@pytest.mark.parametrize(
    "dockerfile, fragment",
    [
        (GOOD.replace(f"@{DIGEST}", ""), "Dockerfile:1: FROM python:3.11-slim has no @sha256 digest"),
        (GOOD.replace("python:3.11-slim@" + DIGEST, "python:latest"), "uses the tag latest"),
        (GOOD.replace("python:3.11-slim@" + DIGEST, "python"), "no @sha256 digest"),
        (GOOD.replace("USER 1000:1000\n", ""), "the final stage has no USER"),
        (GOOD.replace("USER 1000:1000", "USER root"), "the final stage runs as root (USER root)"),
        (GOOD.replace("USER 1000:1000", "USER 0:0"), "runs as root"),
        (GOOD.replace('HEALTHCHECK --interval=10s CMD ["true"]\n', ""), "the final stage has no HEALTHCHECK"),
        (GOOD.replace('HEALTHCHECK --interval=10s CMD ["true"]', "HEALTHCHECK NONE"), "no HEALTHCHECK"),
        (GOOD.replace("ARG GIT_SHA=unknown", "ARG HF_TOKEN"), "ARG HF_TOKEN looks like a secret name"),
        (GOOD.replace("PORT=8501", "KAGGLE_KEY=abc"), "ENV KAGGLE_KEY looks like a secret name"),
        (GOOD.replace("ENV PORT=8501 HF_HUB_OFFLINE=1", "ENV DB_PASSWORD hunter2"), "ENV DB_PASSWORD"),
        (GOOD.replace("RUN echo build", "ADD https://example.org/x.tgz /x"), "ADD of a URL"),
    ],
)
def test_each_rule_fails_with_a_readable_line(repo, run_policy, dockerfile, fragment):
    code, output = run(repo, run_policy, dockerfile)
    assert code == 1 and fragment in output


def test_a_stage_that_starts_from_an_earlier_stage_needs_no_digest(repo, run_policy):
    assert run(repo, run_policy, GOOD)[0] == 0  # "FROM base AS builder"


def test_the_user_of_the_final_stage_counts_not_an_earlier_one(repo, run_policy):
    dockerfile = GOOD.replace("FROM base AS builder\n", "FROM base AS builder\nUSER 1000\n").replace(
        "USER 1000:1000\n", ""
    )
    code, output = run(repo, run_policy, dockerfile)
    assert code == 1 and "the final stage has no USER" in output


def test_dockerignore_must_start_with_ignore_all(repo, run_policy):
    code, output = run(repo, run_policy, GOOD, dockerignore="# comment\n!src/\n*\n")
    assert code == 1 and ".dockerignore:2: the first rule is '!src/'" in output
    assert run(repo, run_policy, GOOD, dockerignore="# comment\n\n*\n!src/\n")[0] == 0
    assert run(repo, run_policy, GOOD, dockerignore="# only comments\n")[0] == 1


def test_a_missing_dockerfile_is_cannot_run_not_a_pass(repo, run_policy):
    repo.write("README.md", "x")
    repo.commit()
    code, output = run_policy(SCRIPT, "--root", str(repo.root))
    assert code == 2 and "CANNOT RUN" in output
