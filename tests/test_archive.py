"""P7.7: ``make archive`` zips the tracked files of one commit under one folder, with no data, weights or logs."""

import shutil
import subprocess
import zipfile

import pytest

from btmri.utils.paths import REPO_ROOT


def make(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["make", "--no-print-directory", "archive", *args], cwd=REPO_ROOT, capture_output=True, text=True
    )


@pytest.mark.skipif(
    not (REPO_ROOT / ".git").exists() or shutil.which("make") is None, reason="needs a git clone and make"
)
def test_archive_of_head(tmp_path):
    assert make("REF=HEAD", f"DIST={tmp_path}").returncode == 0
    with zipfile.ZipFile(tmp_path / "brain-tumor-mri-HEAD.zip") as zf:
        names = zf.namelist()
    assert names and all(n.startswith("brain-tumor-mri-HEAD/") for n in names)
    assert "brain-tumor-mri-HEAD/configs/models.yaml" in names
    inner = [n.split("/", 1)[1] for n in names]
    assert not [n for n in inner if n.startswith(("data/", "models/", "logs/", "dist/", ".venv/")) or n.endswith(".pt")]


def test_archive_needs_a_ref():
    result = make("REF=")
    assert result.returncode != 0 and "usage" in result.stdout
