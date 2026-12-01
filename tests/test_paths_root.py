"""P8a.5: ``BTMRI_ROOT`` moves the repository root (the container sets it); unset, nothing changes."""

from __future__ import annotations

from pathlib import Path

from btmri.utils import paths


def test_default_root_is_the_checkout(monkeypatch):
    monkeypatch.delenv(paths.ROOT_ENV, raising=False)
    assert paths.find_repo_root() == Path(paths.__file__).resolve().parents[3]
    assert (paths.find_repo_root() / "pyproject.toml").is_file()


def test_environment_variable_overrides_the_root(monkeypatch, tmp_path):
    monkeypatch.setenv(paths.ROOT_ENV, str(tmp_path))
    assert paths.find_repo_root() == tmp_path.resolve()


def test_blank_variable_is_ignored(monkeypatch):
    monkeypatch.setenv(paths.ROOT_ENV, "   ")
    assert paths.find_repo_root() == Path(paths.__file__).resolve().parents[3]
