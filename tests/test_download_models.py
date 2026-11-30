"""P6.4 (D-021): the model download script, with small temporary files and a fake downloader (no network)."""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import pytest
import yaml

from btmri.utils.metrics_io import load_config, repo_path

sys.path.insert(0, str(repo_path("scripts")))
import download_models as dm  # noqa: E402
import make_release  # noqa: E402

CONTENT = {"best.pt": b"weights", "config.yaml": b"settings"}


def manifest() -> dict:
    files = [{"name": n, "asset": f"R-1__{n}", "size": len(b), "sha256": hashlib.sha256(b).hexdigest()}
             for n, b in CONTENT.items()]
    return {"tag": "t", "repo": "o/r", "models": [{"run_id": "R-1", "role": "classifier", "files": files}]}


class FakeFetch:
    def __init__(self, content: dict = CONTENT) -> None:
        self.content, self.calls = content, []

    def __call__(self, tag: str, repo: str, assets: list[str], out_dir: Path) -> None:
        self.calls.append(list(assets))
        for asset in assets:
            (out_dir / asset).write_bytes(self.content[asset.split("__")[1]])


def test_downloads_and_places_every_file(tmp_path: Path) -> None:
    fetch = FakeFetch()
    result = dm.sync(manifest(), tmp_path / "m", fetch=fetch)
    assert len(result["downloaded"]) == 2 and not result["verified"]
    assert {n: (tmp_path / "m" / "R-1" / n).read_bytes() for n in CONTENT} == CONTENT
    assert [p.name for p in (tmp_path / "m").iterdir()] == ["R-1"]          # no temporary folder left behind


def test_existing_good_file_is_skipped(tmp_path: Path) -> None:
    (tmp_path / "R-1").mkdir()
    (tmp_path / "R-1" / "best.pt").write_bytes(CONTENT["best.pt"])
    fetch = FakeFetch()
    result = dm.sync(manifest(), tmp_path, fetch=fetch)
    assert fetch.calls == [["R-1__config.yaml"]] and len(result["verified"]) == 1
    again = FakeFetch()
    assert len(dm.sync(manifest(), tmp_path, fetch=again)["verified"]) == 2 and not again.calls


def test_mismatching_file_is_an_error_and_is_not_overwritten(tmp_path: Path, capsys) -> None:
    (tmp_path / "R-1").mkdir()
    (tmp_path / "R-1" / "best.pt").write_bytes(b"other")
    fetch = FakeFetch()
    config = tmp_path / "models.yaml"
    config.write_text(yaml.safe_dump(manifest()))
    assert dm.main(["--dest", str(tmp_path), "--config", str(config)], fetch=fetch) == 1
    assert "sha256 differs" in capsys.readouterr().err
    assert (tmp_path / "R-1" / "best.pt").read_bytes() == b"other"
    assert not fetch.calls and not (tmp_path / "R-1" / "config.yaml").exists()


def test_corrupt_download_places_nothing(tmp_path: Path) -> None:
    with pytest.raises(dm.ModelFileError, match="does not match"):
        dm.sync(manifest(), tmp_path, fetch=FakeFetch({**CONTENT, "config.yaml": b"corrupt"}))
    assert not list(tmp_path.iterdir())


def test_verify_only_downloads_nothing(tmp_path: Path) -> None:
    fetch = FakeFetch()
    with pytest.raises(dm.ModelFileError, match="missing"):
        dm.sync(manifest(), tmp_path / "m", verify_only=True, fetch=fetch)
    assert not fetch.calls and not (tmp_path / "m").exists()


def test_release_stage_uses_flat_names_and_lists_every_sha(tmp_path: Path) -> None:
    (tmp_path / "models" / "R-1").mkdir(parents=True)
    for name, data in CONTENT.items():
        (tmp_path / "models" / "R-1" / name).write_bytes(data)
    assets = make_release.stage(manifest(), tmp_path / "models", tmp_path / "out", "abc1234")
    assert [a.name for a in assets] == ["R-1__best.pt", "R-1__config.yaml", "SHA256SUMS.txt"]
    sums, notes = (tmp_path / "out" / "SHA256SUMS.txt").read_text(), (tmp_path / "out" / "release_notes.md").read_text()
    for item in dm.model_files(manifest()):
        assert f"{item.sha256}  {item.asset}" in sums and item.sha256 in notes and "R-1" in notes


def test_models_yaml_matches_the_inference_config() -> None:
    released = load_config(repo_path("configs/models.yaml"))
    inference = load_config(repo_path("configs/p6_inference.yaml"))
    assert {m["role"]: m["run_id"] for m in released["models"]} == {k: inference[k]["run_id"]
                                                                    for k in ("classifier", "plane", "segmenter")}
    assert released["tag"] == "models-v1"


def test_models_yaml_matches_the_files_in_models() -> None:
    released = load_config(repo_path("configs/models.yaml"))
    items = dm.model_files(released)
    paths = [repo_path("models") / i.run_id / i.name for i in items]
    if not all(p.is_file() for p in paths):
        pytest.skip("models/ is absent (git-ignored)")
    assert [(p.stat().st_size, dm.sha256_of(p)) for p in paths] == [(i.size, i.sha256) for i in items]
