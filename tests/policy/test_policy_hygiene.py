"""Policy (b), repository hygiene: data, weights, credentials and large files fail, now and anywhere in the history."""

from __future__ import annotations

import policy_hygiene
import pytest

SCRIPT = "policy_hygiene.py"
LARGE = b"\0" * 11_000_000


def test_passes_on_code_only(repo, run_policy):
    repo.write("src/btmri/data/splits.py", "x = 1\n")  # data/ and models/ are forbidden at the root only
    repo.write("src/btmri/models/factory.py", "x = 1\n")
    repo.commit()
    for mode in ("--head", "--history"):
        assert run_policy(SCRIPT, mode, "--root", str(repo.root))[0] == 0


@pytest.mark.parametrize(
    "name, content, reason",
    [
        ("data/x.png", b"png", "under data/"),
        ("models/a.pt", b"w", "under models/"),
        ("logs/run.log", b"l", "under logs/"),
        ("notes/big.bin", LARGE, "11000000 bytes, limit 10000000"),
        ("a/weights.safetensors", b"w", "model weight file"),
        ("a/model.onnx", b"w", "model weight file"),
        ("kaggle.json", b"{}", "credential file name"),
        ("sub/.env", b"A=1", "credential file name"),
        ("keys/server.pem", b"k", "credential file name"),
        ("keys/id_rsa.pub", b"k", "credential file name"),
    ],
)
def test_head_fails_on_a_forbidden_file(repo, run_policy, name, content, reason):
    repo.write(name, content)
    repo.commit()
    code, output = run_policy(SCRIPT, "--head", "--root", str(repo.root))
    assert code == 1 and f"{name}: " in output and reason in output


def test_a_large_file_committed_and_deleted_is_found_by_history_only(repo, run_policy):
    repo.write("readme.txt", "x\n")
    repo.commit("start")
    repo.write("big.bin", LARGE)
    added = repo.commit("add a large file")
    repo.git("rm", "-q", "big.bin")
    repo.commit("delete it again")
    assert run_policy(SCRIPT, "--head", "--root", str(repo.root))[0] == 0
    code, output = run_policy(SCRIPT, "--history", "--root", str(repo.root))
    assert code == 1 and f"commit {added}: big.bin: 11000000 bytes" in output


def test_history_names_every_path_of_the_same_content(repo, run_policy):
    """git lists a blob once; the forbidden path must be found even when an allowed file has the same bytes."""
    repo.write("a_figure.png", b"same bytes")
    repo.write("data/x.png", b"same bytes")
    repo.commit()
    repo.git("rm", "-q", "data/x.png")
    repo.commit("remove")
    code, output = run_policy(SCRIPT, "--history", "--root", str(repo.root))
    assert code == 1 and "data/x.png: under data/" in output


def test_history_sees_other_branches(repo, run_policy):
    repo.write("readme.txt", "x\n")
    repo.commit()
    repo.git("checkout", "-q", "-b", "side")
    repo.write("models/a.ckpt", b"w")
    repo.commit()
    repo.git("checkout", "-q", "main")
    code, output = run_policy(SCRIPT, "--history", "--root", str(repo.root))
    assert code == 1 and "models/a.ckpt" in output


def test_size_limit_is_exclusive():
    assert not policy_hygiene.violations_of("a.bin", policy_hygiene.MAX_BYTES)
    assert policy_hygiene.violations_of("a.bin", policy_hygiene.MAX_BYTES + 1)


def test_this_repository_passes_head(run_policy):
    code, output = run_policy(SCRIPT, "--head")
    assert code == 0, output
