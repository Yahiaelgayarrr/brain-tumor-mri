"""P8a.5 (D-023, Brief K1): the runtime requirements file, its root list and its drift check, on small made-up inputs.

Each check has a failing case: a package in the runtime file but not in ci-cpu, a changed pin, a changed hash,
a forbidden tool, a missing root, a closure that wants a package nobody tested. No network, no installation.
"""

from __future__ import annotations

import sys

import pytest

from btmri.utils.paths import REPO_ROOT

sys.path.insert(0, str(REPO_ROOT / "scripts" / "ci"))
import check_ci_requirements as drift  # noqa: E402
import gen_ci_requirements as gen  # noqa: E402

SPEC_YAML = """
roots:
  - {name: torch, reason: "the models"}
  - {name: Pillow, reason: "image decoding"}
overrides:
  - {name: setuptools, reason: "torch only needs it to compile C++"}
forbidden:
  - {pattern: "pytest*", reason: "test runner"}
  - {pattern: "setuptools", reason: "build backend"}
"""
CI_PINS = {
    "numpy": "2.4.6",
    "pillow": "13.0.0",
    "pytest": "9.2.0",
    "pytest-cov": "7.1.0",
    "setuptools": "84.2.1",
    "torch": "2.15.0+cpu",
}
CLOSURE = {"numpy", "pillow", "torch"}


def hashed(pins: dict[str, str], mark: str = "a") -> str:
    """A file shaped like ``ci-cpu.txt``: pin, two hashes, ``# via`` and ``# from`` lines."""
    blocks = []
    for name, version in sorted(pins.items()):
        index = gen.TORCH_INDEX if name == "torch" else gen.PYPI
        blocks.append(
            f"{name}=={version} \\\n    --hash=sha256:{mark * 64} \\\n    --hash=sha256:{'b' * 64}\n"
            f"    # via -r ci-cpu.in\n    # from {index}\n"
        )
    return "".join(blocks)


SPEC = gen.parse_runtime_spec(SPEC_YAML)
CI_TEXT = hashed(CI_PINS)


def fixed_closure(names: set[str]):
    return lambda spec, ci_text: set(names)


# ------------------------------------------------------------------ spec
def test_spec_normalises_names_and_keeps_the_patterns():
    assert SPEC.roots == ("torch", "pillow")
    assert SPEC.overrides == ("setuptools",)
    assert SPEC.forbidden == ("pytest*", "setuptools")


@pytest.mark.parametrize(
    "yaml_text",
    [
        "roots: []\n",
        'roots:\n  - {name: torch, reason: ""}\n',
        "roots:\n  - {name: torch}\n",
        'roots:\n  - {name: torch, reason: "x"}\nforbidden:\n  - {pattern: "pytest*"}\n',
    ],
)
def test_spec_without_a_reason_or_without_roots_is_refused(yaml_text):
    with pytest.raises(gen.RequirementsError):
        gen.parse_runtime_spec(yaml_text)


def test_committed_spec_has_a_reason_for_every_entry():
    spec = gen.parse_runtime_spec(gen.RUNTIME_SPEC.read_text(encoding="utf-8"))
    assert {"torch", "streamlit", "pyyaml"} <= set(spec.roots)
    assert "setuptools" in spec.overrides and "pytest*" in spec.forbidden


# ------------------------------------------------------------------ generation
def test_runtime_file_keeps_the_exact_pins_hashes_and_index_of_ci_cpu():
    text = gen.generate_runtime(CI_TEXT, SPEC, closure=fixed_closure(CLOSURE))
    runtime, ci = gen.parse_blocks(text), gen.parse_blocks(CI_TEXT)
    assert set(runtime) == CLOSURE
    assert all(runtime[n] == ci[n] for n in runtime)
    assert "# Packages: 3" in text and "pytest" in next(ln for ln in text.splitlines() if "not shipped" in ln)
    assert "# via" not in text


def test_generated_file_passes_its_own_drift_check():
    text = gen.generate_runtime(CI_TEXT, SPEC, closure=fixed_closure(CLOSURE))
    assert gen.runtime_problems(CI_TEXT, text, SPEC, gen.overrides_text(SPEC)) == []


@pytest.mark.parametrize(
    "closure, fragment",
    [
        (CLOSURE | {"mystery"}, "mystery: in the runtime closure but not in ci-cpu.txt"),
        (CLOSURE - {"pillow"}, "root pillow: missing from the closure"),
        (CLOSURE | {"pytest"}, "pytest: matches the forbidden pattern 'pytest*'"),
        (CLOSURE | {"setuptools"}, "setuptools: matches the forbidden pattern 'setuptools'"),
    ],
)
def test_generator_refuses_a_bad_closure(closure, fragment):
    with pytest.raises(gen.RequirementsError, match="runtime closure rejected") as caught:
        gen.generate_runtime(CI_TEXT, SPEC, closure=fixed_closure(closure))
    assert fragment in str(caught.value)


def test_override_file_cuts_exactly_the_listed_edges():
    text = gen.overrides_text(SPEC)
    lines = [line for line in text.splitlines() if not line.startswith("#")]
    assert lines == ['setuptools ; python_version < "0"']


# ------------------------------------------------------------------ drift check (failing cases)
def good_runtime() -> str:
    return gen.generate_runtime(CI_TEXT, SPEC, closure=fixed_closure(CLOSURE))


def test_drift_check_catches_a_package_that_is_not_in_ci_cpu():
    extra = good_runtime() + hashed({"mystery": "1.0"})
    problems = gen.runtime_problems(CI_TEXT, extra, SPEC, gen.overrides_text(SPEC))
    assert problems == ["mystery: in runtime-cpu.txt but not in ci-cpu.txt"]


def test_drift_check_catches_a_changed_pin():
    changed = good_runtime().replace("numpy==2.4.6", "numpy==2.4.7")
    problems = gen.runtime_problems(CI_TEXT, changed, SPEC, gen.overrides_text(SPEC))
    assert len(problems) == 1 and problems[0].startswith("numpy: pin, hashes or index differ")


def test_drift_check_catches_a_changed_hash():
    changed = good_runtime().replace("a" * 64, "c" * 64, 1)
    problems = gen.runtime_problems(CI_TEXT, changed, SPEC, gen.overrides_text(SPEC))
    assert len(problems) == 1 and "differ from ci-cpu.txt" in problems[0]


def test_drift_check_catches_a_forbidden_tool_even_if_ci_cpu_has_it():
    with_tool = good_runtime() + gen.render_blocks(gen.parse_blocks(CI_TEXT), ["pytest"])
    problems = gen.runtime_problems(CI_TEXT, with_tool, SPEC, gen.overrides_text(SPEC))
    assert problems == ["pytest: forbidden in the runtime file (pattern 'pytest*')"]


def test_drift_check_catches_a_missing_root_and_a_stale_override_file():
    without_torch = gen.render_blocks(gen.parse_blocks(CI_TEXT), ["numpy", "pillow"])
    problems = gen.runtime_problems(CI_TEXT, without_torch, SPEC, "stale\n")
    assert "root torch is missing from runtime-cpu.txt" in problems
    assert any(p.startswith("runtime-overrides.txt is not what") for p in problems)


def test_drift_check_function_of_the_script_uses_the_same_rules():
    assert drift.check_runtime(CI_TEXT, good_runtime(), SPEC_YAML, gen.overrides_text(SPEC)) == []
    assert drift.check_runtime(
        CI_TEXT, good_runtime().replace("pillow", "pillows"), SPEC_YAML, gen.overrides_text(SPEC)
    )


# ------------------------------------------------------------------ the committed files
def test_committed_runtime_files_agree_with_ci_cpu_and_the_spec():
    ci = gen.RUNTIME_OUTPUT.parent / "ci-cpu.txt"
    problems = drift.check_runtime(
        ci.read_text(encoding="utf-8"),
        gen.RUNTIME_OUTPUT.read_text(encoding="utf-8"),
        gen.RUNTIME_SPEC.read_text(encoding="utf-8"),
        gen.OVERRIDES_OUTPUT.read_text(encoding="utf-8"),
    )
    assert problems == []


def test_committed_runtime_file_is_smaller_than_ci_cpu_and_has_no_build_or_test_tools():
    runtime = gen.parse_blocks(gen.RUNTIME_OUTPUT.read_text(encoding="utf-8"))
    ci = gen.parse_blocks((gen.RUNTIME_OUTPUT.parent / "ci-cpu.txt").read_text(encoding="utf-8"))
    assert 0 < len(runtime) < len(ci)
    for tool in ("pytest", "coverage", "ruff", "setuptools", "pip", "wheel", "jupyter-core", "kaggle", "seaborn"):
        assert tool not in runtime, tool


# ------------------------------------------------------------------ slicing the build backend out of ci-cpu.txt
def test_slice_gives_only_the_named_blocks_with_their_hashes():
    sliced = gen.slice_requirements(CI_TEXT, ["setuptools"])
    blocks = gen.parse_blocks(sliced)
    assert list(blocks) == ["setuptools"] and blocks["setuptools"] == gen.parse_blocks(CI_TEXT)["setuptools"]


def test_slice_of_an_unknown_package_is_an_error():
    with pytest.raises(gen.RequirementsError, match="not in the requirements file: wheel"):
        gen.slice_requirements(CI_TEXT, ["wheel"])
