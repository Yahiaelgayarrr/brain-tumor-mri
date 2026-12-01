"""Test tiers (D-022 item 1, Brief C1).

Why: CI is a clean CPU machine without data, weights or secrets. A tier marker says what a test needs, so CI can run exactly
the tests that can run there, instead of letting the others skip silently and look green.

``unit`` is the default and is added here to every test with no other tier. The other tiers (``models``, ``data``, ``gpu``)
may be combined with each other; combining one with ``unit`` is a contradiction and stops the run at collection. Plain
``pytest`` still runs every tier: no marker filter is set in the configuration.
"""

from __future__ import annotations

import pytest

RESOURCE_TIERS = ("models", "data", "gpu")


@pytest.hookimpl(tryfirst=True)  # before pytest applies "-m", so that the added "unit" marker can be selected
def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    contradictions = []
    for item in items:
        needs = [tier for tier in RESOURCE_TIERS if item.get_closest_marker(tier)]
        if item.get_closest_marker("unit"):
            if needs:
                contradictions.append(f"{item.nodeid}: unit + {', '.join(needs)}")
        elif not needs:
            item.add_marker(pytest.mark.unit)
    if contradictions:
        raise pytest.UsageError("'unit' cannot be combined with another test tier:\n  " + "\n  ".join(contradictions))
