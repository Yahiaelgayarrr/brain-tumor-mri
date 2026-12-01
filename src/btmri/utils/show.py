"""Pretty-print JSON run records: ``python -m btmri.utils.show <json…> [--keys k1,k2]``.

Why: lets a reader (and the Director) look at any reported number without opening the JSON by hand.
Each file is flattened to ``dotted.key = value`` lines; lists longer than 20 items are truncated with a count.
"""

from __future__ import annotations

import argparse
import json
from typing import Any

MAX_LIST = 20


def flatten(obj: Any, prefix: str = "", max_list: int = MAX_LIST) -> list[tuple[str, Any]]:
    """Flatten nested dicts/lists into (dotted.key, value) pairs.

    Lists with more than ``max_list`` items keep the first ``max_list`` and add a ``<key>.__truncated__``
    line stating how many items were omitted. Empty containers are kept as ``{}`` / ``[]`` leaves.
    """
    out: list[tuple[str, Any]] = []
    if isinstance(obj, dict):
        if not obj and prefix:
            return [(prefix, {})]
        for k, v in obj.items():
            out += flatten(v, f"{prefix}.{k}" if prefix else str(k), max_list)
    elif isinstance(obj, list):
        if not obj and prefix:
            return [(prefix, [])]
        for i, v in enumerate(obj[:max_list]):
            out += flatten(v, f"{prefix}[{i}]", max_list)
        if len(obj) > max_list:
            out.append((f"{prefix}.__truncated__", f"{len(obj) - max_list} more items (total {len(obj)})"))
    else:
        out.append((prefix, obj))
    return out


def show(path: str, keys: list[str] | None = None) -> None:
    """Print one JSON file flattened; ``keys`` keeps only lines whose key starts with one of the prefixes."""
    with open(path) as fh:
        rec = json.load(fh)
    print(f"== {path}")
    for k, v in flatten(rec):
        if keys is None or any(k.startswith(p) for p in keys):
            print(f"{k} = {v}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("files", nargs="+")
    ap.add_argument("--keys", default=None, help="comma-separated key prefixes to keep")
    a = ap.parse_args(argv)
    keys = a.keys.split(",") if a.keys else None
    for p in a.files:
        show(p, keys)


if __name__ == "__main__":
    main()
