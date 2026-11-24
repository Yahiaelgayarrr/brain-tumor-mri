"""Pretty-print run records: ``python -m btmri.utils.show <json> ...``."""
from __future__ import annotations

import json
import sys


def show(path: str) -> None:
    """Print run_id, timestamp, git hash and the metrics block of one JSON file."""
    rec = json.load(open(path))
    print(f"== {path}")
    for k in ("run_id", "timestamp", "git_hash", "git_dirty"):
        print(f"{k}: {rec.get(k)}")
    print("metrics:")
    print(json.dumps(rec.get("metrics"), indent=2, ensure_ascii=False))


def main(argv: list[str]) -> None:
    if not argv:
        print("usage: python -m btmri.utils.show <json> [<json> ...]")
        sys.exit(1)
    for p in argv:
        show(p)


if __name__ == "__main__":
    main(sys.argv[1:])
