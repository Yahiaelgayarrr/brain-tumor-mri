"""Write the numbers of ``compose_check.sh`` as JSON (P8a.5); kept apart so that the shell script stays simple."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--waited", type=int, required=True, help="seconds from the end of `up` to healthy")
    parser.add_argument("--bound", required=True, help="host address the port is published on")
    parser.add_argument("--status", type=int, required=True, help="HTTP status of /_stcore/health from the host")
    parser.add_argument("--flags", required=True, help="hardening flags as Docker reports them for the container")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    args.out.write_text(
        json.dumps(
            {
                "healthy_after_s": args.waited,
                "published_on": args.bound,
                "loopback_only": args.bound.startswith("127.0.0.1:"),
                "health_http_status": args.status,
                "container_host_config": args.flags,
            },
            indent=2,
        )
        + "\n"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
