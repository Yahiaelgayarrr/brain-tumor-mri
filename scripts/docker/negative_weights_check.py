"""Stream a tar archive from stdin to stdout with ONE hex digit of ONE sha256 changed in configs/models.yaml.

Why (P8a.5, K1): the build must refuse weights whose sha256 differs from the record. To prove it, the image is
built from a copy of the repository in which the record is wrong. This filter makes that copy without touching
the working tree and without a temporary directory:
``git archive HEAD | python negative_weights_check.py | docker build --target weights -``.
Only the first ``sha256:`` line (the classifier's best.pt) is changed, by one digit. Standard library only.
"""

from __future__ import annotations

import io
import re
import sys
import tarfile

TARGET = "configs/models.yaml"
SHA_LINE = re.compile(r"(sha256: )([0-9a-f])([0-9a-f]{63})")


def flip_one_digit(text: str) -> str:
    """The text with the first digit of the first ``sha256:`` value replaced by the next hex digit (wrapping f -> 0)."""
    match = SHA_LINE.search(text)
    if not match:
        raise ValueError(f"no 'sha256: <64 hex digits>' line in {TARGET}")
    flipped = "0123456789abcdef"[(int(match[2], 16) + 1) % 16]
    return text[: match.start(2)] + flipped + text[match.end(2) :]


def filter_archive(source, sink) -> int:
    """Copy every member of the tar stream ``source`` to ``sink``, changing ``configs/models.yaml``.

    Returns the number of members copied.
    """
    count, changed = 0, False
    with (
        tarfile.open(fileobj=source, mode="r|") as reader,
        tarfile.open(fileobj=sink, mode="w|", format=tarfile.GNU_FORMAT) as writer,
    ):
        for member in reader:
            member.pax_headers = {}  # no pax records: Docker's tar detection wants a plain first header
            handle = reader.extractfile(member) if member.isfile() else None
            if member.name == TARGET and handle is not None:
                data = flip_one_digit(handle.read().decode("utf-8")).encode("utf-8")
                member.size = len(data)
                writer.addfile(member, io.BytesIO(data))
                changed = True
            else:
                writer.addfile(member, handle)
            count += 1
    if not changed:
        raise ValueError(f"{TARGET} is not in the archive")
    return count


def main() -> int:
    try:
        count = filter_archive(sys.stdin.buffer, sys.stdout.buffer)
    except (ValueError, tarfile.TarError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(f"copied {count} members; one sha256 digit of {TARGET} changed", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
