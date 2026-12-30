"""Collect the BVGraph ``.properties`` files produced by the Java step into a table.

After ``BVGraph.store`` compresses an adjacency list it writes a ``.properties``
file next to it with entries such as ``bitsperlink``, ``bitspernode`` and
``compratio``. This script gathers those entries for every ordering so the
orderings can be compared side by side.

Usage::

    python tools/collect_properties.py outputs/ --output outputs/compression.csv
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

#: Entries worth comparing across orderings.
FIELDS = ("nodes", "arcs", "bitsperlink", "bitspernode", "compratio", "compressionflags")


def parse_properties(path: Path) -> dict[str, str]:
    """Parse a Java ``.properties`` file into a dict (``key=value`` per line)."""
    values: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        values[key.strip()] = value.strip()
    return values


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Directory holding the .properties files.")
    parser.add_argument(
        "--output", type=Path, default=Path("compression.csv"), help="CSV file to write."
    )
    args = parser.parse_args(argv)

    rows = []
    for path in sorted(args.directory.rglob("*.properties")):
        properties = parse_properties(path)
        rows.append({"ordering": path.stem, **{f: properties.get(f, "") for f in FIELDS}})

    if not rows:
        print(f"No .properties files found under {args.directory}")
        return 1

    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["ordering", *FIELDS])
        writer.writeheader()
        writer.writerows(rows)

    print(f"Wrote {len(rows)} rows to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
