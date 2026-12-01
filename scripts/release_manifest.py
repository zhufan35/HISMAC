#!/usr/bin/env python3
"""Generate FILE_MANIFEST.csv and SHA256SUMS.txt for the release."""

import csv
import hashlib
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
EXCLUDED_NAMES = {"FILE_MANIFEST.csv", "SHA256SUMS.txt"}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def category(relative):
    top = relative.parts[0]
    mapping = {
        "configs": "configuration",
        "data": "data",
        "models": "model",
        "training": "training",
        "evaluation": "evaluation",
        "experiments": "experiment driver",
        "analysis": "analysis",
        "scripts": "utility",
        "docs": "documentation",
        "utils": "utility",
    }
    return mapping.get(top, "project")


def main():
    rows = []
    checksum_lines = []
    for path in sorted(ROOT.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(ROOT)
        if path.name in EXCLUDED_NAMES or "__pycache__" in relative.parts:
            continue
        digest = sha256(path)
        rows.append(
            {
                "path": relative.as_posix(),
                "bytes": path.stat().st_size,
                "sha256": digest,
                "category": category(relative),
            }
        )
        checksum_lines.append("%s  %s" % (digest, relative.as_posix()))
    with (ROOT / "FILE_MANIFEST.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(rows[0]),
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)
    with (ROOT / "SHA256SUMS.txt").open(
        "w", newline="\n", encoding="utf-8"
    ) as handle:
        handle.write("\n".join(checksum_lines) + "\n")
    print("Wrote manifests for %d files" % len(rows))


if __name__ == "__main__":
    main()
