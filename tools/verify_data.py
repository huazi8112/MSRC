"""Verify committed dataset and reported-result manifests."""

from __future__ import annotations

import csv
import hashlib
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def _verify(root: Path, manifest_path: Path) -> int:
    with manifest_path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    failures: list[str] = []
    for row in rows:
        path = root / row["relative_path"]
        if not path.is_file():
            failures.append(f"missing: {path}")
            continue
        if path.stat().st_size != int(row["size_bytes"]):
            failures.append(f"size mismatch: {path}")
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest.lower() != row["sha256"].lower():
            failures.append(f"hash mismatch: {path}")
    if failures:
        raise RuntimeError("\n".join(failures))
    return len(rows)


def main() -> None:
    data_count = _verify(ROOT / "data", ROOT / "data" / "MANIFEST.csv")
    result_count = _verify(
        ROOT / "results" / "reported",
        ROOT / "results" / "reported" / "MANIFEST.csv",
    )
    image_count = _verify(ROOT / "images", ROOT / "images" / "MANIFEST.csv")
    print(
        f"Verified {data_count} data files, {result_count} reported files, "
        f"and {image_count} image files."
    )


if __name__ == "__main__":
    main()
