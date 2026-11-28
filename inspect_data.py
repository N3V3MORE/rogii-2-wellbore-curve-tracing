"""Summarize downloaded ROGII scans without loading their pixels."""

import argparse
import csv
from collections import Counter
from pathlib import Path

from tifffile import TiffFile, TiffFileError


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "data",
        help="Directory containing the extracted Kaggle files (default: project data/).",
    )
    args = parser.parse_args()
    data_dir = args.data_dir.resolve()

    print(f"Data directory: {data_dir}")
    scans = sorted(
        path
        for path in data_dir.rglob("*")
        if path.suffix.lower() in {".tif", ".tiff"} and path.is_file()
    )
    sample = data_dir / "sample_submission.csv"
    if sample.is_file():
        with sample.open(encoding="utf-8-sig", newline="") as file:
            columns = next(csv.reader(file), [])
        print(f"Sample submission columns: {', '.join(columns) or '(empty)'}")

    if not scans:
        print("No TIFF scans found. Download and extract the Kaggle files into this directory.")
        return 1

    scans_by_folder = Counter(str(scan.parent.relative_to(data_dir)) for scan in scans)
    print(f"TIFF scans: {len(scans):,}")
    for folder, count in sorted(scans_by_folder.items()):
        print(f"  {folder}: {count:,}")

    first_scan = scans[0]
    try:
        with TiffFile(first_scan) as image:
            page = image.pages[0]
            print(
                f"Example: {first_scan.relative_to(data_dir)} "
                f"({page.imagewidth:,} × {page.imagelength:,} pixels)"
            )
    except (IndexError, OSError, TiffFileError) as error:
        print(f"Could not read {first_scan.relative_to(data_dir)}: {error}")
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
