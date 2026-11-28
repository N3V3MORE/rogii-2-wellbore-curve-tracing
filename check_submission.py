"""Check an upload file before sending it to Kaggle.

Accepts submission.csv or a .zip holding exactly one csv. Every id of sample_submission.csv must be present once,
every row must pass the official parser (data/metric.py, the same checks Kaggle runs: at most 300 curves, 5 million
points, valid numbers), and the file must have the columns id and curves. Prints a summary and exits with status 1
if anything is wrong, so a build script can stop before uploading.

  python check_submission.py outputs/submission.csv.zip [--sample data/sample_submission.csv]
"""

import argparse
import json
import sys
import zipfile
from pathlib import Path

import pandas as pd

import candidate_filter as cf


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("submission", type=Path)
    parser.add_argument("--sample", type=Path, default=Path(__file__).resolve().parent / "data" / "sample_submission.csv")
    args = parser.parse_args()

    if args.submission.suffix == ".zip":
        with zipfile.ZipFile(args.submission) as z:
            names = z.namelist()
            if len(names) != 1 or not names[0].endswith(".csv"):
                print(f"FAIL: the zip must hold exactly one csv, found {names}")
                return 1
            sub = pd.read_csv(z.open(names[0]), dtype=str)
    else:
        sub = pd.read_csv(args.submission, dtype=str)
    problems = []
    if list(sub.columns) != ["id", "curves"]:
        problems.append(f"columns are {list(sub.columns)}, expected ['id', 'curves']")
    ids = list(pd.read_csv(args.sample, dtype=str)["id"])
    if sub["id"].duplicated().any():
        problems.append(f"{int(sub['id'].duplicated().sum())} duplicated ids")
    missing = sorted(set(ids) - set(sub["id"]))
    unknown = sorted(set(sub["id"]) - set(ids))
    if missing:
        problems.append(f"{len(missing)} wells missing, e.g. {missing[:3]}")
    if unknown:
        problems.append(f"{len(unknown)} unknown ids, e.g. {unknown[:3]}")

    m = cf.load_metric()
    m.MAX_CURVES, m.MAX_POINTS = 300, 5_000_000  # the submission limits (load_metric lifts them for labelling)
    invalid, counts = 0, []
    for well, cell in zip(sub["id"], sub["curves"]):
        try:
            m._parse_curves(cell, m.ParticipantVisibleError, f"well {well}")
            counts.append(len(json.loads(cell)) if isinstance(cell, str) else 0)
        except Exception as error:
            invalid += 1
            if invalid <= 5:
                problems.append(str(error))
    if invalid:
        problems.append(f"{invalid} rows fail the official parser")
    empty = sum(c == 0 for c in counts)
    print(f"rows {len(sub)}, expected {len(ids)}, empty wells {empty}, "
          f"curves per well median {sorted(counts)[len(counts) // 2] if counts else 0}, max {max(counts, default=0)}")
    if empty > len(ids) * 0.02:
        problems.append(f"{empty} wells are empty: check for failed jobs")
    for p in problems:
        print("FAIL:", p)
    if not problems:
        print("OK: ready to upload")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
