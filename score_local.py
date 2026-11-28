"""Score validation predictions with the organizer's Curve-PQ metric."""

import argparse
import importlib.util
from pathlib import Path
from statistics import fmean
import sys

import pandas as pd


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("truth", type=Path, help="Labeled CSV with id, curves, and zone.")
    parser.add_argument("predictions", type=Path, help="CSV or ZIP with id and curves.")
    parser.add_argument(
        "--metric",
        type=Path,
        default=Path(__file__).resolve().parent / "data" / "metric.py",
        help="Path to the official Kaggle metric.py.",
    )
    parser.add_argument(
        "--well-id",
        action="append",
        help="Score only this well. Repeat to select multiple wells.",
    )
    args = parser.parse_args()

    if not args.metric.is_file():
        parser.error(f"Official metric not found at {args.metric}")

    spec = importlib.util.spec_from_file_location("rogii_official_metric", args.metric)
    if spec is None or spec.loader is None:
        parser.error(f"Cannot load metric from {args.metric}")
    metric = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = metric
    spec.loader.exec_module(metric)

    try:
        truth = pd.read_csv(args.truth, usecols=["id", "curves", "zone"], dtype=str)
        predictions = pd.read_csv(args.predictions, usecols=["id", "curves"], dtype=str)
        if args.well_id:
            missing = sorted(set(args.well_id) - set(truth["id"]))
            if missing:
                parser.error(f"Well IDs missing from labels: {', '.join(missing)}")
            truth = truth[truth["id"].isin(args.well_id)]
            predictions = predictions[predictions["id"].isin(args.well_id)]

        per_well = metric.score_per_well(truth, predictions, "id")
        scores = {well_id: score for well_id, score in per_well.items() if score is not None}
        if not scores:
            parser.error("No selected wells have curves inside the evaluation zones.")
    except (OSError, ValueError, metric.ParticipantVisibleError) as error:
        parser.error(str(error))

    print(f"Curve-PQ: {fmean(scores.values()):.6f} ({len(scores):,} scorable wells)")
    print(f"Prediction rows: {len(predictions):,} / {len(truth):,} labeled wells")
    if len(scores) > 1:
        lowest = sorted(scores.items(), key=lambda item: item[1])[:5]
        print("Lowest scores: " + ", ".join(f"{well_id}={score:.4f}" for well_id, score in lowest))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
