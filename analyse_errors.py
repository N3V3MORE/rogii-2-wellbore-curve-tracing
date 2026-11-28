"""Break the Curve-PQ loss of a prediction file into its causes, window by window like the official metric.

Per window S = sum(F) / D with D = pairs + 0.5 * missed + 0.5 * spurious, so
1 - S = (pairs - sum(F)) / D + 0.5 * missed / D + 0.5 * spurious / D exactly:
  imperfect pairs   matched curves that do not follow the annotation closely enough
  missed            annotated curves without a match, split into
                      "ink found"     our curves cover most of it (a linking problem: cut or merged)
                      "ink not found" our curves do not cover it (a detection problem)
  spurious          our unmatched curves, split into
                      "on real line"  most of it lies on annotated ink (a fragment or merge leftover)
                      "off line"      it follows nothing that was annotated
Each part is averaged over windows, then wells, so the parts add up to 1 - score.
"""

import argparse
import importlib.util
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

COVER = 0.5  # share of a curve's points that must be near the other side to call it covered
SHARE = 0.2  # share that makes a curve count as one of the pieces in a split or a merge
PARTS = ("imperfect", "missed_ink_found", "missed_ink_not_found", "spurious_on_line", "spurious_off_line")
COUNTS = ("pairs", "missed", "spurious", "split_curves", "merged_curves")
M = None


def load_metric(path):
    spec = importlib.util.spec_from_file_location("rogii_official_metric", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def near_share(points, tree):
    """Share of points within TAU of the tree's points."""
    if tree is None or len(points) == 0:
        return 0.0
    distance, _ = tree.query(points, distance_upper_bound=M.TAU + 1e-9)
    return float(np.isfinite(distance).mean())


def window_breakdown(G, P):
    n_g, n_p = len(G), len(P)
    prec = np.zeros((n_p, n_g))
    rec = np.zeros((n_p, n_g))
    for i, p in enumerate(P):
        for j, g in enumerate(G):
            px0, py0, px1, py1 = p.bbox
            gx0, gy0, gx1, gy1 = g.bbox
            if px0 > gx1 + M.TAU or gx0 > px1 + M.TAU or py0 > gy1 + M.TAU or gy0 > py1 + M.TAU:
                continue
            prec[i, j] = near_share(p.pts, g.tree)
            rec[i, j] = near_share(g.pts, p.tree)
    total = prec + rec
    F = np.where(total > 0, 2 * prec * rec / np.where(total > 0, total, 1.0), 0.0)
    F[F < M.PAIR_F_MIN] = 0.0
    matched_g, matched_p, sum_f = set(), set(), 0.0
    if n_p:
        rows, cols = linear_sum_assignment(-F)
        for r, c in zip(rows, cols):
            if F[r, c] >= M.PAIR_F_MIN:
                matched_p.add(r)
                matched_g.add(c)
                sum_f += F[r, c]
    pairs = len(matched_g)
    missed, spurious = n_g - pairs, n_p - pairs
    denominator = pairs + 0.5 * missed + 0.5 * spurious

    pred_tree = cKDTree(np.concatenate([p.pts for p in P])) if n_p else None
    gt_tree = cKDTree(np.concatenate([g.pts for g in G]))
    missed_found = sum(near_share(G[j].pts, pred_tree) >= COVER for j in range(n_g) if j not in matched_g)
    spurious_on = sum(near_share(P[i].pts, gt_tree) >= COVER for i in range(n_p) if i not in matched_p)
    parts = {
        "imperfect": (pairs - sum_f) / denominator,
        "missed_ink_found": 0.5 * missed_found / denominator,
        "missed_ink_not_found": 0.5 * (missed - missed_found) / denominator,
        "spurious_on_line": 0.5 * spurious_on / denominator,
        "spurious_off_line": 0.5 * (spurious - spurious_on) / denominator,
    }
    counts = {
        "pairs": pairs,
        "missed": missed,
        "spurious": spurious,
        "split_curves": int(((rec >= SHARE).sum(axis=0) >= 2).sum()),
        "merged_curves": int(((prec >= SHARE).sum(axis=1) >= 2).sum()),
    }
    return sum_f / denominator, parts, counts


def analyse_well(job):
    well_id, gt_cell, zone_cell, pred_cell, chunk = job
    gt = M._parse_curves(gt_cell, ValueError, f"solution {well_id}")
    zone = M._parse_zone(zone_cell)
    pred = M._parse_curves(pred_cell, ValueError, f"well {well_id}") if isinstance(pred_cell, str) else []
    G_all, P_all = M._Parts(gt), M._Parts(pred)
    rows = []
    for top in np.arange(np.floor(zone[:, 1].min() / chunk) * chunk, zone[:, 3].max(), chunk):
        window = zone.copy()
        window[:, 1] = np.maximum(window[:, 1], top)
        window[:, 3] = np.minimum(window[:, 3], top + chunk)
        window = window[window[:, 3] > window[:, 1]]
        if len(window) == 0:
            continue
        G = G_all.window(window)
        if not G:
            continue
        score, parts, counts = window_breakdown(G, P_all.window(window))
        rows.append({"score": score, **parts, **counts})
    if not rows:
        return well_id, None
    frame = pd.DataFrame(rows)
    return well_id, {**frame.mean().to_dict(), "windows": len(frame), "sums": frame[list(COUNTS)].sum().to_dict()}


def init(metric_path):
    global M
    M = load_metric(metric_path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("truth", type=Path, help="Labeled CSV with id, curves and zone.")
    parser.add_argument("predictions", type=Path, help="Prediction CSV with id and curves.")
    parser.add_argument("--well-list", type=Path, help="File with one well ID per line (default: wells in predictions).")
    parser.add_argument("--metric", type=Path, default=Path(__file__).resolve().parent / "data" / "metric.py")
    parser.add_argument("--workers", type=int, default=0, help="Processes (default: all cores).")
    parser.add_argument("--per-well", type=Path, help="Also write one row per well to this CSV.")
    args = parser.parse_args()

    truth = pd.read_csv(args.truth, usecols=["id", "curves", "zone"], dtype=str).set_index("id")
    predictions = pd.read_csv(args.predictions, usecols=["id", "curves"], dtype=str).set_index("id")["curves"]
    if args.well_list:
        wells = [line.strip() for line in args.well_list.read_text().splitlines() if line.strip()]
    else:
        wells = list(predictions.index)
    missing = sorted(set(wells) - set(truth.index))
    if missing:
        parser.error(f"Well IDs missing from labels: {', '.join(missing[:5])}")
    jobs = [
        (w, truth.at[w, "curves"], truth.at[w, "zone"], predictions.get(w), 1600)
        for w in wells
    ]
    workers = args.workers or mp.cpu_count()
    context = mp.get_context("fork" if "fork" in mp.get_all_start_methods() else "spawn")
    with context.Pool(min(workers, len(jobs)), initializer=init, initargs=(str(args.metric),)) as pool:
        results = dict(pool.imap_unordered(analyse_well, jobs, chunksize=1))

    scored = {w: r for w, r in results.items() if r is not None}
    frame = pd.DataFrame.from_dict(scored, orient="index")
    print(f"Wells scored: {len(frame)} of {len(wells)}  (windows: {int(frame['windows'].sum()):,})")
    print(f"Score (same as the official metric): {frame['score'].mean():.4f}")
    print(f"Lost: {1 - frame['score'].mean():.4f}, made of")
    for part in PARTS:
        print(f"  {part:<22} {frame[part].mean():.4f}")
    sums = pd.DataFrame(list(frame["sums"])).sum()
    print("Totals over all windows: " + ", ".join(f"{name} {int(sums[name]):,}" for name in COUNTS))
    worst = frame["score"].sort_values().head(8)
    print("Lowest wells: " + ", ".join(f"{w}={s:.3f}" for w, s in worst.items()))
    if args.per_well:
        frame.drop(columns=["sums"]).to_csv(args.per_well, index_label="id")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
