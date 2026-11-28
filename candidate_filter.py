"""Learned filter: keep or drop every candidate curve inside every 1,600-row scoring window.

The official metric cuts curves into windows of 1,600 rows (aligned to multiples of 1,600) and matches them inside
each window, so a curve may be broken at window edges for free. This filter therefore decides per (curve, window)
piece. Labels copy the metric: inside each window the pieces are matched to the annotated curves with the
official Hungarian matching; a matched piece is useful (1), an unmatched one is spurious or a duplicate (0).
A second label, label_good, marks pieces that would match on their own (see window_labels).

  features  python candidate_filter.py features --wells W.txt --candidates C.csv --cache DIR [--scan-dir DIR]
                [--truth T.csv] --out F.parquet [--workers N]
  train     python candidate_filter.py train --features F1.parquet [F2.parquet ...] --model M.pkl
                [--label matched|good]
  apply     python candidate_filter.py apply --wells W.txt --candidates C.csv --features F.parquet
                (--model M.pkl | --oracle) --out P.csv [--threshold 0.1] [--nms 0.3] [--workers N]

Best setting so far (2026-11-28): pooled candidates, --threshold 0.1 --nms 0.3.
"""

import argparse
import importlib.util
import json
import multiprocessing as mp
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
CHUNK = 1600
TAU = 4.0
M = None
FEATURES = [
    "piece_len", "piece_parts", "piece_dy", "piece_x", "curve_len", "curve_dy", "curve_frac", "curve_rank",
    "n_curves", "well_h", "well_w", "prob_mean", "prob_p10", "prob_min", "col_std", "col_dark", "emb_spread",
    "emb_found", "dir_agree", "dup_longer", "dup_any", "n_near",
]


# Fixed codes for the linkers that feed the pool, so the filter's "which linker made this" feature means the same
# thing whatever order pool_candidates.py received its inputs in. Older pools stored positions (0..4) in this order.
SOURCES = {"group15": 0, "group10": 1, "group25": 2, "organizer": 3, "tracker": 4}


def source_code(value):
    """Code of a source given by name (new pools) or by number (older pools)."""
    if isinstance(value, str):
        if value not in SOURCES:
            raise ValueError(f"unknown candidate source {value!r}; add it to SOURCES")
        return SOURCES[value]
    return int(value)


def load_metric(path=ROOT / "data" / "metric.py"):
    global M
    if M is None:
        spec = importlib.util.spec_from_file_location("rogii_official_metric", path)
        M = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = M
        spec.loader.exec_module(M)
        # labelling pooled candidates may exceed the submission limits; only the final file must respect them
        M.MAX_CURVES = 10 ** 6
        M.MAX_POINTS = 10 ** 9
    return M


def parts_of(curve):
    out, cur = [], []
    for p in curve + [None]:
        if p is None:
            if len(cur) >= 2:
                out.append(np.asarray(cur, float))
            cur = []
        else:
            cur.append(p)
    return out


def clip_rows(part, y0, y1):
    """Sub-polylines of a polyline restricted to rows y0 <= y < y1, with interpolated end points."""
    pieces, cur = [], []
    for a, b in zip(part[:-1], part[1:]):
        ya, yb = a[1], b[1]
        lo, hi = min(ya, yb), max(ya, yb)
        if hi < y0 or lo >= y1:
            if cur:
                pieces.append(np.array(cur))
                cur = []
            continue
        if yb == ya:
            ta, tb = 0.0, 1.0
        else:
            t0, t1 = (y0 - ya) / (yb - ya), (y1 - 1e-6 - ya) / (yb - ya)
            ta, tb = max(0.0, min(t0, t1)), min(1.0, max(t0, t1))
        pa, pb = a + (b - a) * ta, a + (b - a) * tb
        if not cur:
            cur = [pa]
        elif np.hypot(*(cur[-1] - pa)) > 1e-6:
            pieces.append(np.array(cur))
            cur = [pa]
        cur.append(pb)
        if tb < 1.0:
            pieces.append(np.array(cur))
            cur = []
    if cur:
        pieces.append(np.array(cur))
    return [p for p in pieces if len(p) >= 2 and np.hypot(*np.diff(p, axis=0).T).sum() > 0]


def densify(polys, step=2.0):
    pts = []
    for p in polys:
        seg = np.hypot(*np.diff(p, axis=0).T)
        s = np.concatenate([[0], np.cumsum(seg)])
        t = np.arange(0, s[-1] + 1e-9, step)
        pts.append(np.column_stack([np.interp(t, s, p[:, 0]), np.interp(t, s, p[:, 1])]))
    return np.concatenate(pts) if pts else np.zeros((0, 2))


def well_pieces(curves, H, W):
    """[(curve index, window index, sub-polylines)] for every curve and window it touches."""
    out = []
    for k, curve in enumerate(curves):
        parts = parts_of(curve)
        if not parts:
            continue
        ys = np.concatenate([p[:, 1] for p in parts])
        for w in range(int(ys.min() // CHUNK), int(ys.max() // CHUNK) + 1):
            polys = [q for p in parts for q in clip_rows(p, w * CHUNK, (w + 1) * CHUNK)]
            if polys:
                out.append((k, w, polys))
    return out


def piece_features(well_id, curves, prob, image, feats):
    from scipy.spatial import cKDTree

    H, W = prob.shape
    pieces = well_pieces(curves, H, W)
    curve_len = np.zeros(len(curves))
    curve_dy = np.zeros(len(curves))
    for k, c in enumerate(curves):
        ps = parts_of(c)
        if ps:
            curve_len[k] = sum(np.hypot(*np.diff(p, axis=0).T).sum() for p in ps)
            ys = np.concatenate([p[:, 1] for p in ps])
            curve_dy[k] = ys.max() - ys.min()
    rank = np.empty(len(curves))
    rank[np.argsort(-curve_len)] = np.arange(len(curves))
    dense = [densify(polys) for _, _, polys in pieces]
    by_window = {}
    for i, (k, w, _) in enumerate(pieces):
        by_window.setdefault(w, []).append(i)
    rows = []
    E = feats["emb"].shape[1]
    for w, idxs in by_window.items():
        trees = {i: cKDTree(dense[i]) for i in idxs if len(dense[i])}
        for i in idxs:
            k, _, polys = pieces[i]
            pts = dense[i]
            if len(pts) == 0:
                continue
            xi = np.clip(np.rint(pts[:, 0]).astype(int), 0, W - 1)
            yi = np.clip(np.rint(pts[:, 1]).astype(int), 0, H - 1)
            pv = prob[yi, xi].astype(float) / 255
            col = image[yi, xi].astype(float)
            flat = yi.astype(np.int64) * W + xi
            pos = np.clip(np.searchsorted(feats["idx"], flat), 0, max(len(feats["idx"]) - 1, 0))
            found = feats["idx"][pos] == flat if len(feats["idx"]) else np.zeros(len(flat), bool)
            if found.sum() >= 2:
                e = feats["emb"][pos[found]].astype(float)
                spread = float(np.linalg.norm(e - e.mean(0), axis=1).mean())
                d = feats["dir"][pos[found]].astype(float) / 127
                seg = np.diff(pts, axis=0)
                ang = np.arctan2(seg[:, 1], seg[:, 0])
                gd = np.column_stack([np.cos(2 * ang), np.sin(2 * ang)])
                fi = np.flatnonzero(found[:-1])
                agree = float((d[: len(fi)] * gd[fi]).sum(1).mean()) if len(fi) else 0.0
            else:
                spread, agree = 3.0, 0.0
            dup_longer = dup_any = 0.0
            n_near = 0
            for j in idxs:
                if j == i or j not in trees:
                    continue
                dist, _ = trees[j].query(pts, distance_upper_bound=TAU)
                share = float(np.isfinite(dist).mean())
                if share > 0.2:
                    n_near += 1
                dup_any = max(dup_any, share)
                if curve_len[pieces[j][0]] > curve_len[k]:
                    dup_longer = max(dup_longer, share)
            plen = sum(np.hypot(*np.diff(p, axis=0).T).sum() for p in polys)
            rows.append({
                "well": well_id, "curve": k, "window": w,
                "piece_len": plen, "piece_parts": len(polys), "piece_dy": float(np.ptp(pts[:, 1])) / CHUNK,
                "piece_x": float(pts[:, 0].mean()) / W, "curve_len": curve_len[k], "curve_dy": curve_dy[k],
                "curve_frac": plen / max(curve_len[k], 1), "curve_rank": rank[k], "n_curves": len(curves),
                "well_h": H, "well_w": W, "prob_mean": pv.mean(), "prob_p10": np.percentile(pv, 10),
                "prob_min": pv.min(), "col_std": float(col.std(0).mean()), "col_dark": float(255 - col.mean()),
                "emb_spread": spread, "emb_found": float(found.mean()), "dir_agree": agree,
                "dup_longer": dup_longer, "dup_any": dup_any, "n_near": n_near,
            })
    return pd.DataFrame(rows)


def window_labels(gt_cell, zone_cell, curves, frame):
    """Two labels per piece, NaN where the metric ignores the piece (outside the zone or too short there):
    label        1 if the official matching pairs it inside its window, else 0. With several near-identical
                 candidates only one is paired, so the copies are labelled 0 although they look the same.
    label_good   1 if the piece would pair with some annotated curve on its own (best F >= 0.5), regardless of
                 rival copies. Choosing one copy is left to suppress_duplicates."""
    m = load_metric()
    gt = m._parse_curves(gt_cell, ValueError, "solution")
    zone = m._parse_zone(zone_cell)
    pred = m._parse_curves(json.dumps(curves), ValueError, "pred") if curves else []
    G_all, P_all = m._Parts(gt), m._Parts(pred)
    label, good = {}, {}
    for top in np.arange(np.floor(zone[:, 1].min() / CHUNK) * CHUNK, zone[:, 3].max(), CHUNK):
        zc = zone.copy()
        zc[:, 1] = np.maximum(zc[:, 1], top)
        zc[:, 3] = np.minimum(zc[:, 3], top + CHUNK)
        zc = zc[zc[:, 3] > zc[:, 1]]
        if len(zc) == 0:
            continue
        G = G_all.window(zc)
        if not G:
            continue
        cand = np.flatnonzero((P_all.ymax >= zc[:, 1].min()) & (P_all.ymin <= zc[:, 3].max())) if len(pred) else []
        P, pidx = [], []
        for i in cand:
            c = m._prepare_sampled([P_all.curves[i]], zc)
            if c is not None:
                P.append(c)
                pidx.append(int(i))
        w = int(top // CHUNK)
        if not P:
            continue
        F = np.zeros((len(P), len(G)))
        for a, pc in enumerate(P):
            for b, gc in enumerate(G):
                F[a, b] = m._pair_f(pc, gc)
        from scipy.optimize import linear_sum_assignment

        r, c = linear_sum_assignment(-F)
        matched = {pidx[a] for a, b in zip(r, c) if F[a, b] >= m.PAIR_F_MIN}
        best = F.max(axis=1) if len(G) else np.zeros(len(P))
        for a, i in enumerate(pidx):
            label[(i, w)] = 1.0 if i in matched else 0.0
            good[(i, w)] = 1.0 if best[a] >= m.PAIR_F_MIN else 0.0
    keys = list(zip(frame["curve"].astype(int), frame["window"].astype(int)))
    return (pd.Series([label.get(k, np.nan) for k in keys], index=frame.index),
            pd.Series([good.get(k, np.nan) for k in keys], index=frame.index))


def _features_job(job):
    well_id, scan, prob_path, feat_path, cand_cell, gt_cell, zone_cell = job
    from PIL import Image

    Image.MAX_IMAGE_PIXELS = None
    curves = json.loads(cand_cell) if isinstance(cand_cell, str) else []
    if not curves:
        return pd.DataFrame()
    prob = np.asarray(Image.open(prob_path))
    image = np.asarray(Image.open(scan).convert("RGB"))
    with np.load(feat_path) as f:
        feats = {"idx": f["idx"], "emb": f["emb"], "dir": f["dir"]}
    frame = piece_features(well_id, curves, prob, image, feats)
    if gt_cell is not None and len(frame):
        frame["label"], frame["label_good"] = window_labels(gt_cell, zone_cell, curves, frame)
    return frame


def build_features(args):
    wells = [w.strip() for w in args.wells.read_text().split() if w.strip()]
    cand = pd.read_csv(args.candidates, dtype=str).set_index("id")["curves"]
    truth = pd.read_csv(args.truth, dtype=str).set_index("id") if args.truth else None
    jobs = [(w, str(args.data_dir / f"train_images_b12/{w}.tif") if args.scan_dir is None else str(args.scan_dir / f"{w}.tif"),
             str(args.cache / f"{w}.png"), str(args.cache / f"{w}.npz"), cand.get(w),
             truth.at[w, "curves"] if truth is not None else None,
             truth.at[w, "zone"] if truth is not None else None) for w in wells]
    with mp.get_context("spawn").Pool(args.workers, initializer=load_metric) as pool:
        frames = pool.map(_features_job, jobs, chunksize=1)
    out = pd.concat([f for f in frames if len(f)], ignore_index=True)
    table = pd.read_csv(args.candidates, dtype=str)
    if "src" in table.columns:  # pooled candidates: which linker produced each curve
        src = {w: json.loads(s) for w, s in zip(table["id"], table["src"]) if isinstance(s, str)}
        out["src"] = [source_code(src.get(w, [])[c]) if c < len(src.get(w, [])) else -1
                      for w, c in zip(out["well"], out["curve"])]
    out.to_parquet(args.out)
    lab = out["label"].dropna() if "label" in out else pd.Series(dtype=float)
    print(f"{len(out):,} pieces from {len(wells)} wells; labelled {len(lab):,}, useful share {lab.mean():.3f}")


def train(args):
    from sklearn.ensemble import HistGradientBoostingClassifier

    target = "label_good" if args.label == "good" else "label"
    frames = [pd.read_parquet(p) for p in args.features]
    frame = pd.concat(frames, ignore_index=True)
    if target not in frame.columns:
        raise SystemExit(f"{target} is missing: rebuild the features with this version of the script")
    frame = frame.dropna(subset=[target])
    features = FEATURES + [c for c in ("src",) if c in frame.columns]
    clf = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, max_leaf_nodes=31, random_state=0)
    clf.fit(frame[features], frame[target].astype(int), sample_weight=np.sqrt(frame["piece_len"].clip(1)))
    pickle.dump({"clf": clf, "features": features, "label": target}, open(args.model, "wb"))
    print(f"trained on {len(frame):,} pieces from {frame['well'].nunique()} wells "
          f"({len(features)} features, target {target})")


def filter_curves(curves, frame, keep):
    """Rebuild every curve from its kept window pieces (a null where kept pieces are not adjacent)."""
    kept = {(int(c), int(w)) for c, w, k in zip(frame["curve"], frame["window"], keep) if k}
    out = []
    for k, curve in enumerate(curves):
        parts = parts_of(curve)
        if not parts:
            continue
        ys = np.concatenate([p[:, 1] for p in parts])
        new = []
        for w in range(int(ys.min() // CHUNK), int(ys.max() // CHUNK) + 1):
            if (k, w) not in kept:
                continue
            for q in [q for p in parts for q in clip_rows(p, w * CHUNK, (w + 1) * CHUNK)]:
                pts = np.rint(q).astype(int).tolist()
                # continue the line only where the previous kept piece ends at this piece's start
                if new and np.hypot(new[-1][0] - pts[0][0], new[-1][1] - pts[0][1]) > 3:
                    new.append(None)
                new += pts
        if len([p for p in new if p is not None]) >= 2:
            out.append(new)
    return out


def suppress_duplicates(curves, frame, keep, max_share):
    """Within each window keep the most likely piece first; drop any other piece of which more than max_share of
    the points lie within TAU of an already kept piece (several candidates tracing the same curve)."""
    from scipy.spatial import cKDTree

    geometry = {(k, w): polys for k, w, polys in well_pieces(curves, 0, 0)}
    keep = keep.copy()
    order = np.argsort(-frame["p"].values)
    kept_points = {}
    rows = frame[["curve", "window"]].values
    for r in order:
        if not keep[r]:
            continue
        k, w = int(rows[r, 0]), int(rows[r, 1])
        pts = densify(geometry.get((k, w), []))
        if len(pts) == 0:
            keep[r] = False
            continue
        trees = kept_points.get(w, [])
        duplicate = False
        for tree in trees:
            dist, _ = tree.query(pts, distance_upper_bound=TAU)
            if np.isfinite(dist).mean() > max_share:
                duplicate = True
                break
        if duplicate:
            keep[r] = False
        else:
            kept_points.setdefault(w, []).append(cKDTree(pts))
    return keep


def _apply_well(job):
    w, cell, f, threshold, nms = job
    curves = json.loads(cell) if isinstance(cell, str) else []
    keep = (f["p"] >= threshold).values
    if nms < 1.0 and keep.any():
        keep = suppress_duplicates(curves, f, keep, nms)
    # the metric allows 300 curves per well: if more survive, keep the curves with the most kept, likely ink
    kept = f[keep]
    if kept["curve"].nunique() > 300:
        support = (kept["p"] * kept["piece_len"]).groupby(kept["curve"]).sum().sort_values(ascending=False)
        allowed = set(support.index[:300])
        keep = keep & f["curve"].isin(allowed).values
    return w, json.dumps(filter_curves(curves, f, keep), separators=(",", ":"))


def _load_filter(path):
    """(classifier, feature list). Older files hold only the classifier and use FEATURES."""
    obj = pickle.load(open(path, "rb"))
    return (obj["clf"], obj["features"]) if isinstance(obj, dict) else (obj, FEATURES)


def apply(args):
    frame = pd.read_parquet(args.features)
    cand = pd.read_csv(args.candidates, dtype=str).set_index("id")["curves"]
    wells = [w.strip() for w in args.wells.read_text().split() if w.strip()]
    if args.oracle:
        # perfect selection: keep exactly the pieces the official matching counts as matched (needs --truth labels)
        frame["p"] = frame["label"].fillna(0.0)
    else:
        clf, features = _load_filter(args.model)
        frame["p"] = clf.predict_proba(frame[features])[:, 1]
    groups = dict(tuple(frame.groupby("well")))
    empty = frame.iloc[:0]
    jobs = [(w, cand.get(w), groups.get(w, empty), args.threshold, args.nms) for w in wells]
    if args.workers > 1:
        with mp.get_context("spawn").Pool(args.workers) as pool:
            rows = pool.map(_apply_well, jobs, chunksize=1)
    else:
        rows = [_apply_well(j) for j in jobs]
    pd.DataFrame(rows, columns=["id", "curves"]).to_csv(args.out, index=False)
    print(f"wrote {len(rows)} wells to {args.out} (threshold {args.threshold}{', oracle' if args.oracle else ''})")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("features")
    f.add_argument("--wells", type=Path, required=True)
    f.add_argument("--candidates", type=Path, required=True)
    f.add_argument("--cache", type=Path, required=True)
    f.add_argument("--truth", type=Path)
    f.add_argument("--data-dir", type=Path, default=ROOT / "data")
    f.add_argument("--scan-dir", type=Path)
    f.add_argument("--out", type=Path, required=True)
    f.add_argument("--workers", type=int, default=28)
    t = sub.add_parser("train")
    t.add_argument("--features", type=Path, nargs="+", required=True,
                   help="One or more feature files built with --truth (several = more wells, e.g. for the final model).")
    t.add_argument("--model", type=Path, required=True)
    t.add_argument("--label", choices=("matched", "good"), default="matched",
                   help="matched: paired by the official matching (copies of a paired piece count as bad). "
                        "good: would pair on its own; use with --nms at apply time to keep one copy.")
    a = sub.add_parser("apply")
    a.add_argument("--wells", type=Path, required=True)
    a.add_argument("--candidates", type=Path, required=True)
    a.add_argument("--features", type=Path, required=True)
    a.add_argument("--model", type=Path, help="Trained filter (not needed with --oracle).")
    a.add_argument("--oracle", action="store_true",
                   help="Keep exactly the pieces labelled as matched (features built with --truth): perfect selection.")
    a.add_argument("--workers", type=int, default=1)
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--threshold", type=float, default=0.5)
    a.add_argument("--nms", type=float, default=1.0,
                   help="Drop a piece if more than this share of it lies on a better kept piece (1 = off).")
    args = parser.parse_args()
    {"features": build_features, "train": train, "apply": apply}[args.cmd](args)


if __name__ == "__main__":
    main()
