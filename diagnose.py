"""Diagnostics that decide what to build next (plan Step 0).

For a set of labelled wells, a candidate file (usually the pooled candidates) and the model cache (prob PNG and
sparse tag/direction npz):

D3  why each annotated curve is missed inside a scoring window, weighted like the metric (0.5 / denominator):
      no_ink        the model's mask has almost no ink along the annotated curve
      merged_cross  a candidate covers it but also another curve, which it only meets at a crossing
      merged_side   as above, but the two annotated curves run side by side for a long stretch
      fragmented    pieces cover it together, but no single piece covers half of it
      other
D4a ink ceiling: the official score of the annotated curves cut to where the mask has ink (gaps up to 30 px kept)
D4b tag separability: for annotated curves that come within 10 px of each other in a window, how often their mean
    tags on clean pixels are more than 1.5 apart, and how often a pixel where they overlap carries a tag closer
    to its own curve than to the other one

  python diagnose.py --wells W.txt --candidates C.csv --cache DIR --truth T.csv [--workers N]
"""

import argparse
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import maximum_filter
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

import candidate_filter as cf

CHUNK = 1600
TAU = 4.0
INK = 38  # probability threshold of the linkers (0.15 * 255)
CATS = ("no_ink", "merged_cross", "merged_side", "fragmented", "other")


def share_near(points, tree, r=TAU):
    if tree is None or len(points) == 0:
        return 0.0
    d, _ = tree.query(points, distance_upper_bound=r)
    return float(np.isfinite(d).mean())


def tag_at(points, W, feats, E):
    """Tag of the nearest cached pixel within 2 px of each point (NaN if none)."""
    out = np.full((len(points), E), np.nan, np.float32)
    xi = np.rint(points[:, 0]).astype(np.int64)
    yi = np.rint(points[:, 1]).astype(np.int64)
    todo = np.ones(len(points), bool)
    for dx in (0, -1, 1, -2, 2):
        if not todo.any():
            break
        flat = yi * W + np.clip(xi + dx, 0, W - 1)
        pos = np.clip(np.searchsorted(feats["idx"], flat), 0, len(feats["idx"]) - 1)
        hit = todo & (feats["idx"][pos] == flat)
        out[hit] = feats["emb"][pos[hit]]
        todo &= ~hit
    return out


def analyse_well(job):
    well, gt_cell, zone_cell, cand_cell, prob_path, feat_path = job
    from PIL import Image

    Image.MAX_IMAGE_PIXELS = None
    m = cf.load_metric()
    gt = m._parse_curves(gt_cell, ValueError, "gt")
    zone = m._parse_zone(zone_cell)
    pred = m._parse_curves(cand_cell, ValueError, "pred") if isinstance(cand_cell, str) and cand_cell != "[]" else []
    prob = np.asarray(Image.open(prob_path))
    H, W = prob.shape
    with np.load(feat_path) as f:
        feats = {"idx": f["idx"], "emb": f["emb"].astype(np.float32)}
    E = feats["emb"].shape[1]
    ink = prob >= INK
    G_all, P_all = m._Parts(gt), m._Parts(pred)

    loss = dict.fromkeys(CATS, 0.0)
    counts = dict.fromkeys(CATS, 0)
    n_windows = 0
    pairs_near = pairs_sep = 0
    ov_points = ov_right = 0

    # D4a: annotated curves cut to the ink (dilated by TAU), gaps up to 30 px filled
    ink_wide = maximum_filter(ink, size=2 * int(TAU) + 1)
    ceiling_pred = []
    for arrays in gt:
        kept_parts = []  # one predicted curve per annotated curve, made of the inked stretches
        for a in arrays:
            pts = m._sample(a)
            xi = np.clip(np.rint(pts[:, 0]).astype(int), 0, W - 1)
            yi = np.clip(np.rint(pts[:, 1]).astype(int), 0, H - 1)
            keep = ink_wide[yi, xi]
            # fill short gaps between kept points
            idx = np.flatnonzero(keep)
            if len(idx) == 0:
                continue
            fill = keep.copy()
            gaps = np.diff(idx)
            for s, g in zip(idx[:-1], gaps):
                if 1 < g <= 30:
                    fill[s:s + g] = True
            runs = np.flatnonzero(np.diff(np.r_[0, fill.astype(int), 0]))
            for s, e in zip(runs[::2], runs[1::2]):
                if e - s >= 2:
                    kept_parts.append(np.rint(pts[s:e]).astype(float))
        if kept_parts:
            ceiling_pred.append(kept_parts)
    ceiling = m.score_well(gt, ceiling_pred, zone, chunk=CHUNK)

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
        n_windows += 1
        P = P_all.window(zc) if len(pred) else []
        nG, nP = len(G), len(P)
        gtrees = [cKDTree(g.pts) for g in G]
        prec = np.zeros((nP, nG))
        rec = np.zeros((nP, nG))
        for i, p in enumerate(P):
            ptree = cKDTree(p.pts)
            for j, g in enumerate(G):
                px0, py0, px1, py1 = p.bbox
                gx0, gy0, gx1, gy1 = g.bbox
                if px0 > gx1 + TAU or gx0 > px1 + TAU or py0 > gy1 + TAU or gy0 > py1 + TAU:
                    continue
                prec[i, j] = share_near(p.pts, gtrees[j])
                rec[i, j] = share_near(g.pts, ptree)
        tot = prec + rec
        F = np.where(tot > 0, 2 * prec * rec / np.where(tot > 0, tot, 1), 0)
        F[F < 0.5] = 0
        matched = set()
        if nP:
            r, c = linear_sum_assignment(-F)
            matched = {int(j) for i, j in zip(r, c) if F[i, j] >= 0.5}
        pairs = len(matched)
        denom = pairs + 0.5 * (nG - pairs) + 0.5 * max(nP - pairs, 0)
        all_pred = cKDTree(np.concatenate([p.pts for p in P])) if nP else None

        for j in range(nG):
            if j in matched:
                continue
            g = G[j]
            xi = np.clip(np.rint(g.pts[:, 0]).astype(int), 0, W - 1)
            yi = np.clip(np.rint(g.pts[:, 1]).astype(int), 0, H - 1)
            if ink_wide[yi, xi].mean() < 0.5:
                cat = "no_ink"
            else:
                cat = None
                for i in np.flatnonzero(rec[:, j] >= 0.5):
                    if prec[i, j] < 0.5:
                        others = [k for k in range(nG) if k != j and prec[i, k] >= 0.2]
                        if others:
                            k = others[0]
                            side = share_near(g.pts, gtrees[k], r=6.0) > 0.3
                            cat = "merged_side" if side else "merged_cross"
                            break
                if cat is None:
                    cat = "fragmented" if (rec[:, j].max(initial=0) < 0.5 and share_near(g.pts, all_pred) >= 0.5) else "other"
            loss[cat] += 0.5 / denom
            counts[cat] += 1

        # D4b: tag separability between nearby annotated curves
        tags = [tag_at(g.pts, W, feats, E) for g in G]
        clean_mean = []
        near_other = []
        for j, g in enumerate(G):
            close = np.zeros(len(g.pts), bool)
            for k in range(nG):
                if k != j:
                    d, _ = gtrees[k].query(g.pts, distance_upper_bound=6.0)
                    close |= np.isfinite(d)
            near_other.append(close)
            ok = ~close & ~np.isnan(tags[j][:, 0])
            clean_mean.append(tags[j][ok].mean(0) if ok.sum() >= 20 else None)
        for j in range(nG):
            for k in range(j + 1, nG):
                d, _ = gtrees[k].query(G[j].pts, distance_upper_bound=10.0)
                if not np.isfinite(d).any() or clean_mean[j] is None or clean_mean[k] is None:
                    continue
                pairs_near += 1
                pairs_sep += int(np.linalg.norm(clean_mean[j] - clean_mean[k]) > 1.5)
                d6, _ = gtrees[k].query(G[j].pts, distance_upper_bound=6.0)
                sel = np.isfinite(d6) & ~np.isnan(tags[j][:, 0])
                if sel.any():
                    t = tags[j][sel]
                    right = np.linalg.norm(t - clean_mean[j], axis=1) < np.linalg.norm(t - clean_mean[k], axis=1)
                    ov_points += int(sel.sum())
                    ov_right += int(right.sum())

    if n_windows == 0:
        return None
    return {"well": well, "windows": n_windows, "ceiling": ceiling,
            **{f"loss_{c}": loss[c] / n_windows for c in CATS}, **{f"n_{c}": counts[c] for c in CATS},
            "pairs_near": pairs_near, "pairs_sep": pairs_sep, "ov_points": ov_points, "ov_right": ov_right}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--wells", type=Path, required=True)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--truth", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    wells = [w.strip() for w in args.wells.read_text().split() if w.strip()]
    truth = pd.read_csv(args.truth, dtype=str).set_index("id")
    cand = pd.read_csv(args.candidates, dtype=str).set_index("id")["curves"]
    jobs = [(w, truth.at[w, "curves"], truth.at[w, "zone"], cand.get(w), str(args.cache / f"{w}.png"),
             str(args.cache / f"{w}.npz")) for w in wells]
    with mp.get_context("spawn").Pool(args.workers, initializer=cf.load_metric) as pool:
        rows = [r for r in pool.map(analyse_well, jobs, chunksize=1) if r is not None]
    f = pd.DataFrame(rows)
    if args.out:
        f.to_csv(args.out, index=False)
    print(f"wells {len(f)}, windows {int(f['windows'].sum()):,}")
    print(f"D4a ink ceiling (annotated curves cut to the model's ink): {f['ceiling'].mean():.4f}")
    print("D3 score lost to missed annotated curves, by cause (sums to the 'missed' share of the loss):")
    for c in CATS:
        print(f"  {c:<13} {f[f'loss_{c}'].mean():.4f}   ({int(f[f'n_{c}'].sum()):,} curve-windows)")
    pn, ps = int(f["pairs_near"].sum()), int(f["pairs_sep"].sum())
    op, orr = int(f["ov_points"].sum()), int(f["ov_right"].sum())
    print(f"D4b nearby curve pairs whose clean tags differ by > 1.5: {ps:,} of {pn:,} ({ps / max(pn, 1):.0%})")
    print(f"    overlap pixels whose tag is closer to their own curve: {orr:,} of {op:,} ({orr / max(op, 1):.0%})")


if __name__ == "__main__":
    main()
