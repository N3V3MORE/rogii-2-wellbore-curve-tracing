"""Oracle for the linking step: how good could the skeleton pieces be if a perfect linker joined them?

The linkers cut the skeleton into chains (pieces between junctions) and then decide which pieces belong to one
curve. This script skips the deciding: using the annotation it hands every piece to the right curve and scores the
result with the official metric. If that score is high, the pieces are fine and joining is the problem; if it is
low, the pieces themselves are wrong (fused curves, missing ink, bad cuts).

Two oracles, each giving one predicted curve per annotated curve:
  chain oracle  a chain goes to every annotated curve of which at least --share of its pixels lie within 4 px
  pixel oracle  inside each chain, every run of pixels within 4 px of a curve goes to that curve (cuts fused chains)
The pieces of a curve are ordered by their top row, oriented downwards and joined like the linkers do (a gap in the
line where the next piece starts further than --join-dist from the previous end).

With --candidates the script also reports how much of the skeleton that lies on annotated curves inside the
scoring zone is covered (within 2 px) by the candidate curves, overall and for short (< 100 px) and long chains.

  python oracle_link.py --wells W.txt --truth T.csv --cache DIR [--candidates C.csv] [--share 0.5]
                        [--join-dist 25] [--workers 8] [--out PREFIX]

--out PREFIX writes PREFIX_chain.csv and PREFIX_pixel.csv (id, curves; scorable with score_local.py) and
PREFIX_wells.csv (one row of numbers per well).
"""

import argparse
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from skimage.measure import approximate_polygon

import candidate_filter as cf
from chain_linker import _ordered_chains, _skeleton_graph

CHUNK = 1600
TAU = 4.0
INK = 38  # probability threshold of the linkers (0.15 * 255)
SHORT = 100  # chains shorter than this many pixels are "short" (the linkers drop tracks under 100 px)


def assemble(pieces, xs, ys, join_dist):
    """One polyline (with None gaps) from pieces given as ordered pixel-index arrays; None if under 2 points."""
    pieces = sorted(pieces, key=lambda c: ys[c].min())
    out, last = [], None
    for c in pieces:
        xy = np.column_stack([xs[c], ys[c]]).astype(float)
        if xy[-1, 1] < xy[0, 1]:
            xy = xy[::-1]
        poly = np.rint(approximate_polygon(xy, 1.0)).astype(int)
        if len(poly) < 2:
            continue
        if last is not None and np.hypot(*(poly[0] - last)) > join_dist:
            out.append(None)
        out += poly.tolist()
        last = poly[-1]
    return out if sum(p is not None for p in out) >= 2 else None


def runs_of(near):
    """(start, end) of the maximal runs of True in a boolean array."""
    edge = np.flatnonzero(np.diff(np.r_[0, near.astype(np.int8), 0]))
    return list(zip(edge[::2], edge[1::2]))


def score_curves(m, curves, gt, zone):
    pred = m._parse_curves(json.dumps(curves), ValueError, "pred") if curves else []
    return m.score_well(gt, pred, zone, chunk=CHUNK)


def analyse_well(job):
    well, gt_cell, zone_cell, cand_cell, prob_path, share, join_dist = job
    from PIL import Image

    Image.MAX_IMAGE_PIXELS = None
    m = cf.load_metric()
    gt = m._parse_curves(gt_cell, ValueError, "gt")
    zone = m._parse_zone(zone_cell)
    G = len(gt)
    if G == 0:
        return None
    mask = np.asarray(Image.open(prob_path)) >= INK
    ys, xs, a, b = _skeleton_graph(mask)
    n = len(ys)
    deg = np.bincount(a, minlength=n) + np.bincount(b, minlength=n)
    chains = _ordered_chains(n, a, b, deg) if n else []
    chain_of = np.full(n, -1)
    for k, c in enumerate(chains):
        chain_of[c] = k
    chain_len = np.array([len(c) for c in chains])

    # which annotated curves lie within TAU of every skeleton pixel: pairs (pixel, curve)
    gpts, gcur = [], []
    for g, arrays in enumerate(gt):
        for arr in arrays:
            s = m._sample(arr)
            gpts.append(s)
            gcur.append(np.full(len(s), g))
    gpts, gcur = np.concatenate(gpts), np.concatenate(gcur)
    if n:
        d = cKDTree(np.column_stack([xs, ys])).sparse_distance_matrix(cKDTree(gpts), TAU, output_type="ndarray")
        key = np.unique(d["i"].astype(np.int64) * G + gcur[d["j"]])
        pix, cur = key // G, key % G
    else:
        pix = cur = np.zeros(0, np.int64)

    # (chain, curve) pairs with their pixel counts
    sel = chain_of[pix] >= 0
    ck, cnt = np.unique(chain_of[pix[sel]] * G + cur[sel], return_counts=True)
    ck_chain, ck_curve = ck // G, ck % G
    whole, cut = {}, {}
    near = {}
    for k, g, c_ in zip(ck_chain, ck_curve, cnt):
        if c_ >= share * len(chains[k]):
            whole.setdefault(g, []).append(chains[k])
    for g in np.unique(ck_curve[cnt >= 2]):
        flag = np.zeros(n, bool)
        flag[pix[cur == g]] = True
        near[g] = flag
    for k, g, c_ in zip(ck_chain, ck_curve, cnt):
        if c_ < 2:
            continue
        c = chains[k]
        for s, e in runs_of(near[g][c]):
            if e - s >= 2:
                cut.setdefault(g, []).append(c[s:e])
    result = {"id": well, "skeleton": n, "chains": len(chains)}
    curves_out = {}
    for name, pieces in (("chain", whole), ("pixel", cut)):
        curves = [p for p in (assemble(v, xs, ys, join_dist) for v in pieces.values()) if p is not None]
        curves_out[name] = curves
        result[name] = score_curves(m, curves, gt, zone)
    if result["chain"] is None or result["pixel"] is None:
        return None

    if cand_cell != "NOCAND":
        inside = np.zeros(n, bool)
        for x0, y0, x1, y1 in zone:
            inside |= (xs >= x0) & (xs <= x1) & (ys >= y0) & (ys <= y1)
        on_truth = np.zeros(n, bool)
        on_truth[pix] = True
        sel = on_truth & inside
        polys = []
        for curve in json.loads(cand_cell) if isinstance(cand_cell, str) else []:
            polys += cf.parts_of(curve)
        covered = np.zeros(n, bool)
        dense = cf.densify(polys, step=1.0)
        if len(dense) and sel.any():
            dist, _ = cKDTree(dense).query(np.column_stack([xs[sel], ys[sel]]), distance_upper_bound=2.0)
            covered[np.flatnonzero(sel)[np.isfinite(dist)]] = True
        length = np.where(chain_of >= 0, chain_len[np.maximum(chain_of, 0)], 0)
        short = (chain_of >= 0) & (length < SHORT)
        long_ = (chain_of >= 0) & (length >= SHORT)
        for tag, sub in (("all", sel), ("short", sel & short), ("long", sel & long_)):
            result[f"n_{tag}"] = int(sub.sum())
            result[f"cov_{tag}"] = int((sub & covered).sum())
    return result, curves_out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--wells", type=Path, required=True)
    parser.add_argument("--truth", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--candidates", type=Path)
    parser.add_argument("--share", type=float, default=0.5)
    parser.add_argument("--join-dist", type=float, default=25.0)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out", type=str)
    args = parser.parse_args()

    wells = [w.strip() for w in args.wells.read_text().split() if w.strip()]
    truth = pd.read_csv(args.truth, dtype=str).set_index("id")
    cand = pd.read_csv(args.candidates, dtype=str).set_index("id")["curves"] if args.candidates else None
    jobs = []
    for w in wells:
        png = args.cache / f"{w}.png"
        if not png.exists():
            print(f"skip {w}: no cache png")
        elif w not in truth.index:
            print(f"skip {w}: not in the truth file")
        else:
            cell = "NOCAND" if cand is None else cand.get(w, "[]")
            jobs.append((w, truth.at[w, "curves"], truth.at[w, "zone"], cell, str(png), args.share, args.join_dist))
    with mp.get_context("spawn").Pool(args.workers, initializer=cf.load_metric) as pool:
        results = [r for r in pool.map(analyse_well, jobs, chunksize=1) if r is not None]
    rows = [r for r, _ in results]
    f = pd.DataFrame(rows)
    if args.out:
        for name in ("chain", "pixel"):
            table = pd.DataFrame({"id": [r["id"] for r in rows],
                                  "curves": [json.dumps(c[name], separators=(",", ":")) for _, c in results]})
            table.to_csv(f"{args.out}_{name}.csv", index=False)
        f.to_csv(f"{args.out}_wells.csv", index=False)
    print(f"wells scored {len(f)}")
    print(f"chain oracle mean score {f['chain'].mean():.4f}")
    print(f"pixel oracle mean score {f['pixel'].mean():.4f}")
    if args.candidates:
        for tag, label in (("all", "all on-truth skeleton"), ("short", f"chains under {SHORT} px"),
                           ("long", f"chains of {SHORT} px or more")):
            n, c = int(f[f"n_{tag}"].sum()), int(f[f"cov_{tag}"].sum())
            print(f"candidate coverage, {label}: {c / max(n, 1):.4f} ({c:,} of {n:,} pixels)")


if __name__ == "__main__":
    main()
