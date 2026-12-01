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
                [--select greedy|milp] [--milp-alpha 0.5] [--milp-time 10.0]

Duplicate removal (--nms) drops a piece when more than --nms of its points lie on a better piece. --select greedy
does this one piece at a time, in order of falling probability. --select milp instead picks per window the exact set
of pieces with the largest total weight p - --milp-alpha * (1 - p) in which no two pieces overlap, and falls back to
greedy for a group of pieces when the solver finds nothing better within --milp-time seconds. Both modes run only
when --nms is below 1.

Best setting so far (2026-11-28): pooled candidates, --threshold 0.1 --nms 0.3.
"""

import argparse
import importlib.util
import json
import multiprocessing as mp
import os
import pickle
import sys
from pathlib import Path

# One BLAS thread per spawned worker, set before numpy/pandas are imported: on a rented container every worker
# would otherwise start one thread per host core, the container's thread cap is hit and pool.map hangs.
# Spawned children re-import this file as __mp_main__, so this runs there too; the main process keeps its threads.
# parent_process() is still None while a spawn child imports the main module (it is set later, in the bootstrap),
# so the worker process name is what tells a child apart at import time.
if mp.parent_process() is not None or mp.current_process().name != "MainProcess":
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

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
SOURCES = {"group15": 0, "group10": 1, "group25": 2, "organizer": 3, "tracker": 4, "solver": 5}

try:  # numba makes the grid lookups below fast; without it they run as plain Python (same results, slower)
    from numba import njit
    HAVE_NUMBA = True
except ImportError:
    HAVE_NUMBA = False

    def njit(*args, **kwargs):
        return args[0] if len(args) == 1 and callable(args[0]) else (lambda f: f)


@njit(cache=True)
def _clip_kernel(a, b, y0, y1, out, pstarts):
    """clip_rows without the numpy overhead: every segment of a->b inside y0 <= y < y1 is clipped, a new
    sub-polyline starts where segments are not consecutive, one was cut at the row edge, or the clipped end
    does not meet the next clipped start; each piece is the start point of its first segment then the end point
    of every segment in the run. Pieces of zero length are dropped. Starts go to pstarts, points to out."""
    n = len(a)
    pa = np.empty((n, 2))
    pb = np.empty((n, 2))
    start = np.empty(n, np.bool_)
    m = 0
    prev_idx = -2
    prev_tb = 2.0
    prev_pbx = 0.0
    prev_pby = 0.0
    for s in range(n):
        ay = a[s, 1]
        by = b[s, 1]
        hi = ay if ay > by else by
        lo = ay if ay < by else by
        if hi < y0 or lo >= y1:
            continue
        dy = by - ay
        if dy == 0.0:
            ta = 0.0
            tb = 1.0
        else:
            t0 = (y0 - ay) / dy
            t1 = (y1 - 1e-6 - ay) / dy
            clo = t0 if t0 < t1 else t1
            chi = t0 if t0 > t1 else t1
            ta = clo if clo > 0.0 else 0.0
            tb = chi if chi < 1.0 else 1.0
        ax = a[s, 0]
        bx = b[s, 0]
        pax = ax + (bx - ax) * ta
        pay = ay + (by - ay) * ta
        pbx = ax + (bx - ax) * tb
        pby = ay + (by - ay) * tb
        if m == 0:
            start[0] = True
        else:
            start[m] = ((s != prev_idx + 1) | (prev_tb < 1.0)
                        | (np.hypot(prev_pbx - pax, prev_pby - pay) > 1e-6))
        pa[m, 0] = pax
        pa[m, 1] = pay
        pb[m, 0] = pbx
        pb[m, 1] = pby
        prev_idx = s
        prev_tb = tb
        prev_pbx = pbx
        prev_pby = pby
        m += 1
    pos = 0
    npieces = 0
    pstarts[0] = 0
    q = 0
    while q < m:
        first = q
        while q + 1 < m and not start[q + 1]:
            q += 1
        last = q
        begin = pos
        px = pa[first, 0]
        py = pa[first, 1]
        out[pos, 0] = px
        out[pos, 1] = py
        pos += 1
        total = 0.0
        for t in range(first, last + 1):
            bx = pb[t, 0]
            by = pb[t, 1]
            out[pos, 0] = bx
            out[pos, 1] = by
            pos += 1
            total += np.hypot(bx - px, by - py)
            px = bx
            py = by
        if total > 0.0:  # all terms are non-negative, so np.hypot(...).sum() > 0 is exactly "some term > 0"
            npieces += 1
            pstarts[npieces] = pos
        else:
            pos = begin
        q += 1
    return out[:pos], pstarts[:npieces + 1]


@njit(cache=True)
def _densify_poly(p, step):
    """densify of one polyline: points every step of arc length, interpolated exactly as np.interp does."""
    n = len(p)
    s = np.empty(n)
    s[0] = 0.0
    for i in range(n - 1):
        dx = p[i + 1, 0] - p[i, 0]
        dy = p[i + 1, 1] - p[i, 1]
        s[i + 1] = s[i] + np.hypot(dx, dy)
    t = np.arange(0.0, s[n - 1] + 1e-9, step)
    out = np.empty((len(t), 2))
    out[:, 0] = np.interp(t, s, p[:, 0])
    out[:, 1] = np.interp(t, s, p[:, 1])
    return out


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
    """Sub-polylines of a polyline restricted to rows y0 <= y < y1, with interpolated end points.

    A segment either lies outside the rows (and ends the current sub-polyline) or is clipped to them; a new
    sub-polyline starts after an outside segment, after a segment that was cut short at the end of the rows, or
    where the clipped segment does not start where the previous one ended. The kernel does the same arithmetic
    segment by segment as the old numpy version."""
    n = len(part) - 1
    if n <= 0:
        return []
    out = np.empty((2 * n, 2))
    pstarts = np.empty(n + 1, np.int64)
    out, pstarts = _clip_kernel(part[:-1], part[1:], float(y0), float(y1), out, pstarts)
    return [out[s:e].copy() for s, e in zip(pstarts[:-1], pstarts[1:])]


def densify(polys, step=2.0):
    if not polys:
        return np.zeros((0, 2))
    return np.concatenate([_densify_poly(p, float(step)) for p in polys])


def well_pieces(curves, H, W):
    """[(curve index, window index, sub-polylines)] for every curve and window it touches."""
    out = []
    for k, curve in enumerate(curves):
        parts = parts_of(curve)
        if not parts:
            continue
        ranges = [(p[:, 1].min(), p[:, 1].max()) for p in parts]
        lo = int(min(r[0] for r in ranges) // CHUNK)
        hi = int(max(r[1] for r in ranges) // CHUNK)
        for w in range(lo, hi + 1):
            y0, y1 = w * CHUNK, (w + 1) * CHUNK
            polys = [q for p, (pmin, pmax) in zip(parts, ranges) if pmax >= y0 and pmin < y1
                     for q in clip_rows(p, y0, y1)]
            if polys:
                out.append((k, w, polys))
    return out


def piece_geometry(curves):
    """{(curve index, window index): sub-polylines}: computed once per well and shared by the filter stages."""
    return {(k, w): polys for k, w, polys in well_pieces(curves, 0, 0)}


def _box(pts):
    return pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max()


_GRID_SIZE = TAU + 1e-3  # same cell size as _CellIndex: two points within TAU sit in the same or adjacent cells
_TAU2 = TAU * TAU


def _point_grid(point_sets):
    """Points of every set, sorted by cell, with the owner set of each point, the cell starts and the grid shape.
    A query point can only have a point of a set within TAU inside its own or an adjacent cell."""
    pts = np.concatenate(point_sets)
    owner = np.repeat(np.arange(len(point_sets), dtype=np.int64), [len(p) for p in point_sets])
    cell = np.floor(pts / _GRID_SIZE).astype(np.int64)
    origin = cell.min(0) - 1
    ny = int(cell[:, 1].max() - origin[1]) + 2
    nx = int(cell[:, 0].max() - origin[0]) + 2
    key = (cell[:, 0] - origin[0]) * ny + (cell[:, 1] - origin[1])
    order = np.argsort(key, kind="stable")
    starts = np.concatenate(([0], np.cumsum(np.bincount(key, minlength=nx * ny))))
    return (np.ascontiguousarray(pts[order]), np.ascontiguousarray(owner[order]), starts,
            int(origin[0]), int(origin[1]), ny, nx)


@njit(cache=True)
def _grid_counts(qpts, pts, owner, starts, ox, oy, ny, nx, counts, seen, qowner):
    """counts[o] = number of qpts with a point of set o within TAU. A query point counts once per set.
    pts, owner, starts, ox, oy, ny and nx come from _point_grid; seen is scratch (one entry per set).
    This reproduces cKDTree.query(distance_upper_bound=TAU) exactly: scipy keeps a point only when its computed
    distance is strictly below TAU, and for doubles sqrt(d2) < TAU if and only if d2 < TAU*TAU (the double just
    below 16 is the largest squared distance whose square root still rounds below 4)."""
    for p in range(len(qpts)):
        x = qpts[p, 0]
        y = qpts[p, 1]
        cx = int(np.floor(x / _GRID_SIZE)) - ox
        cy = int(np.floor(y / _GRID_SIZE)) - oy
        for dx in (-1, 0, 1):
            kx = cx + dx
            if kx < 0 or kx >= nx:
                continue
            for dy in (-1, 0, 1):
                ky = cy + dy
                if ky < 0 or ky >= ny:
                    continue
                key = kx * ny + ky
                for t in range(starts[key], starts[key + 1]):
                    o = owner[t]
                    if o == qowner:
                        continue
                    ddx = x - pts[t, 0]
                    ddy = y - pts[t, 1]
                    if ddx * ddx + ddy * ddy < _TAU2:
                        if seen[o] != p:
                            seen[o] = p
                            counts[o] += 1


def _share_within(pts, box, tree):
    """Share of pts lying within TAU of the points behind tree, whose bounding box is box.
    A point farther than TAU from the box cannot have a neighbour within TAU, so only the others are queried."""
    m = TAU + 1e-6
    x0, y0, x1, y1 = box
    near = (pts[:, 0] >= x0 - m) & (pts[:, 0] <= x1 + m) & (pts[:, 1] >= y0 - m) & (pts[:, 1] <= y1 + m)
    if not near.any():
        return 0.0
    dist, _ = tree.query(pts[near], distance_upper_bound=TAU)
    return float(np.isfinite(dist).sum()) / len(pts)


class _CellIndex:
    """Which of several point sets have a point in the same or an adjacent grid cell as a query point.
    The cells are wider than TAU, so two points within TAU of each other always sit in the same or adjacent cells:
    the answer is a superset of the sets that have a point within TAU of the query."""

    SIZE = TAU + 1e-3

    def __init__(self, point_sets):
        pts = np.concatenate(point_sets)
        owner = np.repeat(np.arange(len(point_sets)), [len(p) for p in point_sets])
        cell = np.floor(pts / self.SIZE).astype(np.int64)
        self.origin = cell.min(0) - 1
        self.ny = int(cell[:, 1].max() - self.origin[1]) + 2
        self.n_sets = len(point_sets)
        pair = np.unique(self._key(cell) * self.n_sets + owner)
        self.cell_key, self.owner = pair // self.n_sets, pair % self.n_sets
        self.offsets = np.array([dx * self.ny + dy for dx in (-1, 0, 1) for dy in (-1, 0, 1)], np.int64)

    def _key(self, cell):
        return (cell[:, 0] - self.origin[0]) * self.ny + (cell[:, 1] - self.origin[1])

    def neighbours(self, pts):
        """Sorted indices of the point sets close to pts (a set that includes pts is included)."""
        keys = np.unique(self._key(np.floor(pts / self.SIZE).astype(np.int64)))
        query = (keys[:, None] + self.offsets[None, :]).ravel()
        lo = np.searchsorted(self.cell_key, query, "left")
        count = np.searchsorted(self.cell_key, query, "right") - lo
        total = int(count.sum())
        if total == 0:
            return np.zeros(0, np.int64)
        take = np.repeat(lo - (np.cumsum(count) - count), count) + np.arange(total)
        return np.unique(self.owner[take])


def piece_features(well_id, curves, prob, image, feats):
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
        with_tree = [i for i in idxs if len(dense[i])]
        grid = _point_grid([dense[i] for i in with_tree]) if with_tree else None
        slot = {i: p for p, i in enumerate(with_tree)}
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
            # a piece with no point within TAU of this piece shares nothing with it (share 0 changes none of
            # dup_any, dup_longer, n_near), so only the pieces the grid finds within TAU are counted
            if grid is not None:
                counts = np.zeros(len(with_tree), np.int64)
                seen = np.full(len(with_tree), -1, np.int64)
                _grid_counts(pts, grid[0], grid[1], grid[2], grid[3], grid[4], grid[5], grid[6],
                             counts, seen, slot[i])
                for oj in np.flatnonzero(counts):
                    share = int(counts[oj]) / len(pts)
                    j = with_tree[oj]
                    if share > 0.2:
                        n_near += 1
                    if share > dup_any:
                        dup_any = share
                    if curve_len[pieces[j][0]] > curve_len[k] and share > dup_longer:
                        dup_longer = share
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
        # m._pair_f is exactly 0.0 when no point of either curve lies within the tolerance of the other's bounding
        # box; boxes more than the tolerance (plus a margin) apart are skipped without calling it
        gap = m.TAU + 1e-6 + 1e-3
        gbox = np.array([g.bbox for g in G])
        for a, pc in enumerate(P):
            bx0, by0, bx1, by1 = pc.bbox
            close = np.flatnonzero((gbox[:, 0] <= bx1 + gap) & (gbox[:, 2] >= bx0 - gap)
                                   & (gbox[:, 1] <= by1 + gap) & (gbox[:, 3] >= by0 - gap))
            for b in close:
                F[a, b] = m._pair_f(pc, G[b])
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


def filter_curves(curves, frame, keep, geometry=None):
    """Rebuild every curve from its kept window pieces (a null where kept pieces are not adjacent).
    geometry is piece_geometry(curves) if the caller already has it."""
    if geometry is None:
        geometry = piece_geometry(curves)
    kept = {}
    for c, w, k in zip(frame["curve"], frame["window"], keep):
        if k:
            kept.setdefault(int(c), []).append(int(w))
    out = []
    for k in range(len(curves)):
        new = []
        for w in sorted(kept.get(k, [])):
            for q in geometry.get((k, w), []):
                pts = np.rint(q).astype(int).tolist()
                # continue the line only where the previous kept piece ends at this piece's start
                if new and np.hypot(new[-1][0] - pts[0][0], new[-1][1] - pts[0][1]) > 3:
                    new.append(None)
                new += pts
        if len([p for p in new if p is not None]) >= 2:
            out.append(new)
    return out


def suppress_duplicates(curves, frame, keep, max_share, geometry=None):
    """Within each window keep the most likely piece first; drop any other piece of which more than max_share of
    the points lie within TAU of an already kept piece (several candidates tracing the same curve).

    The kept points of a window sit in one grid; a candidate is compared with all of them in one pass. This is
    the same count as one cKDTree query per kept piece: _share_within's box test only skips points farther than
    TAU from the kept piece's bounding box, and those can never be within TAU of it."""
    if geometry is None:
        geometry = piece_geometry(curves)
    keep = keep.copy()
    order = np.argsort(-frame["p"].values)
    rows = frame[["curve", "window"]].values
    chunks = {}
    grids = {}
    for r in order:
        if not keep[r]:
            continue
        k, w = int(rows[r, 0]), int(rows[r, 1])
        pts = densify(geometry.get((k, w), []))
        if len(pts) == 0:
            keep[r] = False
            continue
        state = chunks.get(w)
        duplicate = False
        if state:
            grid = grids.get(w)
            if grid is None:
                grid = _point_grid(state)
                grids[w] = grid
            counts = np.zeros(len(state), np.int64)
            seen = np.full(len(state), -1, np.int64)
            _grid_counts(pts, grid[0], grid[1], grid[2], grid[3], grid[4], grid[5], grid[6],
                         counts, seen, -1)
            for o in np.flatnonzero(counts):
                if int(counts[o]) / len(pts) > max_share:
                    duplicate = True
                    break
        if duplicate:
            keep[r] = False
        else:
            if state is None:
                chunks[w] = [pts]
            else:
                state.append(pts)
            grids[w] = None  # the window's points changed; rebuild lazily before the next comparison
    return keep


def _conflict_matrix(point_sets, max_share):
    """conflict[i, j]: more than max_share of i's points or of j's points lie within TAU of the other piece.
    One grid holds every point of the window; each piece is compared with all of them in one pass, and
    counts[i, j] is the number of points of i that have a point of j within TAU, the same count
    suppress_duplicates makes against its kept pieces."""
    n = len(point_sets)
    lens = np.array([len(p) for p in point_sets], np.int64)
    grid = _point_grid(point_sets)
    counts = np.zeros((n, n), np.int64)
    for i, pts in enumerate(point_sets):
        row = np.zeros(n, np.int64)
        seen = np.full(n, -1, np.int64)
        _grid_counts(pts, grid[0], grid[1], grid[2], grid[3], grid[4], grid[5], grid[6], row, seen, -1)
        counts[i] = row
    share = counts / lens[:, None]
    conflict = (share > max_share) | (share.T > max_share)
    np.fill_diagonal(conflict, False)
    return conflict


def _conflict_components(conflict):
    """Connected components of the conflict graph, as lists of piece positions."""
    n = len(conflict)
    label = np.full(n, -1, np.int64)
    comps = []
    for start in range(n):
        if label[start] >= 0:
            continue
        label[start] = len(comps)
        stack = [start]
        comp = []
        while stack:
            v = stack.pop()
            comp.append(v)
            for u in np.flatnonzero(conflict[v]):
                if label[u] < 0:
                    label[u] = len(comps)
                    stack.append(int(u))
        comps.append(comp)
    return comps


def _component_choice(conflict, idxs, prob, alpha, time_limit):
    """Kept mask over the positions of one conflict component: the exact maximum-weight independent set of the
    component, or the greedy result (highest probability first) when the solver gives no usable solution."""
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import coo_matrix

    m = len(idxs)
    if m == 1:
        return np.ones(1, bool)
    sub = conflict[np.ix_(idxs, idxs)]
    weight = prob[idxs] - alpha * (1.0 - prob[idxs])
    chosen = None
    iu = np.triu_indices(m, 1)
    pair = sub[iu]
    if pair.any():
        rr = np.flatnonzero(pair)
        ncon = len(rr)
        cols = np.empty(2 * ncon, np.int64)
        cols[0::2] = iu[0][rr]
        cols[1::2] = iu[1][rr]
        a = coo_matrix((np.ones(2 * ncon), (np.repeat(np.arange(ncon), 2), cols)), shape=(ncon, m)).tocsr()
        res = milp(c=-weight, integrality=np.ones(m), bounds=Bounds(np.zeros(m), np.ones(m)),
                   constraints=LinearConstraint(a, -np.inf, 1.0), options={"time_limit": time_limit})
        x = getattr(res, "x", None)
        if x is not None:
            x = np.asarray(x, float)
            if np.all(np.isfinite(x)) and np.all(np.abs(x - np.rint(x)) <= 1e-6):
                cand = np.rint(x).astype(np.int64) > 0
                if not np.any(pair & cand[iu[0]] & cand[iu[1]]):
                    chosen = cand
    if chosen is None or getattr(res, "status", 1) != 0:
        # no solution, or only the best one found before the time limit: keep it only if it beats greedy
        greedy = np.zeros(m, bool)
        for t in np.argsort(-prob[idxs], kind="stable"):
            if not np.any(sub[t] & greedy):
                greedy[t] = True
        if chosen is None or weight[greedy].sum() > weight[chosen].sum():
            chosen = greedy
    return chosen


def select_exact(curves, frame, keep, max_share, alpha, time_limit, geometry=None):
    """Per window keep the set of pieces with the largest total weight p - alpha * (1 - p) in which no two
    pieces conflict: more than max_share of the points of one lie within TAU of the other, in either direction.
    Pieces with no points or a weight <= 0 are dropped. The conflict graph splits into connected components
    (a piece with no conflict is kept); each larger component is solved exactly with scipy.optimize.milp, or
    greedily (highest p first) when the solver returns nothing usable within time_limit seconds."""
    if geometry is None:
        geometry = piece_geometry(curves)
    keep = keep.copy()
    p = frame["p"].values.astype(float)
    weight = p - alpha * (1.0 - p)
    rows = frame[["curve", "window"]].values
    by_window = {}
    for r in np.flatnonzero(keep):
        by_window.setdefault(int(rows[r, 1]), []).append(int(r))
    for w, rws in by_window.items():
        rws = np.asarray(rws, np.int64)
        dense = [densify(geometry.get((int(rows[r, 0]), w), [])) for r in rws]
        has_pts = np.array([len(pts) > 0 for pts in dense], bool)
        positive = weight[rws] > 0.0
        keep[rws[~has_pts]] = False
        keep[rws[~positive]] = False
        mask = has_pts & positive
        sel_rows = rws[mask]
        if len(sel_rows) == 0:
            continue
        conflict = _conflict_matrix([dense[i] for i in np.flatnonzero(mask)], max_share)
        for comp in _conflict_components(conflict):
            if len(comp) == 1:
                continue
            comp = np.asarray(comp)
            chosen = _component_choice(conflict, comp, p[sel_rows], alpha, time_limit)
            keep[sel_rows[comp[~chosen]]] = False
    return keep


def _apply_well(job):
    w, cell, f, threshold, nms, select, milp_alpha, milp_time = job
    curves = json.loads(cell) if isinstance(cell, str) else []
    keep = (f["p"] >= threshold).values
    if keep.any():
        # only curves with a kept piece are ever looked up; empty curves keep every curve index in place
        needed = set(f["curve"].values[keep].tolist())
        geometry = piece_geometry([c if i in needed else [] for i, c in enumerate(curves)])
    else:
        geometry = {}
    if nms < 1.0 and keep.any():
        if select == "milp":
            keep = select_exact(curves, f, keep, nms, milp_alpha, milp_time, geometry)
        else:
            keep = suppress_duplicates(curves, f, keep, nms, geometry)
    # the metric allows 300 curves per well: if more survive, keep the curves with the most kept, likely ink
    kept = f[keep]
    if kept["curve"].nunique() > 300:
        support = (kept["p"] * kept["piece_len"]).groupby(kept["curve"]).sum().sort_values(ascending=False)
        allowed = set(support.index[:300])
        keep = keep & f["curve"].isin(allowed).values
    return w, json.dumps(filter_curves(curves, f, keep, geometry), separators=(",", ":"))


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
    jobs = [(w, cand.get(w), groups.get(w, empty), args.threshold, args.nms, args.select, args.milp_alpha,
             args.milp_time) for w in wells]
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
    a.add_argument("--select", choices=("greedy", "milp"), default="greedy",
                   help="greedy: walk the pieces in order of falling probability and drop overlapping copies "
                        "(the old behaviour). milp: per window choose exactly the set of pieces whose weights "
                        "add up to the most while no two overlap. Both run only when --nms is below 1.")
    a.add_argument("--milp-alpha", type=float, default=0.5,
                   help="Weight of a kept piece is p - alpha * (1 - p), with p the filter probability. "
                        "A larger alpha punishes pieces the filter doubts more.")
    a.add_argument("--milp-time", type=float, default=10.0,
                   help="Seconds the exact solver may spend on one group of conflicting pieces before that "
                        "group keeps the greedy choice unless the solver's best answer so far beats it.")
    args = parser.parse_args()
    {"features": build_features, "train": train, "apply": apply}[args.cmd](args)


if __name__ == "__main__":
    main()
