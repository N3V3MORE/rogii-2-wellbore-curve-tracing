"""Group skeleton pieces into curves with a learned pair score and one joint clustering per well.

Curves are chopped into many small chains (pieces of skeleton between junctions). Instead of chaining pieces one
after another (one successor each, which breaks at every missed link), the pieces of a well are GROUPED:
1. The skeleton is cut into chains, each oriented top to bottom and described at both ends (position, outward
   direction, the model's curve tag and direction field, junction touched) and as a whole (colour, probability).
2. Candidate pairs of chain ends: pieces that touch the same junction (any orientation) and pieces where one ends
   above the start of the other with a small sideways offset (a gap to bridge). One row per pair of chains.
3. A gradient boosting classifier scores each pair: do both pieces belong to the same annotated curve? Training
   labels come from the annotation (the chain -> curve assignment of oracle_link.py), inside the zone rectangles only.
4. Clustering: greedy additive edge contraction (GAEC). Every pair has a weight w = logit(p) - logit(p_split);
   repeatedly merge the two clusters with the largest summed weight while it is positive. A missed pair does not
   matter when other pairs hold the group together, and a bad pair is outvoted by negative pairs. solver="cc" (plain
   connected components over pairs with p >= p_link) is the simple baseline.
5. A cluster becomes one curve like oracle_link.assemble: pieces ordered by top row, a None where the next piece
   starts far (join_dist) from where the previous one ended.

  python link_solver.py features --wells W.txt --truth T.csv --cache DIR --scan-dir DIR --out F.parquet [--workers N]
      [--gap-labels positive|ignore|junk]   (models before 2026-11-29 were trained with junk)
  python link_solver.py train --features F.parquet [F2.parquet ...] --model M.pkl
  python link_solver.py oracle --wells W.txt --truth T.csv --cache DIR --scan-dir DIR --out PREFIX [--model M.pkl]
  ROGII_LINK_PARAMS='{"mode":"solver","link_model":"M.pkl"}' python run_inst.py ... (see run_inst._link)

oracle clusters with the TRUE pair labels as evidence (a perfect classifier): the ceiling of candidates +
clustering + assembly; it writes PREFIX_truepairs.csv.
Parameters in ROGII_LINK_PARAMS: link_model (required), solver (gaec|cc), p_split, p_link, gap_max, min_track,
max_curves, join_dist.
"""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import argparse  # noqa: E402
import heapq  # noqa: E402
import json  # noqa: E402
import multiprocessing as mp  # noqa: E402
import pickle  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

INK = 38  # probability threshold of the mask (0.15 * 255)
TAU = 4.0  # oracle: a pixel belongs to a curve when within TAU px of it
GAP_TOL = 3.0  # labels: a pixel lies in an annotator gap when within GAP_TOL px of the line across it
DEFAULTS = {
    "solver": "gaec", "p_split": 0.5, "p_link": 0.9, "gap_max": 400, "min_track": 100, "max_curves": 300,
    "join_dist": 25.0, "end_span": 12, "back": 15,
}
PAIR_FEATURES = [
    "dy", "dx", "dist", "lat_i", "lat_j", "angle", "dir_agree", "tag_end", "tag_mean", "colour", "len_i", "len_j",
    "prob_i", "prob_j", "same_junction", "ink_mean", "ink_share", "rank_i", "rank_j", "ncand_i", "ncand_j", "x_pos",
    "is_gap", "v_overlap",
]
_MODELS = {}


def _params(params=None):
    """DEFAULTS updated by params (a dict, key "mode" ignored) or, when None, by ROGII_LINK_PARAMS."""
    p = dict(DEFAULTS)
    given = json.loads(os.environ.get("ROGII_LINK_PARAMS") or "{}") if params is None else params
    p.update({k: v for k, v in given.items() if k != "mode"})
    return p


try:  # numba makes the loops below fast; without it they run as plain Python (same results, slower)
    from numba import njit
    from numba import types as nbt
    from numba.typed import Dict as NbDict
    from numba.typed import List as NbList
    HAVE_NUMBA = True
except ImportError:
    HAVE_NUMBA = False

    def njit(*args, **kwargs):
        return args[0] if len(args) == 1 and callable(args[0]) else (lambda f: f)


# ------------------------------------------------------------------------------------------------- fast kernels
@njit(cache=True)
def _walk_kernel(order, starts, stops, indptr, indices, inner_deg, deg, out, offsets):
    """Chains of chain_linker._ordered_chains (same order, same pixel order) from the CSR graph."""
    pos, k = 0, 0
    for g in range(len(starts)):
        s, e = starts[g], stops[g]
        first = order[s]
        if deg[first] >= 3:  # a junction pixel on its own
            continue
        offsets[k] = pos
        k += 1
        if e - s == 1:
            out[pos] = first
            pos += 1
            continue
        start = first
        for q in range(s, e):
            if inner_deg[order[q]] <= 1:
                start = order[q]
                break
        out[pos] = start
        size, prev, cur = 1, -1, start
        while True:
            nxt = -1
            for t in range(indptr[cur], indptr[cur + 1]):
                if indices[t] != prev:
                    nxt = indices[t]
                    break
            if nxt < 0 or nxt == start:
                break
            out[pos + size] = nxt
            size += 1
            prev, cur = cur, nxt
            if size > e - s:
                break
        pos += size
    offsets[k] = pos
    return k


@njit(cache=True)
def _end_means_kernel(cat, off, length, span, emb, dvec, tag, mdir):
    """Mean tag / direction over the span pixels at both ends of every chain, accumulated in float32 like
    ndarray.mean on float32 data (float32 sum, float64 division, rounded to float32)."""
    for k in range(len(off)):
        s = min(span, length[k])
        for e in range(2):
            start = off[k] if e == 0 else off[k] + length[k] - s
            for col in range(emb.shape[1]):
                acc = np.float32(0.0)
                for r in range(s):
                    acc += emb[cat[start + r], col]
                tag[k, e, col] = np.float32(np.float64(acc) / s)
            for col in range(2):
                acc = np.float32(0.0)
                for r in range(s):
                    acc += dvec[cat[start + r], col]
                mdir[k, e, col] = np.float32(np.float64(acc) / s)


@njit(cache=True)
def _ink_kernel(prob, p0, p1, count, thr, mean, share):
    H, W = prob.shape
    for q in range(len(p0)):
        c = count[q]
        total, hits = 0.0, 0
        for k in range(c):
            t = k / (c - 1) if c > 1 else 0.0
            x = p0[q, 0] + (p1[q, 0] - p0[q, 0]) * t
            y = p0[q, 1] + (p1[q, 1] - p0[q, 1]) * t
            v = prob[min(max(int(np.rint(y)), 0), H - 1), min(max(int(np.rint(x)), 0), W - 1)]
            total += v
            if v >= thr:
                hits += 1
        mean[q] = total / c / 255.0
        share[q] = hits / c


@njit(cache=True)
def _forest_kernel(X, baseline, tree_root, node_i, node_f):
    """Raw score of a fitted HistGradientBoosting forest: baseline plus tree values added in tree order, one row at a
    time. A node is one 32-byte record seen as ints (node_i: [1] left | right << 32, [2] feature + 1 (0 = leaf) |
    missing-goes-left << 16) or floats (node_f: [0] threshold, [3] leaf value)."""
    out = np.empty(X.shape[0])
    for r in range(X.shape[0]):
        acc = baseline
        for t in range(len(tree_root)):
            node = tree_root[t]
            while True:
                f = node_i[node, 2] & 0xFFFF
                if f == 0:
                    break
                x = X[r, f - 1]
                if (x <= node_f[node, 0]) if x == x else (node_i[node, 2] >> 16) != 0:
                    node = node_i[node, 1] & 0xFFFFFFFF
                else:
                    node = node_i[node, 1] >> 32
            acc += node_f[node, 3]
        out[r] = acc
    return out


@njit(cache=True)
def _douglas_peucker(xy, tol):
    """Boolean keep-mask of skimage.measure.approximate_polygon (same arithmetic, same tie-breaking)."""
    K = xy.shape[0]
    keep = np.zeros(K, np.bool_)
    keep[0] = True
    keep[K - 1] = True
    stack = np.empty((K + 1, 2), np.int64)
    stack[0, 0], stack[0, 1] = 0, K - 1
    top = 1
    while top > 0:
        top -= 1
        start, end = stack[top, 0], stack[top, 1]
        r0, c0, r1, c1 = xy[start, 0], xy[start, 1], xy[end, 0], xy[end, 1]
        dr, dc = r1 - r0, c1 - c0
        angle = -np.arctan2(dr, dc)
        sn, cs = np.sin(angle), np.cos(angle)
        seg = c0 * sn + r0 * cs
        best, arg = -1.0, -1
        for i in range(start + 1, end):
            dr0, dc0, dr1, dc1 = xy[i, 0] - r0, xy[i, 1] - c0, xy[i, 0] - r1, xy[i, 1] - c1
            if dr0 * dr + dc0 * dc > 0 and -dr1 * dr - dc1 * dc > 0:
                d = np.abs(xy[i, 0] * cs + xy[i, 1] * sn - seg)
            else:
                d = min(np.sqrt(dc0 ** 2 + dr0 ** 2), np.sqrt(dc1 ** 2 + dr1 ** 2))
            if d > best:
                best, arg = d, i
        if best > tol:
            stack[top, 0], stack[top, 1] = arg, end
            stack[top + 1, 0], stack[top + 1, 1] = start, arg
            top += 2
            keep[arg] = True
    return keep


def _poly(xy):
    """approximate_polygon(xy, 1.0) of a float (K, 2) array."""
    if HAVE_NUMBA and len(xy) > 2:
        return xy[_douglas_peucker(xy, 1.0)]
    from skimage.measure import approximate_polygon

    return approximate_polygon(xy, 1.0)


@njit(cache=True)
def _sift_up(hw, ha, hb, hva, hvb, i):
    while i > 0:
        p = (i - 1) // 2
        if (hw[i], ha[i], hb[i], hva[i], hvb[i]) < (hw[p], ha[p], hb[p], hva[p], hvb[p]):
            hw[i], hw[p] = hw[p], hw[i]
            ha[i], ha[p] = ha[p], ha[i]
            hb[i], hb[p] = hb[p], hb[i]
            hva[i], hva[p] = hva[p], hva[i]
            hvb[i], hvb[p] = hvb[p], hvb[i]
            i = p
        else:
            break


@njit(cache=True)
def _sift_down(hw, ha, hb, hva, hvb, i, size):
    while True:
        c = 2 * i + 1
        if c >= size:
            break
        if c + 1 < size and (hw[c + 1], ha[c + 1], hb[c + 1], hva[c + 1], hvb[c + 1]) < (
                hw[c], ha[c], hb[c], hva[c], hvb[c]):
            c += 1
        if (hw[c], ha[c], hb[c], hva[c], hvb[c]) < (hw[i], ha[i], hb[i], hva[i], hvb[i]):
            hw[i], hw[c] = hw[c], hw[i]
            ha[i], ha[c] = ha[c], ha[i]
            hb[i], hb[c] = hb[c], hb[i]
            hva[i], hva[c] = hva[c], hva[i]
            hvb[i], hvb[c] = hvb[c], hvb[i]
            i = c
        else:
            break


@njit(cache=True)
def _gaec_kernel(m, I, J, w, hw, ha, hb):
    """gaec() with typed dicts; (hw, ha, hb) is the sorted initial heap (positive edges, versions 0)."""
    adj = NbList()
    for _ in range(m):
        adj.append(NbDict.empty(nbt.int64, nbt.float64))
    for q in range(len(I)):
        i, j = I[q], J[q]
        adj[i][j] = adj[i].get(j, 0.0) + w[q]
        adj[j][i] = adj[j].get(i, 0.0) + w[q]
    version = np.zeros(m, np.int64)
    alive = np.ones(m, np.bool_)
    parent = np.arange(m)
    size = len(hw)
    cap = size * 2 + 1024
    W_, A_, B_ = np.empty(cap), np.empty(cap, np.int64), np.empty(cap, np.int64)
    VA, VB = np.zeros(cap, np.int64), np.zeros(cap, np.int64)
    W_[:size], A_[:size], B_[:size] = hw, ha, hb
    while size > 0:
        a, b, va, vb = A_[0], B_[0], VA[0], VB[0]
        size -= 1
        W_[0], A_[0], B_[0], VA[0], VB[0] = W_[size], A_[size], B_[size], VA[size], VB[size]
        _sift_down(W_, A_, B_, VA, VB, 0, size)
        if not (alive[a] and alive[b] and version[a] == va and version[b] == vb):
            continue
        if len(adj[a]) < len(adj[b]):
            a, b = b, a
        alive[b] = False
        parent[b] = a
        del adj[a][b]
        del adj[b][a]
        for c, x in adj[b].items():
            del adj[c][b]
            v = adj[a].get(c, 0.0) + x
            adj[a][c] = v
            adj[c][a] = v
        adj[b] = NbDict.empty(nbt.int64, nbt.float64)
        version[a] += 1
        for c, x in adj[a].items():
            if x > 0:
                if size == cap:
                    cap *= 2
                    W2, A2, B2 = np.empty(cap), np.empty(cap, np.int64), np.empty(cap, np.int64)
                    V2, U2 = np.zeros(cap, np.int64), np.zeros(cap, np.int64)
                    W2[:size], A2[:size], B2[:size], V2[:size], U2[:size] = (
                        W_[:size], A_[:size], B_[:size], VA[:size], VB[:size])
                    W_, A_, B_, VA, VB = W2, A2, B2, V2, U2
                W_[size], A_[size], B_[size], VA[size], VB[size] = -x, a, c, version[a], version[c]
                size += 1
                _sift_up(W_, A_, B_, VA, VB, size - 1)
    for k in range(m):
        r = k
        while parent[r] != r:
            r = parent[r]
        parent[k] = r
    return parent


# ---------------------------------------------------------------------------------------------------- chain table
def _seg_mean(values, cat, off, length):
    v = values[cat].astype(np.float64)
    s = np.add.reduceat(v, off, axis=0)
    return s / (length[:, None] if v.ndim == 2 else length)


def ordered_chains(n, a, b, deg):
    """chain_linker._ordered_chains (same chains, same order, same pixel order) as flat arrays: (pixels, offsets)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    keep = (deg[a] < 3) & (deg[b] < 3)
    graph = coo_matrix((np.ones(keep.sum(), np.int8), (a[keep], b[keep])), shape=(n, n)).tocsr()
    graph = graph + graph.T
    inner_deg = np.diff(graph.indptr)
    label = connected_components(graph, directed=False)[1]
    order = np.argsort(label, kind="stable")
    bounds = np.flatnonzero(np.diff(label[order])) + 1
    starts, stops = np.r_[0, bounds], np.r_[bounds, n]
    out = np.empty(n + len(starts) + 2, np.int64)
    offsets = np.empty(len(starts) + 1, np.int64)
    count = _walk_kernel(order, starts, stops, graph.indptr, graph.indices, inner_deg, deg, out, offsets)
    return out, offsets[:count + 1]


def chain_table(mask, image, features, span=12):
    """Skeleton chains (oriented top to bottom). Per-end arrays have shape (m, 2, ...): end 0 = top, 1 = bottom."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    from chain_linker import skeleton_graph_cached

    H, W = mask.shape
    ys, xs, a, b = skeleton_graph_cached(mask)
    n = len(ys)
    if n < 20:
        return None
    deg = np.bincount(a, minlength=n) + np.bincount(b, minlength=n)
    flat, offsets = ordered_chains(n, a, b, deg)
    sizes = np.diff(offsets)
    keep = sizes >= 2
    m = int(keep.sum())
    if m == 0:
        return None
    start, length = offsets[:-1][keep], sizes[keep]
    # orient every chain top to bottom (reverse it when it ends higher than it starts)
    flip = ys[flat[start + length - 1]] < ys[flat[start]]
    off = np.r_[0, np.cumsum(length)[:-1]]
    owner = np.repeat(np.arange(m), length)
    within = np.arange(len(owner)) - off[owner]
    src = np.where(flip[owner], start[owner] + length[owner] - 1 - within, start[owner] + within)
    cat = flat[src]
    chains = [cat[o:o + l] for o, l in zip(off, length)]
    chain_of = np.full(n, -1)
    pos_in = np.zeros(n, int)
    chain_of[cat] = owner
    pos_in[cat] = within

    # sparse feature table: tag and direction per skeleton pixel
    flat_idx = ys.astype(np.int64) * W + xs
    idx = features["idx"]
    pos = np.clip(np.searchsorted(idx, flat_idx), 0, max(len(idx) - 1, 0))
    found = (idx[pos] == flat_idx) if len(idx) else np.zeros(n, bool)
    E = features["emb"].shape[1]
    emb = np.zeros((n, E), np.float32)
    emb[found] = features["emb"][pos[found]]
    dvec = np.zeros((n, 2), np.float32)
    dvec[found] = features["dir"][pos[found]]
    prob = features["_prob"][ys, xs].astype(np.float32)
    colour = image[ys, xs].astype(np.float32)

    # junction cluster touched by each chain end (-1 = free tip): the smallest one when there are several
    junction = deg >= 3
    jj = junction[a] & junction[b]
    _, jlabel = connected_components(coo_matrix((np.ones(jj.sum(), np.int8), (a[jj], b[jj])), shape=(n, n)),
                                     directed=False)
    u = np.r_[a, b]
    v = np.r_[b, a]
    e = (chain_of[u] >= 0) & junction[v]
    u, v = u[e], v[e]
    k = chain_of[u]
    end = (pos_in[u] >= length[k] / 2).astype(int)
    big = np.iinfo(np.int64).max
    jun = np.full(m * 2, big)
    np.minimum.at(jun, k * 2 + end, jlabel[v])
    jun = np.where(jun == big, -1, jun).reshape(m, 2)

    # end points, outward geometric directions, mean tag and model direction over the span pixels at each end
    last = off + length - 1
    kk = np.minimum(span, length - 1)
    P = np.zeros((m, 2, 2))
    D = np.zeros((m, 2, 2))
    for e_, (here, there) in enumerate(((off, off + kk), (last, last - kk))):
        P[:, e_, 0], P[:, e_, 1] = xs[cat[here]], ys[cat[here]]
        d = np.column_stack([xs[cat[here]] - xs[cat[there]], ys[cat[here]] - ys[cat[there]]]).astype(float)
        D[:, e_] = d / np.maximum(np.hypot(d[:, 0], d[:, 1]), 1e-6)[:, None]
    T, M = np.zeros((m, 2, E)), np.zeros((m, 2, 2))
    _end_means_kernel(cat, off, length, span, emb, dvec, T, M)
    return {
        "m": m, "W": W, "ys": ys, "xs": xs, "chains": chains, "chain_of": chain_of, "length": length,
        "P": P, "D": D, "M": M, "T": T, "jun": jun, "emean": _seg_mean(emb, cat, off, length),
        "colour": _seg_mean(colour, cat, off, length), "prob": _seg_mean(prob, cat, off, length) / 255.0,
    }


# ------------------------------------------------------------------------------------------------ candidates
def candidates(t, gap_max, back=15, junction_cap=12, junction_keep=6):
    """Unordered chain pairs (i above j) with the ends used: dict of I, J, EI, EJ (0 top / 1 bottom), is_gap."""
    P, m = t["P"], t["m"]
    top, bot = P[:, 0], P[:, 1]
    # (a) gap candidates: bottom of i -> top of j, j below i
    by_top = np.argsort(top[:, 1], kind="stable")
    top_y = top[by_top, 1]
    gi, gj = [], []
    for i in range(m):
        lo = np.searchsorted(top_y, bot[i, 1] - back)
        hi = np.searchsorted(top_y, bot[i, 1] + gap_max, side="right")
        js = by_top[lo:hi]
        js = js[(js != i) & (top[js, 1] > top[i, 1])]
        if len(js):
            gap = np.maximum(top[js, 1] - bot[i, 1], 0)
            js = js[np.abs(top[js, 0] - bot[i, 0]) <= 20 + 0.15 * gap]
            gi.append(np.full(len(js), i))
            gj.append(js)
    gi = np.concatenate(gi) if gi else np.zeros(0, int)
    gj = np.concatenate(gj) if gj else np.zeros(0, int)
    # (b) junction candidates: every pair of ends touching the same junction cluster
    chain = np.r_[np.arange(m), np.arange(m)]
    end = np.r_[np.zeros(m, int), np.ones(m, int)]
    jid = np.r_[t["jun"][:, 0], t["jun"][:, 1]]
    sel = np.flatnonzero(jid >= 0)
    order = sel[np.argsort(jid[sel], kind="stable")]
    rows = []
    for g in np.split(order, np.flatnonzero(np.diff(jid[order])) + 1) if len(order) else []:
        if len(g) < 2:
            continue
        a, b = np.triu_indices(len(g), 1)
        if len(g) > junction_cap:
            xy = P[chain[g], end[g]]
            d = np.hypot(*(xy[:, None] - xy[None, :]).transpose(2, 0, 1))
            np.fill_diagonal(d, np.inf)
            near = np.argsort(d, axis=1)[:, :junction_keep]
            a = np.repeat(np.arange(len(g)), near.shape[1])
            b = near.ravel()
        ok = chain[g[a]] != chain[g[b]]
        rows.append(np.column_stack([chain[g[a[ok]]], end[g[a[ok]]], chain[g[b[ok]]], end[g[b[ok]]]]))
    jrows = np.concatenate(rows) if rows else np.zeros((0, 4), int)
    allrows = np.concatenate([jrows, np.column_stack([gi, np.ones(len(gi), int), gj, np.zeros(len(gi), int)])])
    isg = np.r_[np.zeros(len(jrows), bool), np.ones(len(gi), bool)]
    I, EI, J, EJ = allrows.T
    swap = (top[I, 1] > top[J, 1]) | ((top[I, 1] == top[J, 1]) & (I > J))  # i is the upper chain
    I, J, EI, EJ = np.where(swap, J, I), np.where(swap, I, J), np.where(swap, EJ, EI), np.where(swap, EI, EJ)
    dist = np.hypot(*(P[J, EJ] - P[I, EI]).T)
    first = np.lexsort((dist, isg))  # junction rows first, nearest first
    I, J, EI, EJ, isg, dist = I[first], J[first], EI[first], EJ[first], isg[first], dist[first]
    _, keep = np.unique(I.astype(np.int64) * m + J, return_index=True)
    return {"I": I[keep].astype(np.int64), "J": J[keep].astype(np.int64), "EI": EI[keep], "EJ": EJ[keep],
            "is_gap": isg[keep]}


def _rank(group, value):
    """Rank (0 = smallest value) of every row inside its group."""
    by_value = np.argsort(value, kind="stable")
    g = group[by_value]
    order = by_value[np.argsort(g.astype(np.uint16) if g.max() < 65536 else g, kind="stable")]
    g = group[order]
    start = np.r_[0, np.flatnonzero(np.diff(g)) + 1]
    first = np.repeat(start, np.diff(np.r_[start, len(g)]))
    rank = np.empty(len(group))
    rank[order] = np.arange(len(g)) - first
    return rank


def _ink(prob, p0, p1, budget=4_000_000):
    """Mean probability / 255 and share of samples >= INK on the straight segment p0 -> p1 (1 px steps)."""
    H, W = prob.shape
    dist = np.hypot(*(p1 - p0).T)
    count = np.ceil(dist).astype(np.int64) + 1  # a zero-length segment gets its one end pixel
    mean, share = np.zeros(len(p0)), np.zeros(len(p0))
    if HAVE_NUMBA:
        _ink_kernel(prob, p0, p1, count, INK, mean, share)
        return mean, share
    ends = np.cumsum(count)
    start = 0
    while start < len(p0):
        stop = int(np.searchsorted(ends, (ends[start - 1] if start else 0) + budget, side="right"))
        stop = max(stop, start + 1)
        sl = slice(start, stop)
        cnt = count[sl]
        owner = np.repeat(np.arange(len(cnt)), cnt)
        first = np.r_[0, np.cumsum(cnt)[:-1]]
        k = np.arange(cnt.sum()) - first[owner]
        tt = np.where(cnt[owner] > 1, k / np.maximum(cnt[owner] - 1, 1), 0.0)
        q = p0[sl][owner] + (p1[sl][owner] - p0[sl][owner]) * tt[:, None]
        v = prob[np.clip(np.rint(q[:, 1]).astype(int), 0, H - 1), np.clip(np.rint(q[:, 0]).astype(int), 0, W - 1)]
        mean[sl] = np.add.reduceat(v.astype(np.float64), first) / cnt / 255.0
        share[sl] = np.add.reduceat((v >= INK).astype(np.float64), first) / cnt
        start = stop
    return mean, share


def pair_features(t, C, prob):
    """Float32 matrix (rows = candidate pairs, columns = PAIR_FEATURES), computed from the two ends used."""
    I, J, EI, EJ = C["I"], C["J"], C["EI"], C["EJ"]
    pi, pj = t["P"][I, EI], t["P"][J, EJ]
    di, dj = t["D"][I, EI], t["D"][J, EJ]
    delta = pj - pi
    dist = np.hypot(delta[:, 0], delta[:, 1])
    ink_mean, ink_share = _ink(prob, pi, pj)
    m = t["m"]
    both = np.bincount(np.r_[I, J], minlength=m)
    rank = _rank(np.r_[I, J], np.r_[dist, dist])
    top, bot = t["P"][:, 0, 1], t["P"][:, 1, 1]
    cols = {
        "dy": np.abs(delta[:, 1]), "dx": np.abs(delta[:, 0]), "dist": dist,
        "lat_i": np.abs(delta[:, 0] * di[:, 1] - delta[:, 1] * di[:, 0]),
        "lat_j": np.abs(delta[:, 0] * dj[:, 1] - delta[:, 1] * dj[:, 0]),
        "angle": np.arccos(np.clip(-(di * dj).sum(1), -1.0, 1.0)),  # 0 when the ends point exactly at each other
        "dir_agree": (t["M"][I, EI] * t["M"][J, EJ]).sum(1),
        "tag_end": np.linalg.norm(t["T"][I, EI] - t["T"][J, EJ], axis=1),
        "tag_mean": np.linalg.norm(t["emean"][I] - t["emean"][J], axis=1),
        "colour": np.linalg.norm(t["colour"][I] - t["colour"][J], axis=1),
        "len_i": t["length"][I], "len_j": t["length"][J], "prob_i": t["prob"][I], "prob_j": t["prob"][J],
        "same_junction": ((t["jun"][I, EI] == t["jun"][J, EJ]) & (t["jun"][I, EI] >= 0)).astype(float),
        "ink_mean": ink_mean, "ink_share": ink_share, "rank_i": rank[:len(I)], "rank_j": rank[len(I):],
        "ncand_i": both[I], "ncand_j": both[J], "x_pos": 0.5 * (pi[:, 0] + pj[:, 0]) / t["W"],
        "is_gap": C["is_gap"].astype(float),
        "v_overlap": np.maximum(np.minimum(bot[I], bot[J]) - np.maximum(top[I], top[J]), 0),
    }
    return np.column_stack([cols[name] for name in PAIR_FEATURES]).astype(np.float32)


# ----------------------------------------------------------------------------------------------------- labels
def gap_chains(gt, xs, ys, t, member):
    """gap[g, k]: chain k belongs to no curve, yet >= half of its pixels lie within GAP_TOL of the straight line
    across one of curve g's annotator gaps (a null in the curve). The ink there is real; it was just not traced."""
    from scipy.spatial import cKDTree

    G, m = member.shape
    gap = np.zeros((G, m), bool)
    pts, cur = [], []
    for g, arrays in enumerate(gt):
        for a, b in zip(arrays[:-1], arrays[1:]):
            p0, p1 = a[-1], b[0]
            n = int(np.hypot(*(p1 - p0)) // 2) + 2
            tt = np.linspace(0.0, 1.0, n)[1:-1]  # strictly between the two traced ends
            if len(tt):
                pts.append(p0 + (p1 - p0) * tt[:, None])
                cur.append(np.full(len(tt), g))
    if not pts:
        return gap
    pts, cur = np.concatenate(pts), np.concatenate(cur)
    d = cKDTree(np.column_stack([xs, ys])).sparse_distance_matrix(cKDTree(pts), GAP_TOL, output_type="ndarray")
    key = np.unique(d["i"].astype(np.int64) * G + cur[d["j"]])
    pix, c = key // G, key % G
    sel = t["chain_of"][pix] >= 0
    ck, cnt = np.unique(t["chain_of"][pix[sel]].astype(np.int64) * G + c[sel], return_counts=True)
    ck_chain, ck_curve = ck // G, ck % G
    keep = (cnt >= 0.5 * t["length"][ck_chain]) & (member.sum(0)[ck_chain] == 0)
    gap[ck_curve[keep], ck_chain[keep]] = True
    return gap


def oracle_labels(metric, gt_cell, zone_cell, t, C, gap_labels="positive"):
    """(labels float32, NaN = ignore; connectivity (pixels in the largest label-1 component, pixels)); None if the
    well has no annotated curves. Chain k belongs to the curves of which >= half of its pixels lie within TAU.
    gap_labels says what happens to chains that lie in an annotator gap (see gap_chains): "junk" (the old labels:
    pairs with curve pieces say "do not join"), "ignore" (every pair touching them is unknown) or "positive" (a
    chain in exactly one curve's gap joins that curve)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree

    gt = metric._parse_curves(gt_cell, ValueError, "gt")
    zone = metric._parse_zone(zone_cell)
    G = len(gt)
    if G == 0:
        return None
    xs, ys, m, I, J = t["xs"], t["ys"], t["m"], C["I"], C["J"]
    gpts, gcur = [], []
    for g, arrays in enumerate(gt):
        for arr in arrays:
            s = metric._sample(arr)
            gpts.append(s)
            gcur.append(np.full(len(s), g))
    gpts, gcur = np.concatenate(gpts), np.concatenate(gcur)
    d = cKDTree(np.column_stack([xs, ys])).sparse_distance_matrix(cKDTree(gpts), TAU, output_type="ndarray")
    key = np.unique(d["i"].astype(np.int64) * G + gcur[d["j"]])
    pix, cur = key // G, key % G
    sel = t["chain_of"][pix] >= 0
    ck, cnt = np.unique(t["chain_of"][pix[sel]].astype(np.int64) * G + cur[sel], return_counts=True)
    ck_chain, ck_curve = ck // G, ck % G
    keep = cnt >= 0.5 * t["length"][ck_chain]
    member = np.zeros((G, m), bool)  # member[g, k]: chain k belongs to curve g
    member[ck_curve[keep], ck_chain[keep]] = True
    gap_chain = gap_chains(gt, xs, ys, t, member) if gap_labels != "junk" else np.zeros((G, m), bool)
    if gap_labels == "positive":  # a chain inside exactly one curve's gap is a piece of that curve
        only = gap_chain.sum(0) == 1
        member |= gap_chain & only
    ncur = member.sum(0)
    sid = np.zeros(m, int)  # id of the set of curves of a chain; 0 = no curve
    ids = {}
    for k in np.flatnonzero(ncur):
        sid[k] = ids.setdefault(tuple(np.flatnonzero(member[:, k])), len(ids) + 1)
    inside = np.zeros(len(xs), bool)
    for x0, y0, x1, y1 in zone:
        inside |= (xs >= x0) & (xs <= x1) & (ys >= y0) & (ys <= y1)
    cat = np.concatenate(t["chains"])
    off = np.r_[0, np.cumsum(t["length"])[:-1]]
    in_zone = _seg_mean(inside.astype(np.float32), cat, off, t["length"]) >= 0.5
    inter = np.zeros(len(I), bool)
    for g in range(G):
        inter |= member[g][I] & member[g][J]
    si, sj = sid[I], sid[J]
    label = np.zeros(len(I), np.float32)  # disjoint sets, or curve piece vs junk
    label[inter & (si != sj)] = np.nan  # a chain shared by overlapping curves
    label[(si == 0) & (sj == 0)] = np.nan  # junk vs junk: unknown
    label[(si == sj) & (si > 0)] = 1.0
    if gap_labels != "junk":  # untraced ink in an annotator gap is not junk: unknown instead of "do not join"
        in_gap = gap_chain.any(0) & (ncur == 0)
        label[in_gap[I] | in_gap[J]] = np.nan
    label[~(in_zone[I] & in_zone[J])] = np.nan
    # group connectivity: pixels of single-curve in-zone chains inside the largest label-1 component of their curve
    pos = label == 1.0
    _, comp = connected_components(coo_matrix((np.ones(pos.sum(), np.int8), (I[pos], J[pos])), shape=(m, m)),
                                   directed=False)
    best = total = 0
    single = np.flatnonzero((ncur == 1) & in_zone)
    for g in range(G):
        ks = single[member[g][single]]
        if len(ks):
            best += np.bincount(comp[ks], weights=t["length"][ks]).max()
            total += t["length"][ks].sum()
    return label, (float(best), float(total))


# ---------------------------------------------------------------------------------------------------- clustering
def edge_weight(prob, p_split):
    """logit(p) - logit(p_split), clipped to [-8, 8]."""
    p = np.clip(prob, 1e-6, 1 - 1e-6)
    return np.clip(np.log(p / (1 - p)) - np.log(p_split / (1 - p_split)), -8.0, 8.0)


def gaec(m, I, J, w):
    """Greedy additive edge contraction: cluster label (0..) of every one of m nodes."""
    if HAVE_NUMBA:
        pos = np.flatnonzero(w > 0)
        init = np.lexsort((J[pos], I[pos], -w[pos]))  # a sorted array is a valid heap; versions are all 0
        parent = _gaec_kernel(m, I.astype(np.int64), J.astype(np.int64), w.astype(np.float64),
                              -w[pos][init].astype(np.float64), I[pos][init].astype(np.int64),
                              J[pos][init].astype(np.int64))
        return np.unique(parent, return_inverse=True)[1]
    adj = [{} for _ in range(m)]
    for i, j, x in zip(I.tolist(), J.tolist(), w.tolist()):
        adj[i][j] = adj[i].get(j, 0.0) + x
        adj[j][i] = adj[j].get(i, 0.0) + x
    version = [0] * m
    alive = [True] * m
    parent = list(range(m))
    heap = [(-x, i, j, 0, 0) for i, j, x in zip(I.tolist(), J.tolist(), w.tolist()) if x > 0]
    heapq.heapify(heap)
    while heap:
        negw, a, b, va, vb = heapq.heappop(heap)
        if not (alive[a] and alive[b] and version[a] == va and version[b] == vb):
            continue  # stale entry: a cluster changed or disappeared since it was pushed
        if len(adj[a]) < len(adj[b]):
            a, b = b, a  # merge the smaller neighbour table into the larger
        alive[b] = False
        parent[b] = a
        del adj[a][b], adj[b][a]
        for c, x in adj[b].items():
            del adj[c][b]
            adj[a][c] = adj[c][a] = adj[a].get(c, 0.0) + x
        adj[b] = {}
        version[a] += 1
        for c, x in adj[a].items():
            if x > 0:
                heapq.heappush(heap, (-x, a, c, version[a], version[c]))
    for k in range(m):  # path compression
        r = k
        while parent[r] != r:
            r = parent[r]
        parent[k] = r
    return np.unique(parent, return_inverse=True)[1]


def cluster(t, C, prob, p, weight=None):
    """Cluster label per chain. weight overrides the weights from prob (used by the oracle)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    m, I, J = t["m"], C["I"], C["J"]
    if p["solver"] == "cc":
        ok = prob >= p["p_link"]
        return connected_components(coo_matrix((np.ones(ok.sum(), np.int8), (I[ok], J[ok])), shape=(m, m)),
                                    directed=False)[1]
    return gaec(m, I, J, edge_weight(prob, p["p_split"]) if weight is None else weight)


# ------------------------------------------------------------------------------------------------------ output
def assemble(t, label, p):
    """Curves (lists of [x, y] with None gaps) from cluster labels, as oracle_link.assemble."""
    top_y = t["P"][:, 0, 1]
    order = np.lexsort((np.arange(t["m"]), top_y, label))
    curves = []
    for g in np.split(order, np.flatnonzero(np.diff(label[order])) + 1):
        total = int(t["length"][g].sum())
        if total < p["min_track"]:
            continue
        out, last = [], None
        for k in g:  # already ordered by top row
            c = t["chains"][k]
            poly = np.rint(_poly(np.column_stack([t["xs"][c], t["ys"][c]]).astype(float))).astype(int)
            if len(poly) < 2:
                continue
            if last is not None and np.hypot(*(poly[0] - last)) > p["join_dist"]:
                out.append(None)
            out += poly.tolist()
            last = poly[-1]
        if sum(q is not None for q in out) >= 2:
            curves.append((total, out))
    curves.sort(key=lambda x: -x[0])
    return [c for _, c in curves[:p["max_curves"]]]


def _model(path):
    if path not in _MODELS:
        with open(path, "rb") as f:
            _MODELS[path] = pickle.load(f)
    return _MODELS[path]


def predict_pairs(model, X):
    """clf.predict_proba(X)[:, 1], computed row by row through all trees (same values, much less memory traffic).
    Falls back on scikit-learn when numba is missing or the model has categorical splits / several outputs."""
    clf = model["clf"]
    if not HAVE_NUMBA:
        return clf.predict_proba(X)[:, 1]
    if "_forest" not in model:
        model["_forest"] = None
        try:  # private scikit-learn attributes: on any surprise use predict_proba instead
            trees = [tree for it in clf._predictors for tree in it]
            if len(trees) == len(clf._predictors) and not any(tr.nodes["is_categorical"].any() for tr in trees):
                nodes = np.concatenate([tr.nodes for tr in trees])
                root = np.r_[0, np.cumsum([len(tr.nodes) for tr in trees])]
                base = np.repeat(root[:-1], np.diff(root))  # children are stored relative to their tree
                leaf = nodes["is_leaf"].astype(bool)
                records = np.zeros((len(nodes), 4), np.int64)
                as_float = records.view(np.float64)
                as_float[:, 0], as_float[:, 3] = nodes["num_threshold"], nodes["value"]
                records[:, 1] = (base + nodes["left"]) | ((base + nodes["right"].astype(np.int64)) << 32)
                records[:, 2] = (np.where(leaf, 0, nodes["feature_idx"] + 1)
                                 | (nodes["missing_go_to_left"].astype(np.int64) << 16))
                model["_forest"] = (float(clf._baseline_prediction.ravel()[0]), root[:-1].copy(), records, as_float)
        except Exception:
            model["_forest"] = None
    if model["_forest"] is None:
        return clf.predict_proba(X)[:, 1]
    return clf._loss.link.inverse(_forest_kernel(np.ascontiguousarray(X, np.float32), *model["_forest"]))


def curves_from_mask(mask, image, features, params=None):
    """params (a dict) replaces ROGII_LINK_PARAMS; None reads the environment variable as before."""
    p = _params(params)
    if not p.get("link_model") or not Path(p["link_model"]).exists():
        raise RuntimeError("link_solver needs ROGII_LINK_PARAMS with 'link_model' pointing to a trained model "
                           f"pickle (got {p.get('link_model')!r}); create one with: link_solver.py train")
    model = _model(p["link_model"])
    t = chain_table(mask, image, features, p["end_span"])
    if t is None:
        return []
    C = candidates(t, p["gap_max"], p["back"])
    prob = predict_pairs(model, pair_features(t, C, features["_prob"])) if len(C["I"]) else np.zeros(0)
    return assemble(t, cluster(t, C, prob, p), p)


# ------------------------------------------------------------------------------------------------------ command line
def _load_well(png, npz, tif):
    from PIL import Image

    Image.MAX_IMAGE_PIXELS = None
    with Image.open(png) as source:
        prob = np.asarray(source)
    with np.load(npz) as f:
        features = {"idx": f["idx"], "emb": f["emb"].astype(np.float32), "dir": f["dir"].astype(np.float32) / 127.0}
    features["_prob"] = prob
    with Image.open(tif) as source:
        image = np.asarray(source.convert("RGB"))
    return prob, image, features


def well_features(job):
    import candidate_filter as cf
    import pandas as pd

    well, gt_cell, zone_cell, png, npz, tif, gap_labels = job
    prob, image, features = _load_well(png, npz, tif)
    t = chain_table(prob >= INK, image, features, DEFAULTS["end_span"])
    if t is None:
        return None
    C = candidates(t, DEFAULTS["gap_max"], DEFAULTS["back"])
    res = oracle_labels(cf.load_metric(), gt_cell, zone_cell, t, C, gap_labels)
    if res is None:
        return None
    frame = pd.DataFrame(pair_features(t, C, prob), columns=PAIR_FEATURES)
    frame.insert(0, "j", C["J"].astype(np.int32))
    frame.insert(0, "i", C["I"].astype(np.int32))
    frame.insert(0, "well", well)
    frame["label"] = res[0]
    return frame, res[1]


def well_oracle(job):
    import candidate_filter as cf

    well, gt_cell, zone_cell, png, npz, tif, model_path, gap_labels = job
    prob, image, features = _load_well(png, npz, tif)
    p = dict(DEFAULTS)
    t = chain_table(prob >= INK, image, features, p["end_span"])
    if t is None:
        return well, "[]"
    C = candidates(t, p["gap_max"], p["back"])
    res = oracle_labels(cf.load_metric(), gt_cell, zone_cell, t, C, gap_labels)
    if res is None:
        return well, "[]"
    label = res[0]
    w = np.where(label == 1, 8.0, -8.0)
    unknown = np.isnan(label)
    w[unknown] = 0.0
    if model_path and unknown.any():
        q = _model(model_path)["clf"].predict_proba(pair_features(t, C, prob))[:, 1]
        w[unknown] = edge_weight(q, p["p_split"])[unknown]
    curves = assemble(t, cluster(t, C, None, p, weight=w), p)
    return well, json.dumps(curves, separators=(",", ":"))


def _jobs(args, extra=()):
    import pandas as pd

    wells = [w.strip() for w in args.wells.read_text().split() if w.strip()]
    truth = pd.read_csv(args.truth, dtype=str).set_index("id")
    return [(w, truth.at[w, "curves"], truth.at[w, "zone"], str(args.cache / f"{w}.png"),
             str(args.cache / f"{w}.npz"), str(args.scan_dir / f"{w}.tif"), *extra) for w in wells if w in truth.index]


def _pool(args, func, jobs):
    import candidate_filter as cf

    with mp.get_context("spawn").Pool(args.workers, initializer=cf.load_metric) as pool:
        return pool.map(func, jobs, chunksize=1)


def cmd_features(args):
    import pandas as pd

    jobs = _jobs(args, (args.gap_labels,))
    done = [(j[0], r) for j, r in zip(jobs, _pool(args, well_features, jobs)) if r is not None]
    table = pd.concat([r[0] for _, r in done], ignore_index=True)
    table.to_parquet(args.out, index=False)
    best, total = sum(r[1][0] for _, r in done), sum(r[1][1] for _, r in done)
    for w, r in done:
        print(f"{w}: {len(r[0]):,} pairs, group connectivity {r[1][0] / max(r[1][1], 1):.4f}")
    lab = table["label"].dropna()
    print(f"group connectivity {best:,.0f} of {total:,.0f} pixels = {best / max(total, 1):.4f}")
    print(f"labelled pairs {len(lab):,}, positive share {lab.mean():.4f}; ignored {table['label'].isna().sum():,}")


def cmd_train(args):
    import pandas as pd
    from sklearn.ensemble import HistGradientBoostingClassifier

    table = pd.concat([pd.read_parquet(f) for f in args.features], ignore_index=True)
    table = table[table["label"].notna()]
    X, y = table[PAIR_FEATURES].to_numpy(np.float32), table["label"].to_numpy().astype(int)
    params = {"max_iter": 400, "learning_rate": 0.05, "max_leaf_nodes": 31, "random_state": 0}
    clf = HistGradientBoostingClassifier(**params).fit(X, y)
    with open(args.model, "wb") as f:
        pickle.dump({"clf": clf, "features": PAIR_FEATURES, "params": params}, f)
    print(f"trained on {len(y):,} pairs ({y.mean():.4f} positive) -> {args.model}")


def cmd_oracle(args):
    import pandas as pd

    jobs = _jobs(args, (str(args.model) if args.model else "", args.gap_labels))
    results = _pool(args, well_oracle, jobs)
    pd.DataFrame({"id": [r[0] for r in results], "curves": [r[1] for r in results]}).to_csv(
        f"{args.out}_truepairs.csv", index=False)
    print(f"wrote {args.out}_truepairs.csv ({len(results)} wells)")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("features", "oracle"):
        f = sub.add_parser(name)
        f.add_argument("--wells", type=Path, required=True)
        f.add_argument("--truth", type=Path, required=True)
        f.add_argument("--cache", type=Path, required=True)
        f.add_argument("--scan-dir", type=Path, required=True)
        f.add_argument("--out", type=Path if name == "features" else str, required=True)
        f.add_argument("--workers", type=int, default=4)
        f.add_argument("--gap-labels", choices=("positive", "ignore", "junk"), default="positive",
                       help="chains in annotator gaps: same curve (default), unknown, or the old 'do not join'")
        if name == "oracle":
            f.add_argument("--model", type=Path)
    t = sub.add_parser("train")
    t.add_argument("--features", type=Path, nargs="+", required=True)
    t.add_argument("--model", type=Path, required=True)
    args = parser.parse_args()
    {"features": cmd_features, "train": cmd_train, "oracle": cmd_oracle}[args.cmd](args)


if __name__ == "__main__":
    main()
