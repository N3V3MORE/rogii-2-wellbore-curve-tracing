"""Trace separate curves by cutting the skeleton at junctions and relinking the pieces by direction.

The organizer's linker keeps every connected skeleton component as one curve, so two curves that touch or cross
become one (a merge). Here the skeleton is cut into chains at every junction pixel; each chain gets an end
position, an outward direction at both ends and a colour; chains are then linked end to start, cheapest first,
preferring the continuation that keeps the same direction and colour. At a crossing the straight-through pieces
pair up, so the two curves stay apart.

Pieces that nearly touch are joined without a gap: the metric drops parts shorter than 50 px, so a null between
two short pieces of the same curve would lose them.

Tuning: set ROGII_LINK_PARAMS to a JSON object overriding entries of DEFAULTS.
"""

import json
import os

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from skimage.measure import approximate_polygon
from skimage.morphology import skeletonize

DEFAULTS = {
    "min_chain": 6,  # pixels; shorter chains (spurs at junctions) are dropped
    "end_span": 15,  # pixels used to measure the direction at a chain end
    "gap_max": 600,  # rows a link may bridge
    "back": 15,  # rows a link may go upwards (overlap at a junction)
    "lat_base": 6.0,  # allowed sideways miss at zero gap, pixels
    "lat_slope": 0.08,  # extra sideways miss allowed per pixel of gap
    "max_angle": 0.9,  # radians between the two directions
    "col_max": 110.0,  # RGB distance
    "w_lat": 1.0,
    "w_angle": 25.0,
    "w_col": 0.25,
    "w_gap": 0.03,
    "join_dist": 20.0,  # links shorter than this are drawn without a null
    "min_track": 100,  # pixels of skeleton for a curve to be kept
    "max_curves": 300,
}


def _params():
    params = dict(DEFAULTS)
    if os.environ.get("ROGII_LINK_PARAMS"):
        params.update(json.loads(os.environ["ROGII_LINK_PARAMS"]))
    return params


def _skeleton_graph(mask):
    skeleton = skeletonize(mask)
    ys, xs = np.nonzero(skeleton)
    return _graph_from_ys_xs(ys, xs, mask.shape)


def _graph_from_ys_xs(ys, xs, shape):
    """Adjacency graph of the skeleton pixels (ys, xs), sorted row-major as np.nonzero returns them."""
    H, W = shape
    key = ys.astype(np.int64) * W + xs
    n = len(key)
    a_list, b_list = [], []
    for dy, dx in ((0, 1), (1, -1), (1, 0), (1, 1)):
        ok = (xs + dx >= 0) & (xs + dx < W) & (ys + dy < H)
        nk = key[ok] + dy * W + dx
        pos = np.searchsorted(key, nk)
        pos[pos >= n] = n - 1
        hit = key[pos] == nk
        a_list.append(np.flatnonzero(ok)[hit])
        b_list.append(pos[hit])
    a = np.concatenate(a_list) if a_list else np.zeros(0, np.int64)
    b = np.concatenate(b_list) if b_list else np.zeros(0, np.int64)
    return ys, xs, a, b


_CACHE = {}


def skeleton_graph_cached(mask):
    """_skeleton_graph(mask), computed once for the same mask object (one-entry memo).

    Linkers called one after another on the SAME mask in one process (run_inst.py --linkers) share it. The entry
    keeps a reference to the mask, so its id cannot be recycled while it is cached. The returned arrays are marked
    read-only: callers must not modify them (copy first). Call clear_skeleton_cache() when done with a mask.
    """
    entry = _CACHE.get("entry")
    if entry is not None and entry["mask"] is mask and entry["shape"] == mask.shape:
        return entry["graph"]
    graph = _skeleton_graph(mask)
    for arr in graph:
        arr.setflags(write=False)
    _CACHE["entry"] = {"mask": mask, "shape": mask.shape, "graph": graph, "chains": None}
    return graph


def prime_skeleton(mask, skeleton):
    """Cache the graph of mask from an already computed skeleton, so skeleton_graph_cached(mask) does not call
    skeletonize again. skeleton is the bool image skeletonize(mask) or its flat pixel indices in row-major order
    (np.flatnonzero of that image); both give the same graph. The entry is stored exactly as skeleton_graph_cached
    would store it (same identity memo), and the returned arrays are read-only; clear_skeleton_cache() releases it.
    """
    if skeleton.dtype == np.bool_:
        if skeleton.shape != mask.shape:
            raise ValueError(f"skeleton shape {skeleton.shape} does not match mask shape {mask.shape}")
        ys, xs = np.nonzero(skeleton)
    else:
        indices = np.asarray(skeleton)
        if indices.ndim != 1:
            raise ValueError("skeleton indices must be flat")
        H, W = mask.shape
        ys, xs = indices // W, indices % W
    graph = _graph_from_ys_xs(ys, xs, mask.shape)
    for arr in graph:
        arr.setflags(write=False)
    _CACHE["entry"] = {"mask": mask, "shape": mask.shape, "graph": graph, "chains": None}
    return graph


def ordered_chains_cached(n, a, b, deg):
    """_ordered_chains(n, a, b, deg); reused when a is the edge array of the cached graph (deg is then identical,
    it is computed from a and b). The chains are read-only arrays in a list that callers must not modify."""
    entry = _CACHE.get("entry")
    if entry is None or entry["graph"][2] is not a or entry["graph"][3] is not b:
        return _ordered_chains(n, a, b, deg)
    if entry["chains"] is None:
        chains = _ordered_chains(n, a, b, deg)
        for c in chains:
            c.setflags(write=False)
        entry["chains"] = chains
    return entry["chains"]


def clear_skeleton_cache():
    _CACHE.clear()


def _ordered_chains(n, a, b, deg):
    """Simple paths between junctions and tips, each as an ordered array of pixel indices."""
    keep = (deg[a] < 3) & (deg[b] < 3)
    ca, cb = a[keep], b[keep]
    graph = coo_matrix((np.ones(len(ca), np.int8), (ca, cb)), shape=(n, n)).tocsr()
    graph = graph + graph.T
    indptr, indices = graph.indptr, graph.indices
    inner_deg = np.diff(indptr)
    ncomp, label = connected_components(graph, directed=False)
    order = np.argsort(label, kind="stable")
    bounds = np.flatnonzero(np.diff(label[order])) + 1
    chains = []
    for group in np.split(order, bounds):
        if deg[group[0]] >= 3:  # a junction pixel on its own
            continue
        if len(group) == 1:
            chains.append(group)
            continue
        ends = group[inner_deg[group] <= 1]
        start = ends[0] if len(ends) else group[0]  # a closed loop has no end; start anywhere
        path = [start]
        prev, cur = -1, start
        while True:
            nxt = -1
            for j in indices[indptr[cur]:indptr[cur + 1]]:
                if j != prev:
                    nxt = j
                    break
            if nxt < 0 or nxt == start:
                break
            path.append(nxt)
            prev, cur = cur, nxt
            if len(path) > len(group):
                break
        chains.append(np.array(path))
    return chains


def curves_from_mask(mask, image):
    p = _params()
    ys, xs, a, b = _skeleton_graph(mask)
    n = len(ys)
    if n < 20:
        return []
    deg = np.bincount(a, minlength=n) + np.bincount(b, minlength=n)
    chains = [c for c in _ordered_chains(n, a, b, deg) if len(c) >= p["min_chain"]]
    if not chains:
        return []

    # Orient every chain top to bottom and measure its ends.
    pts, top, bot, dtop, dbot, colour, size = [], [], [], [], [], [], []
    span = p["end_span"]
    for c in chains:
        xy = np.column_stack([xs[c], ys[c]]).astype(float)
        if xy[-1, 1] < xy[0, 1]:
            xy = xy[::-1]
            c = c[::-1]
        k = min(span, len(xy) - 1)
        d_top = xy[0] - xy[k]  # pointing outwards (up) from the top end
        d_bot = xy[-1] - xy[-1 - k]  # pointing outwards (down) from the bottom end
        dtop.append(d_top / max(np.hypot(*d_top), 1e-6))
        dbot.append(d_bot / max(np.hypot(*d_bot), 1e-6))
        top.append(xy[0])
        bot.append(xy[-1])
        pts.append(xy)
        colour.append(image[ys[c], xs[c]].astype(float).mean(axis=0))
        size.append(len(c))
    top, bot = np.array(top), np.array(bot)
    dtop, dbot = np.array(dtop), np.array(dbot)
    colour, size = np.array(colour), np.array(size)
    m = len(chains)

    # Candidate links: bottom end of i -> top end of j.
    by_top = np.argsort(top[:, 1])
    top_y = top[by_top, 1]
    cand = []
    for i in range(m):
        lo = np.searchsorted(top_y, bot[i, 1] - p["back"])
        hi = np.searchsorted(top_y, bot[i, 1] + p["gap_max"], side="right")
        js = by_top[lo:hi]
        js = js[js != i]
        if len(js) == 0:
            continue
        delta = top[js] - bot[i]
        dist = np.hypot(delta[:, 0], delta[:, 1])
        gap = np.maximum(delta[:, 1], 0.0)
        # sideways miss: distance of j's top from the line continuing i's bottom direction
        lateral = np.abs(delta[:, 0] * dbot[i, 1] - delta[:, 1] * dbot[i, 0])
        lateral = np.where(dist < 4, 0.0, lateral)
        # direction change: i leaves downwards along dbot[i]; j arrives along -dtop[j]
        cosang = np.clip(-(dtop[js] @ dbot[i]), -1.0, 1.0)
        angle = np.arccos(cosang)
        cdist = np.linalg.norm(colour[js] - colour[i], axis=1)
        ok = ((lateral <= p["lat_base"] + p["lat_slope"] * gap)
              & ((angle <= p["max_angle"]) | (dist < 4))
              & (cdist <= p["col_max"]))
        cost = (p["w_lat"] * lateral + p["w_angle"] * angle + p["w_col"] * cdist + p["w_gap"] * gap)
        for j, c_, d_ in zip(js[ok], cost[ok], dist[ok]):
            cand.append((float(c_), i, int(j), float(d_)))
    cand.sort()

    root = list(range(m))

    def find(x):
        while root[x] != x:
            root[x] = root[root[x]]
            x = root[x]
        return x

    nxt = [-1] * m
    prv = [-1] * m
    link_dist = {}
    for _, i, j, d in cand:
        if nxt[i] >= 0 or prv[j] >= 0:
            continue
        ri, rj = find(i), find(j)
        if ri == rj:
            continue
        root[ri] = rj
        nxt[i], prv[j] = j, i
        link_dist[i] = d

    curves = []
    for s in range(m):
        if prv[s] >= 0:
            continue
        seq, total, cur = [], 0, s
        while cur >= 0:
            seq.append(cur)
            total += size[cur]
            cur = nxt[cur]
        if total < p["min_track"]:
            continue
        out = []
        for k, c in enumerate(seq):
            poly = approximate_polygon(pts[c], 1.0)
            if k > 0 and link_dist[seq[k - 1]] > p["join_dist"]:
                out.append(None)
            out += np.rint(poly).astype(int).tolist()
        curves.append((total, out))
    curves.sort(key=lambda t: -t[0])
    return [c for _, c in curves[:p["max_curves"]]]
