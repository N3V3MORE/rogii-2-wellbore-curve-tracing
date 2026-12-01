"""Link skeleton pieces into curves using the model's per-pixel curve tags (embeddings) and directions.

1. Skeleton of the curve mask, cut into chains at junction pixels (as in chain_linker).
2. Every chain gets, at both ends, the mean tag and the mean predicted direction of its last few pixels, plus
   its geometric direction.
3. Chain ends are linked bottom -> top, cheapest first. The cost adds the tag distance (pieces of the same curve
   have close tags, different curves far apart), the turn between the two directions and the sideways miss.
   Links whose tags are clearly different are refused, which is what keeps crossing curves apart.
4. Pieces that nearly touch are joined without a null (the metric drops parts shorter than 50 px).

features: dict with "idx" (flat pixel indices, sorted), "emb" (N x E float) and "dir" (N x 2 float, cos/sin of
twice the angle), covering at least the mask pixels. Tune with ROGII_LINK_PARAMS (JSON).
"""

import json
import os

import numpy as np
from skimage.measure import approximate_polygon

from chain_linker import ordered_chains_cached as _ordered_chains
from chain_linker import skeleton_graph_cached as _skeleton_graph

DEFAULTS = {
    "min_chain": 2,
    "end_span": 12,
    "gap_max": 800,
    "back": 20,
    "lat_base": 8.0,
    "lat_slope": 0.1,
    "max_angle": 1.2,
    "emb_max": 1.6,  # refuse links between clearly different curves (training pushes means 3.0 apart)
    "w_emb": 20.0,
    "w_angle": 10.0,
    "w_lat": 0.5,
    "w_gap": 0.02,
    "join_dist": 25.0,
    "min_track": 120,
    "max_curves": 300,
}


def _env_params():
    return json.loads(os.environ.get("ROGII_LINK_PARAMS") or "{}")


def _params(params=None):
    """DEFAULTS updated by params (a dict) or, when params is None, by ROGII_LINK_PARAMS."""
    out = dict(DEFAULTS)
    out.update(_env_params() if params is None else params)
    return out


GROUP_DEFAULTS = {
    "touch_emb": 1.5,  # touching chains with tags closer than this are the same curve
    "end_span": 12,
    "gap_max": 1500,  # organizer's linking between groups
    "col_max": 110.0,
    "link_emb": 2.5,  # refuse gap links between clearly different tags
    "w_emb": 5.0,
    "join_dist": 25.0,
    "min_track": 100,
    "max_curves": 300,
}


def curves_from_mask(mask, image, features, params=None):
    """params (a dict) replaces ROGII_LINK_PARAMS; None reads the environment variable as before."""
    mode = (_env_params() if params is None else params).get("mode", "group")
    if mode == "group":
        return group_curves(mask, image, features, params)
    return chain_curves(mask, image, features, params)


def _features_at(ys, xs, W, features):
    flat = ys.astype(np.int64) * W + xs
    pos = np.clip(np.searchsorted(features["idx"], flat), 0, max(len(features["idx"]) - 1, 0))
    found = features["idx"][pos] == flat if len(features["idx"]) else np.zeros(len(flat), bool)
    E = features["emb"].shape[1]
    emb = np.zeros((len(flat), E), np.float32)
    emb[found] = features["emb"][pos[found]]
    return emb


def group_curves(mask, image, features, params=None):
    """Chains that touch at a junction and carry similar tags form one curve; groups are then linked across gaps
    with the organizer's rule (similar x and colour further down) plus a tag check."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    p = dict(GROUP_DEFAULTS)
    p.update({k: v for k, v in (_env_params() if params is None else params).items() if k != "mode"})
    H, W = mask.shape
    ys, xs, a, b = _skeleton_graph(mask)
    n = len(ys)
    if n < 20:
        return []
    deg = np.bincount(a, minlength=n) + np.bincount(b, minlength=n)
    emb = _features_at(ys, xs, W, features)
    chains = _ordered_chains(n, a, b, deg)
    m = len(chains)
    chain_of = np.full(n, -1)
    for k, c in enumerate(chains):
        chain_of[c] = k
    junction = deg >= 3
    # junction clusters: connected groups of junction pixels
    jj = junction[a] & junction[b]
    _, jlabel = connected_components(coo_matrix((np.ones(jj.sum(), np.int8), (a[jj], b[jj])), shape=(n, n)),
                                     directed=False)
    # chain <-> junction incidence (an edge between a chain pixel and a junction pixel)
    inc = []
    for u, v in ((a, b), (b, a)):
        e = (chain_of[u] >= 0) & junction[v]
        inc.append(np.column_stack([chain_of[u[e]], jlabel[v[e]], u[e]]))
    inc = np.unique(np.concatenate(inc), axis=0) if inc else np.zeros((0, 3), int)

    span = p["end_span"]
    # tag of a chain at the end that touches the junction: mean over the span pixels nearest that end
    pos_in_chain = np.zeros(n, int)
    for c in chains:
        pos_in_chain[c] = np.arange(len(c))

    def end_tag(k, pixel):
        c = chains[k]
        i = pos_in_chain[pixel]
        sl = c[:span] if i < len(c) / 2 else c[-span:]
        return emb[sl].mean(0)

    root = list(range(m))

    def find(x):
        while root[x] != x:
            root[x] = root[root[x]]
            x = root[x]
        return x

    order = np.argsort(inc[:, 1], kind="stable")
    inc = inc[order]
    bounds = np.flatnonzero(np.diff(inc[:, 1])) + 1 if len(inc) else []
    for grp in np.split(inc, bounds) if len(inc) else []:
        ks = grp[:, 0]
        if len(ks) < 2:
            continue
        tags = np.array([end_tag(k, px) for k, px in zip(ks, grp[:, 2])])
        dist = np.linalg.norm(tags[:, None] - tags[None, :], axis=2)
        for i in range(len(ks)):
            for j in range(i + 1, len(ks)):
                if dist[i, j] < p["touch_emb"]:
                    ri, rj = find(int(ks[i])), find(int(ks[j]))
                    if ri != rj:
                        root[ri] = rj

    groups = {}
    for k in range(m):
        groups.setdefault(find(k), []).append(k)
    glist = list(groups.values())
    G = len(glist)
    # group features: top and bottom points, tags there, colour, size
    top = np.zeros((G, 2))
    bot = np.zeros((G, 2))
    etop = np.zeros((G, emb.shape[1]))
    ebot = np.zeros((G, emb.shape[1]))
    colour = np.zeros((G, 3))
    size = np.zeros(G, int)
    for g, ks in enumerate(glist):
        pix = np.concatenate([chains[k] for k in ks])
        it, ib = pix[np.argmin(ys[pix])], pix[np.argmax(ys[pix])]
        top[g] = xs[it], ys[it]
        bot[g] = xs[ib], ys[ib]
        near_t = pix[ys[pix] <= ys[it] + span]
        near_b = pix[ys[pix] >= ys[ib] - span]
        etop[g] = emb[near_t].mean(0)
        ebot[g] = emb[near_b].mean(0)
        colour[g] = image[ys[pix], xs[pix]].astype(float).mean(0)
        size[g] = len(pix)

    # organizer's link: end of a group -> start of another one below (similar x, similar colour), plus tags
    nxt, prv = [-1] * G, [-1] * G
    groot = list(range(G))

    def gfind(x):
        while groot[x] != x:
            groot[x] = groot[groot[x]]
            x = groot[x]
        return x

    if G > 1:
        by_top = np.argsort(top[:, 1])
        tys = top[by_top, 1]
        cand = []
        for i in range(G):
            js = by_top[np.searchsorted(tys, bot[i, 1] - 15):np.searchsorted(tys, bot[i, 1] + p["gap_max"], side="right")]
            js = js[js != i]
            if len(js) == 0:
                continue
            gap = np.maximum(top[js, 1] - bot[i, 1], 0)
            dx = np.abs(top[js, 0] - bot[i, 0])
            cd = np.linalg.norm(colour[js] - colour[i], axis=1)
            ed = np.linalg.norm(etop[js] - ebot[i], axis=1)
            ok = (dx <= 12 + 0.06 * gap) & (cd <= p["col_max"]) & (ed <= p["link_emb"])
            cand += [(d + 0.05 * g_ + 0.3 * c + p["w_emb"] * e, i, int(j))
                     for j, g_, d, c, e in zip(js[ok], gap[ok], dx[ok], cd[ok], ed[ok])]
        cand.sort()
        for _, i, j in cand:
            if nxt[i] >= 0 or prv[j] >= 0:
                continue
            ri, rj = gfind(i), gfind(j)
            if ri == rj:
                continue
            groot[ri] = rj
            nxt[i], prv[j] = j, i

    curves = []
    for s in range(G):
        if prv[s] >= 0:
            continue
        seq, total, cur = [], 0, s
        while cur >= 0:
            seq.append(cur)
            total += size[cur]
            cur = nxt[cur]
        if total < p["min_track"]:
            continue
        out, last = [], None
        for g in seq:
            ks = sorted(glist[g], key=lambda k: ys[chains[k]].min())
            for k in ks:
                c = chains[k]
                if len(c) < 2:
                    continue
                xy = np.column_stack([xs[c], ys[c]]).astype(float)
                if xy[-1, 1] < xy[0, 1]:
                    xy = xy[::-1]
                poly = np.rint(approximate_polygon(xy, 1.0)).astype(int)
                if last is not None and np.hypot(*(poly[0] - last)) > p["join_dist"]:
                    out.append(None)
                out += poly.tolist()
                last = poly[-1]
        if out:
            curves.append((total, out))
    curves.sort(key=lambda t: -t[0])
    return [c for _, c in curves[:p["max_curves"]]]


def chain_curves(mask, image, features, params=None):
    p = _params(params)
    H, W = mask.shape
    ys, xs, a, b = _skeleton_graph(mask)
    n = len(ys)
    if n < 20:
        return []
    deg = np.bincount(a, minlength=n) + np.bincount(b, minlength=n)
    chains = [c for c in _ordered_chains(n, a, b, deg) if len(c) >= p["min_chain"]]
    if not chains:
        return []

    # per skeleton pixel: tag and direction from the sparse feature table
    flat = ys.astype(np.int64) * W + xs
    pos = np.searchsorted(features["idx"], flat)
    pos = np.clip(pos, 0, len(features["idx"]) - 1)
    found = features["idx"][pos] == flat
    E = features["emb"].shape[1]
    emb = np.zeros((n, E), np.float32)
    emb[found] = features["emb"][pos[found]]
    dvec = np.zeros((n, 2), np.float32)
    dvec[found] = features["dir"][pos[found]]

    span = p["end_span"]
    m = len(chains)
    top = np.zeros((m, 2))
    bot = np.zeros((m, 2))
    dtop = np.zeros((m, 2))
    dbot = np.zeros((m, 2))
    etop = np.zeros((m, E))
    ebot = np.zeros((m, E))
    size = np.zeros(m, int)
    pts = []
    for k, c in enumerate(chains):
        if ys[c[-1]] < ys[c[0]]:
            c = c[::-1]
        xy = np.column_stack([xs[c], ys[c]]).astype(float)
        s = min(span, len(c))
        top[k], bot[k] = xy[0], xy[-1]
        etop[k] = emb[c[:s]].mean(0)
        ebot[k] = emb[c[-s:]].mean(0)
        # direction: model's field (sign-free) turned into a downward unit vector, falling back on geometry
        for end, sl, sign in (("top", slice(0, s), -1.0), ("bot", slice(len(c) - s, len(c)), 1.0)):
            cs = dvec[c[sl]].mean(0)
            if np.hypot(*cs) > 0.3:
                ang = 0.5 * np.arctan2(cs[1], cs[0])
                v = np.array([np.cos(ang), np.sin(ang)])
            else:
                v = xy[min(s, len(xy) - 1)] - xy[0] if end == "top" else xy[-1] - xy[max(len(xy) - 1 - s, 0)]
                v = v / max(np.hypot(*v), 1e-6) * (-1 if end == "top" else 1)
            if v[1] * sign < 0 or (v[1] == 0 and end == "top"):
                v = -v  # point outwards: up at the top end, down at the bottom end
            if end == "top":
                dtop[k] = v
            else:
                dbot[k] = v
        size[k] = len(c)
        pts.append(xy)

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
        lateral = np.abs(delta[:, 0] * dbot[i, 1] - delta[:, 1] * dbot[i, 0])
        lateral = np.where(dist < 5, 0.0, lateral)
        angle = np.arccos(np.clip(-(dtop[js] @ dbot[i]), -1.0, 1.0))
        edist = np.linalg.norm(etop[js] - ebot[i], axis=1)
        ok = ((edist <= p["emb_max"])
              & (lateral <= p["lat_base"] + p["lat_slope"] * gap)
              & ((angle <= p["max_angle"]) | (dist < 5)))
        cost = p["w_emb"] * edist + p["w_angle"] * angle + p["w_lat"] * lateral + p["w_gap"] * gap
        for j, c_, d_ in zip(js[ok], cost[ok], dist[ok]):
            cand.append((float(c_), i, int(j), float(d_)))
    cand.sort()

    root = list(range(m))

    def find(x):
        while root[x] != x:
            root[x] = root[root[x]]
            x = root[x]
        return x

    nxt, prv, link_dist = [-1] * m, [-1] * m, {}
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
