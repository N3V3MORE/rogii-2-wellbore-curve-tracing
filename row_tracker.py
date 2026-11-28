"""Down-the-page tracker: follow every curve from top to bottom, one row at a time.

Annotated curves never go up, so the image can be read row by row and each curve is one path through the rows.
In each row the curve mask (probability >= 0.15) splits into horizontal runs. Active tracks predict where they will
be in the next row and claim runs by solving one assignment problem per row:

  cost = sideways distance to the run + tag distance (only on clean runs) + direction disagreement + low ink
  every run offers `capacity` slots (how many curves it is wide enough to hold) and one extra, costly, shared slot,
  so two curves running side by side can both pass through the same pixels without one of them breaking
  every track can also miss a row (dashed and dotted lines, small gaps)

Tracks keep a slowly updated tag (from the model's per-pixel curve embedding) and only update it on clean rows,
so after two curves share pixels the tags from before decide who continues where. Wide runs are sideways swings:
the track enters at the end nearer its previous position and leaves at the other. Unclaimed runs start tentative
tracks; tracks that miss too many rows end. Finally, the end of one track is joined to the start of another below
when position, gap and tags agree (as in the group linker).

The output is the same as the other linkers (a list of polylines, None marks a gap) and is meant to be one more
source in the candidate pool; the learned filter picks the best pieces per window.

Tune with ROGII_LINK_PARAMS (JSON) overriding DEFAULTS.
"""

import json
import os

import numpy as np
from scipy.optimize import linear_sum_assignment
from skimage.measure import approximate_polygon

INK = 38
BIG = 1e6
DEFAULTS = {
    "stride": 2,  # rows between assignment steps
    "gate": 6.0,  # sideways reach of a track per step, plus its speed
    "w_dist": 1.0,
    "w_tag": 6.0,
    "w_dir": 3.0,
    "w_prob": 2.0,
    "share_cost": 6.0,  # extra cost to squeeze one more curve into a run than its width suggests
    "miss_cost": 9.0,
    "max_miss": 60,  # rows a track may coast without ink before it ends
    "confirm": 10,  # observed steps before a new track counts
    "births_per_row": 5,
    "young_cost": 3.0,  # extra cost for tracks not yet confirmed
    "tag_rate": 0.1,
    "dup_rows": 200,  # two tracks sharing every run this long with close tags: drop the younger one
    "dup_tag": 1.0,
    "join_gap": 600,  # end-to-start joining of tracks
    "join_tag": 1.5,
    "join_dist": 25.0,  # gaps shorter than this are drawn without a null
    "min_len": 100,
    "max_curves": 300,
}


def _params():
    p = dict(DEFAULTS)
    p.update({k: v for k, v in json.loads(os.environ.get("ROGII_LINK_PARAMS") or "{}").items() if k != "mode"})
    return p


class Track:
    __slots__ = ("x", "vx", "tag", "tag_n", "dc", "ds", "miss", "pts", "seen", "born", "share_run", "alive",
                 "prev_run", "end_tag", "start_tag")

    def __init__(self, x, y, tag, dc, ds):
        self.x, self.vx = float(x), 0.0
        self.tag = tag.copy() if tag is not None else None
        self.tag_n = 1 if tag is not None else 0
        self.start_tag = self.tag.copy() if self.tag is not None else None
        self.end_tag = self.start_tag
        self.dc, self.ds = dc, ds
        self.miss = 0
        self.pts = [(float(x), float(y))]
        self.seen = 1
        self.born = y
        self.share_run = 0
        self.alive = True
        self.prev_run = None


def _row_runs(mask_row):
    padded = np.concatenate([[0], mask_row.view(np.int8), [0]])
    edges = np.flatnonzero(np.diff(padded))
    return edges[::2], edges[1::2]  # start, end (exclusive)


def curves_from_mask(mask, image, features):
    p = _params()
    H, W = mask.shape
    idx, emb_all, dir_all = features["idx"], features["emb"], features["dir"]
    prob = features.get("_prob")  # uint8 probability map (run_inst passes it in); None -> assume confident ink
    E = emb_all.shape[1]
    stride = int(p["stride"])

    # width of a single line seen in a row, from runs whose direction is near vertical
    sample_w = []
    for y in range(0, H, max(stride * 25, 1)):
        s, e = _row_runs(mask[y])
        sample_w += list(e - s)
    w_ref = float(np.median(sample_w)) if sample_w else 6.0
    w_ref = min(max(w_ref, 3.0), 12.0)

    tracks, finished = [], []
    debug = {"no_run_in_reach": 0, "taken_by_other": 0, "too_costly": 0, "costs": []} \
        if os.environ.get("ROGII_TRACK_DEBUG") else None
    for y in range(0, H, stride):
        s, e = _row_runs(mask[y])
        nR = len(s)
        # features of this row's cached pixels
        lo, hi = np.searchsorted(idx, [y * W, (y + 1) * W])
        rx = idx[lo:hi] - y * W
        remb, rdir = emb_all[lo:hi], dir_all[lo:hi]
        tag_r = np.full((nR, E), np.nan, np.float32)
        dc_r = np.zeros(nR)
        ds_r = np.zeros(nR)
        has_dir = np.zeros(nR, bool)
        prob_r = np.zeros(nR)
        cap = np.ones(nR, int)
        for r in range(nR):
            j0, j1 = np.searchsorted(rx, [s[r], e[r]])
            if j1 > j0:
                tag_r[r] = remb[j0:j1].mean(0)
                d = rdir[j0:j1].mean(0)
                n = np.hypot(d[0], d[1])
                if n > 0.3:
                    dc_r[r], ds_r[r] = d[0] / n, d[1] / n
                    has_dir[r] = True
            prob_r[r] = prob[y, s[r]:e[r]].mean() / 255.0 if prob is not None else 0.8
            if has_dir[r]:
                sin_a = np.sqrt(max(0.0, (1 - dc_r[r]) / 2))  # |sin| of the angle from horizontal
                if sin_a > 0.3:
                    cap[r] = int(np.clip(round((e[r] - s[r]) / (w_ref / sin_a)), 1, 3))
        width = e - s
        near_horizontal = has_dir & (np.sqrt(np.clip((1 - dc_r) / 2, 0, 1)) <= 0.3)
        swing = near_horizontal | (width > 4 * w_ref)

        live = [t for t in tracks if t.alive]
        nT = len(live)
        claims = [[] for _ in range(nR)]
        if nT and nR:
            xh = np.array([t.x + t.vx * stride for t in live])
            gate = p["gate"] + 2 * np.abs([t.vx * stride for t in live]) + 0.5 * np.array([t.miss for t in live])
            # sideways distance from the predicted x to each run interval
            d = np.maximum(0, np.maximum(s[None, :] - xh[:, None], xh[:, None] - (e[None, :] - 1)))
            ok = d <= gate[:, None]
            for i, t in enumerate(live):  # runs touching the track's previous run are reachable (swings)
                if t.prev_run is not None and t.miss == 0:
                    a0, a1 = t.prev_run
                    ok[i] |= (s <= a1 + 1) & (e - 1 >= a0 - 1)
            cost = p["w_dist"] * d + p["w_prob"] * (1 - prob_r)[None, :]
            # young tracks pay extra, so a track that has followed a line for a while wins ties for it
            young = np.array([t.seen < p["confirm"] for t in live])
            cost += np.where(young, p["young_cost"], 0.0)[:, None]
            for i, t in enumerate(live):
                if t.tag is not None and t.tag_n >= 3:
                    td = np.linalg.norm(tag_r - t.tag, axis=1)
                    td = np.where(np.isnan(td) | (cap > 1), 0.0, td)
                    cost[i] += p["w_tag"] * td
                if has_dir.any():
                    agree = (dc_r * t.dc + ds_r * t.ds)  # cos of twice the angle difference
                    cost[i] += np.where(has_dir, p["w_dir"] * (1 - agree) / 2, 0.0)
            cost = np.where(ok, cost, BIG)
            # slots: cap normal slots + 1 shared slot per run, then one miss column per track
            slot_run = np.concatenate([np.repeat(np.arange(nR), cap), np.arange(nR)])
            slot_extra = np.concatenate([np.zeros(cap.sum()), np.full(nR, p["share_cost"])])
            full = cost[:, slot_run] + slot_extra[None, :]
            miss = np.full((nT, nT), BIG)
            np.fill_diagonal(miss, p["miss_cost"])
            rows, cols = linear_sum_assignment(np.hstack([full, miss]))
            for i, c in zip(rows, cols):
                if c < len(slot_run) and full[i, c] < BIG / 2:
                    claims[slot_run[c]].append(i)

        claimed_track = set()
        for r in range(nR):
            who = claims[r]
            shared = len(who) > 1
            for i in who:
                t = live[i]
                claimed_track.add(i)
                x_prev = t.x
                xh_i = t.x + t.vx * stride
                if swing[r] and not shared:
                    # sideways swing: enter at the end nearer the previous position, leave at the other
                    near, far = (s[r], e[r] - 1) if abs(s[r] - x_prev) <= abs(e[r] - 1 - x_prev) else (e[r] - 1, s[r])
                    t.pts.append((float(near), float(y)))
                    t.pts.append((float(far), float(y)))
                    x_new = float(far)
                elif shared or cap[r] > 1:
                    x_new = float(np.clip(xh_i, s[r], e[r] - 1))
                    t.pts.append((x_new, float(y)))
                else:
                    x_new = (s[r] + e[r] - 1) / 2.0
                    t.pts.append((x_new, float(y)))
                t.vx = float(np.clip(0.7 * t.vx + 0.3 * (x_new - x_prev) / stride, -30, 30))
                t.x = x_new
                t.miss = 0
                t.seen += 1
                t.prev_run = (s[r], e[r] - 1)
                clean = not shared and cap[r] == 1 and not swing[r] and not np.isnan(tag_r[r, 0])
                if clean:
                    if t.tag is None:
                        t.tag, t.tag_n = tag_r[r].copy(), 1
                        t.start_tag = t.tag.copy()
                    else:
                        t.tag = (1 - p["tag_rate"]) * t.tag + p["tag_rate"] * tag_r[r]
                        t.tag_n += 1
                    t.end_tag = tag_r[r].copy()
                if has_dir[r] and not shared:
                    t.dc, t.ds = 0.8 * t.dc + 0.2 * dc_r[r], 0.8 * t.ds + 0.2 * ds_r[r]
                    n = np.hypot(t.dc, t.ds) or 1.0
                    t.dc, t.ds = t.dc / n, t.ds / n
                t.share_run = t.share_run + stride if shared else 0
        for i, t in enumerate(live):
            if i not in claimed_track:
                if debug is not None and t.miss == 0 and t.seen >= p["confirm"]:
                    # why does an established track lose its line? record what was within reach
                    if not (nT and nR) or not ok[i].any():
                        debug["no_run_in_reach"] += 1
                    elif any(claims[r] for r in np.flatnonzero(ok[i])):
                        debug["taken_by_other"] += 1
                    else:
                        debug["too_costly"] += 1
                        debug["costs"].append(float(cost[i][ok[i]].min()))
                t.miss += stride
                t.x += t.vx * stride
                t.vx *= 0.9
                t.prev_run = None
                if t.miss > p["max_miss"] or t.x < -20 or t.x > W + 20:
                    t.alive = False
        # duplicates: two tracks glued to the same runs for long, with close tags -> keep the older one
        for r in range(nR):
            who = claims[r]
            if len(who) > 1:
                ts = sorted((live[i] for i in who), key=lambda t: t.born)
                for t in ts[1:]:
                    if t.share_run >= p["dup_rows"] and ts[0].tag is not None and t.tag is not None \
                            and np.linalg.norm(ts[0].tag - t.tag) < p["dup_tag"]:
                        t.alive = False
        # births only on runs no live track could reach (strongest ink first): new tracks must not compete with
        # tracks that are following a line
        reachable = ok.any(axis=0) if (nT and nR) else np.zeros(nR, bool)
        free = [r for r in range(nR) if not claims[r] and not reachable[r]]
        free.sort(key=lambda r: -prob_r[r])
        for r in free[: int(p["births_per_row"])]:
            x0 = (s[r] + e[r] - 1) / 2.0
            tracks.append(Track(x0, y, None if np.isnan(tag_r[r, 0]) else tag_r[r], dc_r[r] if has_dir[r] else 0.0,
                                ds_r[r] if has_dir[r] else 1.0))
            tracks[-1].prev_run = (s[r], e[r] - 1)
        # retire dead tracks to keep the active list short
        if y % 200 == 0:
            finished += [t for t in tracks if not t.alive]
            tracks = [t for t in tracks if t.alive]
    finished += tracks
    done = [t for t in finished if t.seen >= p["confirm"]]
    if os.environ.get("ROGII_TRACK_DEBUG"):
        import sys

        spans = np.array([t.pts[-1][1] - t.pts[0][1] for t in done]) if done else np.zeros(1)
        print(f"[tracker] births {len(finished)}, confirmed {len(done)}, rows spanned median {np.median(spans):.0f} "
              f"p90 {np.percentile(spans, 90):.0f}, w_ref {w_ref:.1f}", file=sys.stderr)
        c = debug["costs"]
        print(f"[tracker] established tracks losing their line: no ink in reach {debug['no_run_in_reach']}, "
              f"taken by another track {debug['taken_by_other']}, too costly {debug['too_costly']} "
              f"(median cost {np.median(c) if c else 0:.1f})", file=sys.stderr)

    # join the end of one track to the start of another below (gap, position and tags agree)
    def ends(t):
        return np.array(t.pts[0]), np.array(t.pts[-1])

    n = len(done)
    first = np.array([ends(t)[0] for t in done]) if n else np.zeros((0, 2))
    last = np.array([ends(t)[1] for t in done]) if n else np.zeros((0, 2))
    order = np.argsort(first[:, 1]) if n else np.zeros(0, int)
    fy = first[order, 1] if n else np.zeros(0)
    cand = []
    for i in range(n):
        lo_, hi_ = np.searchsorted(fy, [last[i, 1] - 5, last[i, 1] + p["join_gap"]])
        for j in order[lo_:hi_]:
            if j == i:
                continue
            gap = max(first[j, 1] - last[i, 1], 0.0)
            dx = abs(first[j, 0] - last[i, 0])
            if dx > 12 + 0.06 * gap:
                continue
            ti, tj = done[i].end_tag, done[j].start_tag
            if ti is not None and tj is not None:
                tdist = float(np.linalg.norm(ti - tj))
                if tdist > p["join_tag"]:
                    continue
            else:
                tdist = p["join_tag"]
            cand.append((dx + 0.05 * gap + 5 * tdist, i, int(j)))
    cand.sort()
    nxt, prv = [-1] * n, [-1] * n
    root = list(range(n))

    def find(a):
        while root[a] != a:
            root[a] = root[root[a]]
            a = root[a]
        return a

    for _, i, j in cand:
        if nxt[i] >= 0 or prv[j] >= 0 or find(i) == find(j):
            continue
        root[find(i)] = find(j)
        nxt[i], prv[j] = j, i

    curves = []
    for s0 in range(n):
        if prv[s0] >= 0:
            continue
        out, total, cur, last_pt = [], 0.0, s0, None
        while cur >= 0:
            pts = np.array(done[cur].pts)
            # drop points that would go back up (can happen right after a swing)
            keep = np.concatenate([[True], np.diff(pts[:, 1]) >= 0])
            pts = pts[keep]
            if len(pts) >= 2:
                poly = np.rint(approximate_polygon(pts, 1.0)).astype(int)
                if last_pt is not None and np.hypot(*(poly[0] - last_pt)) > p["join_dist"]:
                    out.append(None)
                out += poly.tolist()
                last_pt = poly[-1]
                total += float(np.hypot(*np.diff(pts, axis=0).T).sum())
            cur = nxt[cur]
        if total >= p["min_len"] and len([q for q in out if q is not None]) >= 2:
            curves.append((total, out))
    curves.sort(key=lambda c: -c[0])
    return [c for _, c in curves[: int(p["max_curves"])]]
