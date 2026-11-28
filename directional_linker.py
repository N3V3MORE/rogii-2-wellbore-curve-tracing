"""Trace distinct curves by reconnecting skeleton fragments at their tips."""

import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree
from skimage.measure import approximate_polygon
from skimage.morphology import skeletonize


def _skeleton_chains(mask):
    skeleton = skeletonize(mask)
    ys, xs = skeleton.nonzero()
    height, width = skeleton.shape
    keys = ys.astype(np.int64) * width + xs
    sources, destinations = [], []

    for dy, dx in ((0, 1), (1, -1), (1, 0), (1, 1)):
        within = (ys + dy < height) & (xs + dx >= 0) & (xs + dx < width)
        source = np.flatnonzero(within)
        y, x = ys[source], xs[source]
        adjacent = skeleton[y + dy, x + dx]
        if dy and dx:
            # Orthogonal steps already connect this corner. Do not add a triangle.
            adjacent &= ~(skeleton[y + dy, x] | skeleton[y, x + dx])
        source = source[adjacent]
        sources.append(source)
        destinations.append(np.searchsorted(keys, keys[source] + dy * width + dx))

    starts, ends = np.concatenate(sources), np.concatenate(destinations)
    degree = np.bincount(starts, minlength=len(keys)) + np.bincount(ends, minlength=len(keys))
    simple = (degree[starts] <= 2) & (degree[ends] <= 2)
    starts, ends = starts[simple], ends[simple]
    graph = csr_matrix(
        (
            np.ones(2 * len(starts), dtype=np.uint8),
            (np.r_[starts, ends], np.r_[ends, starts]),
        ),
        shape=(len(keys), len(keys)),
    )
    offsets = graph.indptr
    neighbors = graph.indices
    degree = np.diff(offsets)
    visited = np.zeros(len(keys), dtype=bool)

    def walk(first):
        path = []
        previous = -1
        current = first
        while not visited[current]:
            visited[current] = True
            path.append(current)
            offset = offsets[current]
            following = neighbors[offset]
            if following == previous:
                if degree[current] == 1:
                    break
                following = neighbors[offset + 1]
            previous, current = current, following
        return path

    chains = []
    for first in np.flatnonzero(degree == 1):
        if not visited[first]:
            path = walk(first)
            if len(path) >= 6:
                chains.append(np.column_stack((xs[path], ys[path])))
    # A closed loop has no tip. Keep it intact and exclude it from tip matching.
    for first in np.flatnonzero((degree == 2) & ~visited):
        if not visited[first]:
            path = walk(first)
            if len(path) >= 6:
                path.append(first)
                chains.append(np.column_stack((xs[path], ys[path])))
    return chains


def _tip_features(chains, image):
    tips = [tip for chain in chains for tip in (chain[:12], chain[:-13:-1])]
    points = np.array([tip[0] for tip in tips], dtype=float)
    direction = points - np.array([tip[-1] for tip in tips])
    lengths = np.linalg.norm(direction, axis=1)
    direction /= np.maximum(lengths[:, None], 1.0)
    # Sample a short stretch of nearby ink so a pale endpoint does not set its color.
    colors = []
    for tip in tips:
        rgb = image[tip[:, 1], tip[:, 0], :3].astype(float)
        darkest = np.argsort(rgb.mean(axis=1))[:4]
        colors.append(rgb[darkest].mean(axis=0))
    open_tip = np.repeat([not np.array_equal(chain[0], chain[-1]) for chain in chains], 2)
    return points, direction, np.array(colors), open_tip & (lengths > 0)


def _candidate_links(points, direction, colors, open_tip):
    # Wider reach down the log than across neighboring tracks.
    scaled = points / [1.0, 6.0]
    tree = cKDTree(scaled)
    for start in range(0, len(points), 4096):
        stop = min(start + 4096, len(points))
        _, nearby = tree.query(
            scaled[start:stop], k=min(24, len(points)), distance_upper_bound=80.0,
        )
        sources = np.broadcast_to(np.arange(start, stop)[:, None], nearby.shape)
        good = (nearby < len(points)) & (sources < nearby)
        sources, nearby = sources[good], nearby[good]
        good = (sources // 2 != nearby // 2) & open_tip[sources] & open_tip[nearby]
        sources, nearby = sources[good], nearby[good]
        delta = points[nearby] - points[sources]
        length = np.linalg.norm(delta, axis=1)
        unit = delta / np.maximum(length[:, None], 1.0)
        facing_source = np.einsum("ij,ij->i", direction[sources], unit)
        facing_target = -np.einsum("ij,ij->i", direction[nearby], unit)
        color_distance = np.linalg.norm(colors[sources] - colors[nearby], axis=1)
        close = length <= 18
        narrow = np.abs(delta[:, 0]) <= 13 + 0.12 * np.abs(delta[:, 1])
        good = (
            (length > 0)
            & (facing_source > np.where(close, 0.25, 0.05))
            & (facing_target > np.where(close, 0.25, 0.05))
            & (color_distance < np.where(close, 145, 110))
            & (close | narrow)
        )
        cost = (
            0.10 * length + 0.25 * np.abs(delta[:, 0]) + 0.075 * color_distance
            + 12.0 * (2 - facing_source - facing_target)
        )
        yield from zip(cost[good], sources[good], nearby[good])


def curves_from_mask(mask: np.ndarray, image: np.ndarray) -> list:
    """Return source-image polylines, using null to mark gaps in the source scan."""
    chains = _skeleton_chains(mask)
    if not chains:
        return []

    points, direction, colors, open_tip = _tip_features(chains, image)
    links = np.full(2 * len(chains), -1, dtype=int)
    roots = list(range(len(chains)))

    def root(chain):
        while roots[chain] != chain:
            roots[chain] = roots[roots[chain]]
            chain = roots[chain]
        return chain

    for _, start, end in sorted(_candidate_links(points, direction, colors, open_tip)):
        if links[start] >= 0 or links[end] >= 0:
            continue
        start_root, end_root = root(start // 2), root(end // 2)
        if start_root != end_root:
            links[start], links[end] = end, start
            roots[start_root] = end_root

    visited = set()
    tracks = []
    for first in np.flatnonzero(links < 0):
        tip = first
        fragments = []
        size = 0
        while tip >= 0 and tip // 2 not in visited:
            chain_index, side = divmod(tip, 2)
            visited.add(chain_index)
            chain = chains[chain_index]
            fragments.append(chain if side == 0 else chain[::-1])
            size += len(chain)
            tip = links[tip ^ 1]
        if size >= 65:
            tracks.append((size, fragments))

    curves = []
    for _, fragments in sorted(tracks, key=lambda track: -track[0])[:300]:
        curve = []
        for chain in fragments:
            if curve and np.linalg.norm(np.asarray(curve[-1]) - chain[0]) > 8:
                curve.append(None)
            simplified = approximate_polygon(chain, tolerance=1.0)
            curve.extend(simplified.tolist())
        curves.append(curve)
    return curves
