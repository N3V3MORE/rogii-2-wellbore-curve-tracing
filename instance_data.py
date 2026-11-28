"""Training crops that say which curve every pixel belongs to and which way it runs.

The masks only say "curve or not". The curves CSV lists every annotated curve separately, so we redraw the
polylines (3 px wide, which reproduces the official masks) into three arrays per crop:
  image  C x C x 3 uint8
  inst   C x C uint8   0 = background, 1..253 = curve number inside the crop, 255 = two or more curves overlap
  angle  C x C uint8   direction of the curve, 0..179 degrees (lines have no sign), 255 = none or overlap
Crops are centred near curve points; crops that contain a crossing are kept more often, because separating
touching curves is what the model has to learn.
"""

import json
import time
import zlib
from pathlib import Path

import numpy as np

C = 256
WIDTH = 3  # the official masks are the polylines drawn 3 px wide
OVERLAP = 255
NO_ANGLE = 255


def parse_curves(cell):
    """List of curves; each curve is a list of parts; each part an (n, 2) float array of x, y."""
    out = []
    for curve in json.loads(cell):
        parts, part = [], []
        for p in curve + [None]:
            if p is None:
                if len(part) >= 2:
                    parts.append(np.asarray(part, float))
                part = []
            else:
                part.append(p)
        if parts:
            out.append(parts)
    return out


def render_crop(curves, y0, x0, size=C):
    """inst and angle arrays for the crop whose top-left corner is (x0, y0)."""
    from PIL import Image, ImageDraw

    inst = np.zeros((size, size), np.uint8)
    angle = np.full((size, size), NO_ANGLE, np.uint8)
    count = np.zeros((size, size), np.uint8)
    pad = 8
    k = 0
    for parts in curves:
        canvas = Image.new("L", (size, size), 0)
        draw_inst = ImageDraw.Draw(canvas)
        angle_img = Image.new("L", (size, size), NO_ANGLE)
        draw_angle = ImageDraw.Draw(angle_img)
        touched = False
        for part in parts:
            # every segment whose row span overlaps the crop (a long straight segment may cross the crop with
            # both of its end points far outside it)
            ya, yb = part[:-1, 1], part[1:, 1]
            crosses = (np.maximum(ya, yb) >= y0 - pad) & (np.minimum(ya, yb) <= y0 + size + pad)
            if not crosses.any():
                continue
            idx = np.flatnonzero(crosses)
            lo, hi = idx[0], idx[-1] + 2
            seg = part[lo:hi] - [x0, y0]
            if len(seg) < 2:
                continue
            touched = True
            draw_inst.line([tuple(q) for q in seg], fill=1, width=WIDTH, joint="curve")
            d = np.diff(seg, axis=0)
            deg = (np.degrees(np.arctan2(d[:, 1], d[:, 0])) % 180).round().astype(int) % 180
            for (a, b), g in zip(zip(seg[:-1], seg[1:]), deg):
                draw_angle.line([tuple(a), tuple(b)], fill=int(g), width=WIDTH)
        if not touched:
            continue
        here = np.asarray(canvas) > 0
        if not here.any():
            continue
        k += 1
        count[here] += 1
        inst[here] = min(k, 253)
        a_here = np.asarray(angle_img)
        angle[here] = a_here[here]
    overlap = count >= 2
    inst[overlap] = OVERLAP
    angle[overlap] = NO_ANGLE
    return inst, angle


def crops_of_well(job):
    """Crops for one well: (images, inst, angle)."""
    image_path, curves_cell, crops, positive, seed = job
    from PIL import Image

    Image.MAX_IMAGE_PIXELS = None
    well = Path(image_path).stem
    rng = np.random.default_rng(zlib.crc32(well.encode()) + seed)
    empty = (np.zeros((0, C, C, 3), np.uint8), np.zeros((0, C, C), np.uint8), np.zeros((0, C, C), np.uint8))
    try:
        X = np.asarray(Image.open(image_path).convert("RGB"))
        curves = parse_curves(curves_cell)
    except Exception as error:
        print(f"skip {well}: {error}", flush=True)
        return empty
    if not curves:
        return empty
    H, W = X.shape[:2]
    points = np.concatenate([p for parts in curves for p in parts])
    lo, hi = int(points[:, 1].min()), int(points[:, 1].max())
    xs_, ins_, ang_ = [], [], []
    tries = 0
    while len(xs_) < crops and tries < crops * 6:
        tries += 1
        positive_crop = len(xs_) < positive
        if positive_crop:
            cy, cx = points[rng.integers(len(points))][::-1]
            y0 = int(cy) - int(rng.integers(32, C - 32))
            x0 = int(cx) - int(rng.integers(32, C - 32))
        else:
            y0 = int(rng.integers(lo, max(lo + 1, hi - C)))
            x0 = int(rng.integers(0, max(1, W - C + 1)))
        y0 = max(0, min(y0, H - C)) if H >= C else 0
        x0 = max(0, min(x0, W - C)) if W >= C else 0
        inst, angle = render_crop(curves, y0, x0)
        crossing = (inst == OVERLAP).any()
        if positive_crop and not crossing and rng.random() < 0.4 and tries < crops * 4:
            continue  # keep crossings more often
        img = np.full((C, C, 3), 255, np.uint8)
        h, w = min(C, H - y0), min(C, W - x0)
        img[:h, :w] = X[y0:y0 + h, x0:x0 + w]
        inst[h:, :] = 0
        inst[:, w:] = 0
        angle[h:, :] = NO_ANGLE
        angle[:, w:] = NO_ANGLE
        xs_.append(img)
        ins_.append(inst)
        ang_.append(angle)
    if not xs_:
        return empty
    return np.stack(xs_), np.stack(ins_), np.stack(ang_)


def _cut_into(job):
    """Worker: cut one well's crops and write them straight into the batch's memory-mapped files.
    Returns (slot, number written, crossings). Nothing large travels back to the main process."""
    slot, paths, well_job = job
    X, I, A = crops_of_well(well_job)
    crops = well_job[2]
    n = len(X)
    if n:
        for path, array in zip(paths, (X, I, A)):
            out = np.load(path, mmap_mode="r+")
            out[slot * crops: slot * crops + n] = array
            out.flush()
            del out
    return slot, n, int((I == OVERLAP).reshape(n, -1).any(1).sum()) if n else 0


def cut_batch(batch, data_dir, cache_dir, crops, positive, workers, seed=0):
    """Cut (or load cached, memory-mapped) instance crops for one batch.

    Every well owns `crops` slots in preallocated .npy files; workers write their crops in place, so the main
    process never receives or concatenates gigabytes of arrays (that made big batches take 20 minutes)."""
    import multiprocessing as mp

    import pandas as pd

    tag = f"inst_{batch}_c{crops}_p{positive}_s{seed}"
    paths = [cache_dir / f"{tag}_{k}.npy" for k in ("x", "i", "a")]
    if all(p.is_file() for p in paths):
        return tuple(np.load(p, mmap_mode="r") for p in paths)
    labels = pd.read_csv(data_dir / f"train_curves_{batch}.csv", usecols=["id", "curves"], dtype=str)
    image_dir = data_dir / f"train_images_{batch}"
    wells = [(w, cell) for w, cell in zip(labels["id"], labels["curves"]) if (image_dir / f"{w}.tif").is_file()]
    started = time.time()
    tmp = [p.with_name(p.stem + ".tmp.npy") for p in paths]
    slots = len(wells) * crops
    shapes = ((slots, C, C, 3), (slots, C, C), (slots, C, C))
    for path, shape in zip(tmp, shapes):
        np.lib.format.open_memmap(path, mode="w+", dtype=np.uint8, shape=shape).flush()
    jobs = [(k, [str(p) for p in tmp], (str(image_dir / f"{w}.tif"), cell, crops, positive, seed))
            for k, (w, cell) in enumerate(wells)]
    with mp.get_context("spawn").Pool(workers) as pool:
        results = pool.map(_cut_into, jobs, chunksize=1)
    counts = np.zeros(len(wells), int)
    crossings = 0
    for slot, n, c in results:
        counts[slot] = n
        crossings += c
    keep = np.concatenate([np.arange(k * crops, k * crops + n) for k, n in enumerate(counts) if n]) \
        if counts.sum() else np.zeros(0, int)
    if len(keep) == slots:  # every well filled all its slots: the files are already final
        for t, p in zip(tmp, paths):
            t.replace(p)
    else:  # a few wells gave fewer crops: copy the filled slots into compact files
        for t, p, shape in zip(tmp, paths, shapes):
            src = np.load(t, mmap_mode="r")
            dst_tmp = p.with_name(p.stem + ".compact.npy")
            dst = np.lib.format.open_memmap(dst_tmp, mode="w+", dtype=np.uint8, shape=(len(keep),) + shape[1:])
            for s in range(0, len(keep), 4096):
                dst[s:s + 4096] = src[keep[s:s + 4096]]
            dst.flush()
            del dst, src
            dst_tmp.replace(p)
            t.unlink()
    total = int(counts.sum())
    print(f"{batch}: {total:,} crops from {len(wells)} wells in {time.time() - started:.0f}s "
          f"({crossings / max(total, 1):.0%} with a crossing)", flush=True)
    return tuple(np.load(p, mmap_mode="r") for p in paths)
