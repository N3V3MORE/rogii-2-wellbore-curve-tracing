"""Trace wells with the line-separating model (train_inst.py) and the tag-aware linker (inst_linker.py).

The GPU process predicts curve probability, tags and directions on 1024 px tiles, writes the probability map as a
PNG and the tags/directions of every pixel above the threshold to an .npz (sparse, so files stay small).
Worker processes link curves from those files. --reuse-prob skips the GPU for wells already cached, so linker
settings can be tuned quickly (ROGII_LINK_PARAMS).

Several linkers in one pass: --linkers SPEC.json (or --linkers-json '<json>') holds an ordered object
name -> linker params, e.g.
  {"group15": {"touch_emb": 1.5}, "group10": {"touch_emb": 1.0},
   "organizer": {"mode": "organizer"}, "solver": {"mode": "solver", "link_model": "models/link_solver_v2.pkl"}}
Modes: "group" (default), "chain", "solver", "organizer" (the notebook linker exactly as run_wells.py runs it).
Per well ONE task loads the scan, the probability map and the tags once, computes the skeleton once for all
skeleton-based linkers and runs every linker; the task starts as soon as that well's model output is saved. With
--output OUT.csv it writes OUT_<name>.csv (+ .params.json) for every name and OUT_pool.csv (the file
pool_candidates.py would write from them, in spec order). ROGII_LINK_PARAMS is not read in this mode.
"""

import os

# One BLAS thread per process, before numpy is imported anywhere (spawned workers import this file first): on a big
# machine every worker would otherwise start one thread per core and the pool thrashes.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse  # noqa: E402
import collections  # noqa: E402
import csv  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import multiprocessing  # noqa: E402
import re  # noqa: E402
import threading  # noqa: E402
import zipfile  # noqa: E402
from concurrent.futures import Future, ThreadPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402
from time import perf_counter  # noqa: E402

TILE, OVERLAP, THRESHOLD = 1024, 32, 0.15
MAX_CURVES = 300
# Wells that may be predicted but not yet saved at once (their arrays are ~0.3-1 GB each); the GPU loop waits at the bound.
MAX_UNSAVED = 8
GIB = 1024 ** 3
NOTEBOOK_NAME = "rogii-baseline-unet-2gpu-local.ipynb"
DEFAULT_BASELINE_DIR = Path(__file__).resolve().parent / "data" / "baseline"
MULTI_MODES = ("group", "chain", "solver", "organizer")
_W = {}


def _init_worker(baseline_dir=None):
    from PIL import Image

    Image.MAX_IMAGE_PIXELS = None
    import skimage.morphology  # noqa: F401  (load once per worker, not inside the first save)

    if baseline_dir:  # the organizer's linker, loaded once per worker process (CPU only, no CUDA)
        from trace_baseline import filter_short_curves, load_baseline

        namespace = load_baseline(Path(baseline_dir) / NOTEBOOK_NAME)
        real_skeletonize = namespace["skeletonize"]

        def skeletonize_primed(mask, *args, **kwargs):
            """curves_from_mask calls skeletonize(mask): return the skeleton primed for this exact mask object,
            and the real skimage function for any other call."""
            organizer = _W["organizer"]
            if not args and not kwargs and organizer.get("skeleton_mask") is mask:
                return organizer["skeleton_image"]
            return real_skeletonize(mask, *args, **kwargs)

        namespace["skeletonize"] = skeletonize_primed
        _W["organizer"] = {"curves_from_mask": namespace["curves_from_mask"], "filter_short_curves": filter_short_curves,
                           "threshold": int(namespace["THRESHOLD"] * 255),
                           "skeleton_mask": None, "skeleton_image": None}


def _curves_json(curves):
    return json.dumps([[None if q is None else [int(q[0]), int(q[1])] for q in c] for c in curves],
                      separators=(",", ":"))


def _load_well(scan, prob_path, feat_path):
    import numpy as np
    from PIL import Image

    with Image.open(scan) as source:
        image = np.asarray(source.convert("RGB"))
    with Image.open(prob_path) as source:
        prob = np.asarray(source)
    with np.load(feat_path) as f:
        idx, emb, direction = f["idx"], f["emb"], f["dir"]
        features = {"idx": idx, "emb": emb.astype(np.float32), "dir": direction.astype(np.float32) / 127.0}
    features["_prob"] = prob
    # the arrays exactly as stored, for the filter's piece_features (which reads the .npz itself)
    features["_raw"] = {"idx": idx, "emb": emb, "dir": direction}
    return image, prob, features


def _run_linker(params, mask, prob, image, features):
    """Curves of one linker spec (the mode picks the linker), cut to its own max_curves (default 300)."""
    mode = params.get("mode", "group")
    cap = int(params.get("max_curves", MAX_CURVES))
    if mode == "organizer":
        import run_wells

        org = _W["organizer"]
        organizer_mask = mask if org["threshold"] == int(THRESHOLD * 255) else prob >= org["threshold"]
        curves = org["curves_from_mask"](organizer_mask, image)
        curves = org["filter_short_curves"](curves, 0)
        if len(curves) > run_wells.MAX_CURVES:
            curves = sorted(curves, key=run_wells._ink_length, reverse=True)[:run_wells.MAX_CURVES]
    elif mode == "solver":
        import link_solver

        curves = link_solver.curves_from_mask(mask, image, features, params)
    elif mode in ("group", "chain"):
        import inst_linker

        curves = inst_linker.curves_from_mask(mask, image, features, params)
    else:
        raise ValueError(f"unknown linker mode {mode!r}")
    return curves[:cap]


def _well_skeleton(feat_path, mask):
    """The well's skeleton: the stored flat pixel indices when the cache has them (no skeletonize at all),
    otherwise skeletonize(mask) once. Read-only, as the cached graph arrays are."""
    import numpy as np

    with np.load(feat_path) as f:
        if "skel" in f.files:
            indices = f["skel"]
            indices.setflags(write=False)
            return indices
    from skimage.morphology import skeletonize

    skeleton = skeletonize(mask)
    skeleton.setflags(write=False)
    return skeleton


def _skeleton_image(skeleton, shape):
    """The bool skeleton image skeletonize(mask) would return, built from the primed skeleton (indices or image)."""
    import numpy as np

    if skeleton.dtype == np.bool_:
        skeleton.setflags(write=False)
        return skeleton
    image = np.zeros(shape, bool)
    image.reshape(-1)[skeleton] = True
    image.setflags(write=False)
    return image


def _pool_cell(payloads, counts, names):
    """The pool CSV cell of one well: every linker's curves concatenated in spec order, exactly as main() writes
    it to OUT_pool.csv."""
    parts = [payloads[name][1:-1] for name in names if counts[name]]
    return "[" + ",".join(parts) + "]"


def _filter_frame(well_id, payloads, counts, names, image, prob, features):
    """piece_features of the well's pooled candidates, over exactly what candidate_filter's features stage loads:
    curves = json.loads(pool cell), the PNG probability, the RGB scan, and the .npz arrays as stored."""
    curves = json.loads(_pool_cell(payloads, counts, names))
    if not curves:
        return None
    import candidate_filter

    raw = features["_raw"]
    frame = candidate_filter.piece_features(well_id, curves, prob, image,
                                            {"idx": raw["idx"], "emb": raw["emb"], "dir": raw["dir"]})
    if not len(frame):
        return None
    src = [name for name in names for _ in range(counts[name])]
    frame["src"] = [candidate_filter.source_code(src[c]) if c < len(src) else -1 for c in frame["curve"]]
    return frame


def _link_multi(job):
    """One well, every linker: load once, one mask, one shared skeleton. Returns (well, {name: payload},
    {name: curve count}, {key: seconds}, [names that failed], filter features frame or None)."""
    well_id, scan, prob_path, feat_path, specs = job[:5]
    filter_features = bool(job[5]) if len(job) > 5 else False
    import chain_linker

    t0 = perf_counter()
    image, prob, features = _load_well(scan, prob_path, feat_path)
    mask = prob >= int(THRESHOLD * 255)
    times = {"load": perf_counter() - t0}
    t0 = perf_counter()
    skeleton = _well_skeleton(feat_path, mask)
    chain_linker.prime_skeleton(mask, skeleton)
    organizer = _W.get("organizer")
    if organizer is not None and any(params.get("mode") == "organizer" for _, params in specs):
        organizer["skeleton_mask"] = mask
        organizer["skeleton_image"] = _skeleton_image(skeleton, mask.shape)
    times["skeleton"] = perf_counter() - t0
    payloads, counts, failed = {}, {}, []
    frame = None
    try:
        for name, params in specs:
            t0 = perf_counter()
            try:
                curves = _run_linker(params, mask, prob, image, features)
                payloads[name], counts[name] = _curves_json(curves), len(curves)
            except Exception as error:
                print(f"{well_id}: {name} failed ({type(error).__name__}: {error})", flush=True)
                payloads[name], counts[name] = "[]", 0
                failed.append(name)
            times[name] = perf_counter() - t0
        if filter_features:
            t0 = perf_counter()
            try:
                frame = _filter_frame(well_id, payloads, counts, [name for name, _ in specs], image, prob, features)
            except Exception as error:
                print(f"{well_id}: features failed ({type(error).__name__}: {error})", flush=True)
                failed.append("features")
            times["features"] = perf_counter() - t0
    finally:
        chain_linker.clear_skeleton_cache()
        if organizer is not None:
            organizer["skeleton_mask"] = organizer["skeleton_image"] = None
    return well_id, payloads, counts, times, failed, frame


def _link(job):
    well_id, scan, prob_path, feat_path = job
    import numpy as np

    link_params = json.loads(os.environ.get("ROGII_LINK_PARAMS") or "{}")
    mode = link_params.get("mode", "group")
    # "max_curves" in ROGII_LINK_PARAMS lifts the cap here too (for candidate pools: the filter applies the final
    # 300-curve limit). Without it the output respects the submission limit.
    cap = int(link_params.get("max_curves", MAX_CURVES))
    if mode == "track":
        import row_tracker as linker
    elif mode == "solver":
        import link_solver as linker
    else:
        import inst_linker as linker

    image, prob, features = _load_well(scan, prob_path, feat_path)
    curves = linker.curves_from_mask(prob >= int(THRESHOLD * 255), image, features)[:cap]
    payload = _curves_json(curves)
    return well_id, payload


def _link(job):
    well_id, scan, prob_path, feat_path = job
    import numpy as np
    from PIL import Image

    link_params = json.loads(os.environ.get("ROGII_LINK_PARAMS") or "{}")
    mode = link_params.get("mode", "group")
    # "max_curves" in ROGII_LINK_PARAMS lifts the cap here too (for candidate pools: the filter applies the final
    # 300-curve limit). Without it the output respects the submission limit.
    cap = int(link_params.get("max_curves", MAX_CURVES))
    if mode == "track":
        import row_tracker as linker
    elif mode == "solver":
        import link_solver as linker
    else:
        import inst_linker as linker

    with Image.open(scan) as source:
        image = np.asarray(source.convert("RGB"))
    with Image.open(prob_path) as source:
        prob = np.asarray(source)
    with np.load(feat_path) as f:
        features = {"idx": f["idx"], "emb": f["emb"].astype(np.float32),
                    "dir": f["dir"].astype(np.float32) / 127.0}
    features["_prob"] = prob
    curves = linker.curves_from_mask(prob >= int(THRESHOLD * 255), image, features)[:cap]
    payload = json.dumps([[None if q is None else [int(q[0]), int(q[1])] for q in c] for c in curves],
                         separators=(",", ":"))
    return well_id, payload


def _load_model(model_dir, device):
    import torch

    import train_inst

    torch.backends.cudnn.benchmark = True  # every tile has the same size: let cuDNN pick its fastest algorithm
    net = train_inst.build_model()
    net.load_state_dict(torch.load(Path(model_dir) / "unet_inst.pt", map_location="cpu", weights_only=True))
    return net.to(device, memory_format=torch.channels_last).eval()


def _predict(net, image, device, amp):
    """(prob uint8 H x W, emb float16 N x E, dir int8 N x 2, flat idx int64) for pixels above the threshold."""
    import numpy as np
    import torch

    import train_inst

    H, W, _ = image.shape
    E = train_inst.EMB
    prob = np.zeros((H, W), np.uint8)
    thr = int(THRESHOLD * 255)
    idx_parts, feat_parts = [], []
    side = TILE + 2 * OVERLAP
    tiles = [(y, x) for y in range(0, H, TILE) for x in range(0, W, TILE)]
    # One pinned input buffer, reused: every batch ends with a blocking .cpu() copy, so the previous upload is
    # finished before the buffer is refilled.
    pinned = torch.empty((4, side, side, 3), dtype=torch.uint8).pin_memory()
    host = pinned.numpy()
    with torch.inference_mode():
        for b in range(0, len(tiles), 4):
            sel = tiles[b:b + 4]
            host[:len(sel)] = 255
            origin = []
            for j, (y, x) in enumerate(sel):
                y0, x0 = max(0, y - OVERLAP), max(0, x - OVERLAP)
                crop = image[y0:min(H, y + TILE + OVERLAP), x0:min(W, x + TILE + OVERLAP)]
                host[j, :crop.shape[0], :crop.shape[1]] = crop
                origin.append((y - y0, x - x0))
            t = pinned[:len(sel)].to(device, non_blocking=True).permute(0, 3, 1, 2).float() / 255
            t = t.contiguous(memory_format=torch.channels_last)  # matches the model's channels_last weights
            with torch.autocast("cuda", dtype=amp):
                out = net(t).float()
            p = (torch.sigmoid(out[:, 0]) * 255).round().byte()
            kept = []
            for j, (y, x) in enumerate(sel):
                hh, ww = min(TILE, H - y), min(TILE, W - x)
                oy, ox = origin[j]
                tile_p = p[j, oy:oy + hh, ox:ox + ww]
                ty, tx = torch.nonzero(tile_p >= thr, as_tuple=True)
                raw = out[j, 1:, oy:oy + hh, ox:ox + ww][:, ty, tx]  # (E + 2, K), gathered on the GPU
                feats = torch.cat([raw[:E], torch.tanh(raw[E:])], 0).t().half()
                gidx = (ty + y) * W + (tx + x)
                kept.append((tile_p, gidx, feats))
            for j, (tile_p, gidx, feats) in enumerate(kept):
                y, x = sel[j]
                hh, ww = tile_p.shape
                prob[y:y + hh, x:x + ww] = tile_p.cpu().numpy()
                idx_parts.append(gidx.cpu().numpy())
                feat_parts.append(feats.cpu().numpy())
    idx = np.concatenate(idx_parts) if idx_parts else np.zeros(0, np.int64)
    sel = np.concatenate(feat_parts) if feat_parts else np.zeros((0, E + 2), np.float16)
    order = np.argsort(idx)
    idx, sel = idx[order], sel[order]
    emb = sel[:, :E]
    direction = np.clip(np.rint(sel[:, E:].astype(np.float32) * 127), -127, 127).astype(np.int8)
    return prob, emb, direction, idx


def _save(prob_path, feat_path, prob, emb, direction, idx):
    import numpy as np
    from PIL import Image
    from skimage.morphology import skeletonize

    # Keep tags only where they are read: the skeleton the linkers compute from the same mask (identical, so every
    # lookup still hits) plus confident pixels. Files shrink several times compared with every pixel above 0.15.
    skeleton = skeletonize(prob >= int(THRESHOLD * 255))
    keep = skeleton | (prob >= 128)
    sel = keep.reshape(-1)[idx]
    idx, emb, direction = idx[sel], emb[sel], direction[sel]
    # The skeleton itself, so the link stage reuses it instead of skeletonizing again. np.nonzero order of the
    # image is row-major, so these sorted flat indices reproduce ys, xs exactly.
    skel = np.flatnonzero(skeleton).astype(np.int64, copy=False)
    tmp = prob_path.with_name(prob_path.name + ".tmp")
    Image.fromarray(prob).save(tmp, format="PNG", compress_level=1)
    os.replace(tmp, prob_path)
    tmp = feat_path.with_name(feat_path.stem + ".tmp.npz")
    np.savez(tmp, idx=idx, emb=emb, dir=direction, skel=skel)
    os.replace(tmp, feat_path)


def _pixel_bytes(prob_path, bytes_per_pixel):
    """The well's memory estimate (bytes_per_pixel * H * W) from the probability PNG's header, without decoding
    it. 0 if the header cannot be read (such a well is about to fail anyway, and must not block the queue)."""
    try:
        from PIL import Image

        Image.MAX_IMAGE_PIXELS = None  # the probability PNGs exceed PIL's decompression-bomb limit; header only
        with Image.open(prob_path) as source:
            width, height = source.size
        return bytes_per_pixel * width * height
    except Exception:
        return 0.0


class _SaveFailed(Exception):
    """A well whose save failed (already printed when it happened)."""


class _Dispatcher:
    """Starts the pool's jobs from one thread: saves before links, a job only while it fits.

    Each job carries a memory estimate (bytes_per_pixel * H * W). A job starts when fewer jobs are in flight
    than the pool has workers and the running estimates still fit --mem-budget-gb, or when nothing is in flight
    at all (a well bigger than the whole budget then runs alone). The head of each queue is never skipped: wells
    arrive biggest first, so big ones run side by side early and many small ones later. Job callbacks run on the
    pool's result-handler thread; they only release the slot and wake this thread, never block (blocking there
    would deadlock, since releases come from the same thread).
    """

    def __init__(self, pool, workers, budget_bytes):
        self._pool = pool
        self._limit = workers
        self._budget = budget_bytes
        self._cond = threading.Condition()
        self._saves = collections.deque()
        self._links = collections.deque()
        self._inflight = 0
        self._reserved = 0.0
        self._peak = (0, 0.0)  # (peak in flight, peak reserved bytes)
        self._stopped = False
        self._thread = threading.Thread(target=self._run, name="job-dispatcher", daemon=True)
        self._thread.start()

    def submit_save(self, estimate, fn, args, on_result, on_error):
        self._submit(self._saves, estimate, fn, args, on_result, on_error)

    def submit_link(self, estimate, fn, args, on_result, on_error):
        self._submit(self._links, estimate, fn, args, on_result, on_error)

    def _submit(self, queue, estimate, fn, args, on_result, on_error):
        with self._cond:
            if self._stopped:
                raise RuntimeError("the job dispatcher is stopped")
            queue.append((estimate, fn, args, on_result, on_error))
            self._cond.notify()

    def snapshot(self):
        """(jobs in flight, bytes reserved) right now."""
        with self._cond:
            return self._inflight, self._reserved

    def peaks(self):
        with self._cond:
            return self._peak

    def stop(self):
        """Tell the thread to exit (dropping jobs not yet started, for an abort) and wait for it."""
        with self._cond:
            self._stopped = True
            self._cond.notify()
        self._thread.join()

    def _run(self):
        while True:
            with self._cond:
                item = None
                while item is None:
                    if self._stopped:
                        return
                    item = self._take_locked()
                    if item is None:
                        self._cond.wait()
            estimate, fn, args, on_result, on_error = item
            try:
                self._pool.apply_async(
                    fn, args,
                    callback=lambda result, e=estimate, cb=on_result: self._complete(e, cb, result),
                    error_callback=lambda error, e=estimate, cb=on_error: self._complete(e, cb, error))
            except Exception as error:  # the pool is closed: report it like a failed job
                self._release(estimate)
                try:
                    on_error(error)
                except Exception:
                    pass

    def _take_locked(self):
        if self._inflight >= self._limit:
            return None
        for queue in (self._saves, self._links):
            if not queue:
                continue
            estimate = queue[0][0]
            if self._budget is not None and self._inflight > 0 and self._reserved + estimate > self._budget:
                return None  # head of line: wait for running jobs to free memory, never skip ahead
            item = queue.popleft()
            self._inflight += 1
            self._reserved += estimate
            self._peak = (max(self._peak[0], self._inflight), max(self._peak[1], self._reserved))
            return item
        return None

    def _complete(self, estimate, callback, payload):
        self._release(estimate)
        callback(payload)  # the job's own callback: queue a link job, set a future, print progress

    def _release(self, estimate):
        with self._cond:
            self._inflight -= 1
            self._reserved -= estimate
            self._cond.notify()


def _read_specs(parser, args):
    """The ordered [(name, params)] of --linkers / --linkers-json, or None for the single-linker mode."""
    if args.linkers is not None and args.linkers_json is not None:
        parser.error("Give either --linkers or --linkers-json, not both.")
    if args.linkers is None and args.linkers_json is None:
        return None
    try:
        raw = json.loads(args.linkers.read_text(encoding="utf-8-sig") if args.linkers is not None
                         else args.linkers_json)
    except (OSError, ValueError) as error:
        parser.error(f"Cannot read the linker spec: {error}")
    if not isinstance(raw, dict) or not raw:
        parser.error("The linker spec must be a non-empty JSON object: name -> params.")
    for name, params in raw.items():
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", name) or name == "pool":
            parser.error(f"Bad linker name {name!r}: use letters, digits, _ . - (and not 'pool').")
        if not isinstance(params, dict):
            parser.error(f"Linker {name!r}: params must be a JSON object.")
        mode = params.get("mode", "group")
        if mode == "track":
            parser.error(f"Linker {name!r}: mode 'track' is not supported with --linkers (use the single mode).")
        if mode not in MULTI_MODES:
            parser.error(f"Linker {name!r}: unknown mode {mode!r}; use one of {', '.join(MULTI_MODES)}.")
        if mode == "solver" and not (params.get("link_model") and Path(params["link_model"]).is_file()):
            parser.error(f"Linker {name!r}: 'link_model' must name an existing model pickle "
                         f"(got {params.get('link_model')!r}).")
    return list(raw.items())


def _write_rows(path, rows, header=("id", "curves")):
    with path.open("x", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)


def main() -> int:
    started = perf_counter()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scan-list", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True,
                        help="Output CSV; with --linkers a prefix: OUT.csv -> OUT_<name>.csv and OUT_pool.csv.")
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--mem-budget-gb", type=float, default=None,
                        help="Memory budget for this run's pool jobs, in GB of this process (default: no gating). "
                             "A well's job is estimated at --bytes-per-pixel times its H times W; a job starts "
                             "only while the running estimates fit, so fewer, bigger wells run side by side.")
    parser.add_argument("--bytes-per-pixel", type=float, default=16.0,
                        help="Memory estimate per image pixel of one well's save/link job (default 16; measured "
                             "peak is about 14 with five linkers and the filter features).")
    parser.add_argument("--reuse-prob", action="store_true")
    parser.add_argument("--zip-template", type=Path)
    parser.add_argument("--linkers", type=Path, help="JSON file: ordered object name -> linker params.")
    parser.add_argument("--linkers-json", help="The same object given directly on the command line.")
    parser.add_argument("--baseline-dir", type=Path, default=DEFAULT_BASELINE_DIR,
                        help="Directory with the organizer notebook (for the 'organizer' linker).")
    parser.add_argument("--filter-features", action="store_true",
                        help="With --linkers: compute candidate_filter's piece features for each well's pool while "
                             "it is linked and write OUT_features.parquet (no second pass over the cache).")
    args = parser.parse_args()
    if args.mem_budget_gb is not None and args.mem_budget_gb <= 0:
        parser.error("--mem-budget-gb must be positive.")
    if args.bytes_per_pixel <= 0:
        parser.error("--bytes-per-pixel must be positive.")

    specs = _read_specs(parser, args)
    multi = specs is not None
    if args.filter_features and not multi:
        parser.error("--filter-features needs --linkers or --linkers-json.")
    scans = [Path(l.strip()).resolve() for l in args.scan_list.read_text().splitlines() if l.strip()]
    if multi:
        if args.zip_template:
            parser.error("--zip-template is not supported with --linkers.")
        names = [n for n, _ in specs]
        outputs = {n: args.output.with_name(f"{args.output.stem}_{n}.csv") for n in (*names, "pool")}
        features_path = args.output.with_name(f"{args.output.stem}_features.parquet") if args.filter_features else None
        for path in (*outputs.values(), *((features_path,) if features_path else ())):
            for f in (path, path.with_name(path.name + ".params.json")):
                if f.exists():
                    parser.error(f"Output already exists: {f}")
        if not args.output.parent.is_dir():
            parser.error(f"Output directory does not exist: {args.output.parent}")
        if any(p.get("mode") == "organizer" for _, p in specs) and not (args.baseline_dir / NOTEBOOK_NAME).is_file():
            parser.error(f"File not found: {args.baseline_dir / NOTEBOOK_NAME}")
    elif args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    paths = {s: (args.cache_dir / f"{s.stem}.png", args.cache_dir / f"{s.stem}.npz") for s in scans}
    todo = [s for s in scans if not (args.reuse_prob and all(p.is_file() for p in paths[s]))]
    if todo and args.model_dir is None:
        parser.error("--model-dir is needed for wells that are not cached.")

    link_fn = _link_multi if multi else _link
    needs_organizer = multi and any(p.get("mode") == "organizer" for _, p in specs)
    pool = multiprocessing.get_context("spawn").Pool(
        args.workers, initializer=_init_worker,
        initargs=(str(args.baseline_dir.resolve()) if needs_organizer else None,))
    budget_bytes = None if args.mem_budget_gb is None else args.mem_budget_gb * GIB
    dispatcher = _Dispatcher(pool, args.workers, budget_bytes)
    link_started = perf_counter()
    counter = {"done": 0}

    def make_job(s):
        job = (s.stem, str(s), *map(str, paths[s]))
        return (*job, specs, args.filter_features) if multi else job

    def linked(result, name):
        """Progress line, printed (from the pool's result thread) whenever a well is linked, cached or not."""
        try:
            counter["done"] += 1
            inflight, reserved = dispatcher.snapshot()
            print(f"linked {counter['done']}/{len(scans)} ({name}, {perf_counter() - link_started:.0f}s, "
                  f"{inflight} in flight, {reserved / GIB:.2f} GB reserved)", flush=True)
            if multi:
                print(f"  {name} seconds: " + ", ".join(f"{k} {v:.2f}" for k, v in result[3].items()), flush=True)
        except Exception as error:  # never let a print kill the pool's result thread
            print(f"progress line failed: {error}", flush=True)

    futures = {}
    failed = 0
    try:
        if todo:
            import numpy as np
            import torch
            from PIL import Image

            Image.MAX_IMAGE_PIXELS = None
            device = "cuda:0"
            amp = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            net = _load_model(args.model_dir, device)
            decode = ThreadPoolExecutor(2)
            ahead = {}
            slots = threading.BoundedSemaphore(MAX_UNSAVED)

            def read(path):
                with Image.open(path) as source:
                    return np.asarray(source.convert("RGB"))

            def start_save(s, out, estimate):
                """Queue the save through the dispatcher; its completion callback queues the well's link job."""
                final = Future()
                futures[s.stem] = final
                job = make_job(s)

                def done(result):
                    final.set_result(result)
                    linked(result, s.stem)

                def saved(_result):
                    slots.release()
                    try:
                        dispatcher.submit_link(estimate, link_fn, (job,), done, final.set_exception)
                    except Exception as error:
                        final.set_exception(error)

                def save_failed(error):
                    slots.release()
                    print(f"{s.stem}: saving failed ({error}); writing []", flush=True)
                    final.set_exception(_SaveFailed(error))

                try:
                    dispatcher.submit_save(estimate, _save, (*paths[s], *out), saved, save_failed)
                except Exception as error:
                    save_failed(error)

            for k, s in enumerate(todo[:2]):
                ahead[s] = decode.submit(read, s)
            for k, s in enumerate(todo):
                if k + 2 < len(todo):
                    ahead[todo[k + 2]] = decode.submit(read, todo[k + 2])
                slots.acquire()  # blocks while MAX_UNSAVED wells are waiting to be saved
                try:
                    image = ahead.pop(s).result()
                    height, width = image.shape[:2]
                    estimate = args.bytes_per_pixel * height * width
                    t = perf_counter()
                    out = _predict(net, image, device, amp)
                    print(f"{s.stem}: {width} x {height} px, model {perf_counter() - t:.1f}s", flush=True)
                    del image
                except Exception as error:
                    slots.release()
                    print(f"{s.stem}: model failed ({error}); writing []", flush=True)
                    failed += 1
                    continue
                start_save(s, out, estimate)
                del out
            decode.shutdown()
        # cached wells: the biggest (by the same memory estimate) first, so a few giant wells do not hold up the end
        cached = [s for s in scans if s.stem not in futures and all(p.is_file() for p in paths[s])]
        estimates = {s: _pixel_bytes(paths[s][0], args.bytes_per_pixel) for s in cached}
        for s in sorted(cached, key=lambda s: -estimates[s]):
            final = Future()
            futures[s.stem] = final

            def cached_done(result, name=s.stem, final=final):
                final.set_result(result)
                linked(result, name)

            dispatcher.submit_link(estimates[s], link_fn, (make_job(s),), cached_done, final.set_exception)
        results = {}  # well -> payload (single) or (payloads, counts) (multi)
        feature_frames = {}  # well -> filter features frame (--filter-features)
        for s in scans:
            if s.stem not in futures:
                continue
            try:
                fut = futures[s.stem]
                res = fut.result() if isinstance(fut, Future) else fut.get()
            except _SaveFailed:
                failed += 1  # already printed
                continue
            except Exception as error:
                print(f"{s.stem}: linking failed ({error}); writing []", flush=True)
                failed += 1
                continue
            if multi:
                results[s.stem] = (res[1], res[2])
                failed += bool(res[4])  # a well with any failed linker counts once (already printed)
                if args.filter_features and len(res) > 5 and res[5] is not None:
                    feature_frames[s.stem] = res[5]
            else:
                results[s.stem] = res[1]
    finally:
        dispatcher.stop()  # first: jobs left unstarted by an abort must not keep the pool busy
        pool.close()
        pool.join()
        peak_inflight, peak_reserved = dispatcher.peaks()
        print(f"Peak: {peak_inflight} job(s) in flight, {peak_reserved / GIB:.2f} GB reserved", flush=True)

    if multi:
        empty = ({n: "[]" for n in names}, {n: 0 for n in names})
        per_name = {n: [] for n in names}
        pool_rows = []
        for s in scans:
            payloads, counts = results.get(s.stem, empty)
            parts, src = [], []
            for n in names:  # the pool file of pool_candidates.py: curves of all names in spec order
                per_name[n].append((s.stem, payloads[n]))
                if counts[n]:
                    parts.append(payloads[n][1:-1])
                    src += [n] * counts[n]
            pool_rows.append((s.stem, "[" + ",".join(parts) + "]", json.dumps(src)))
        common = {"model_dir": str(args.model_dir) if args.model_dir else None, "cache_dir": str(args.cache_dir),
                  "scan_list": str(args.scan_list), "threshold": THRESHOLD}
        for n, params in specs:
            path = outputs[n]
            path.with_name(path.name + ".params.json").write_text(
                json.dumps({"linker": n, "linker_params": params, **common}, indent=1))
            _write_rows(path, per_name[n])
        pool_path = outputs["pool"]
        pool_path.with_name(pool_path.name + ".params.json").write_text(
            json.dumps({"linkers": dict(specs), **common}, indent=1))
        _write_rows(pool_path, pool_rows, ("id", "curves", "src"))
        print(f"Wrote {', '.join(p.name for p in outputs.values())}", flush=True)
        if features_path is not None:
            frames = [feature_frames[s.stem] for s in scans if s.stem in feature_frames]
            if frames:
                import pandas as pd

                frame = pd.concat(frames, ignore_index=True)
                frame.to_parquet(features_path)
                print(f"Wrote {features_path.name} ({len(frame):,} pieces from {len(frames)} wells)", flush=True)
        print(f"Summary: {len(scans) - failed} well(s) done, {failed} failed, {perf_counter() - started:.0f}s",
              flush=True)
        return 0

    rows = [(s.stem, results.get(s.stem, "[]")) for s in scans]
    # record how this file was made, next to it, so a run can be repeated exactly
    args.output.with_name(args.output.name + ".params.json").write_text(json.dumps({
        "linker_params": json.loads(os.environ.get("ROGII_LINK_PARAMS") or "{}"),
        "model_dir": str(args.model_dir) if args.model_dir else None,
        "cache_dir": str(args.cache_dir), "scan_list": str(args.scan_list), "threshold": THRESHOLD,
    }, indent=1))
    _write_rows(args.output, rows)
    if args.zip_template:
        got = dict(rows)
        with args.zip_template.open(encoding="utf-8-sig", newline="") as fh:
            ids = [r["id"] for r in csv.DictReader(fh)]
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(("id", "curves"))
        for i in ids:
            w.writerow((i, got.get(i, "[]")))
        with zipfile.ZipFile(args.output.with_suffix(".zip"), "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr("submission.csv", buf.getvalue())
    print(f"Summary: {len(rows) - failed} well(s) done, {failed} failed, {perf_counter() - started:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
