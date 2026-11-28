"""Trace wells with the line-separating model (train_inst.py) and the tag-aware linker (inst_linker.py).

The GPU process predicts curve probability, tags and directions on 1024 px tiles, writes the probability map as a
PNG and the tags/directions of every pixel above the threshold to an .npz (sparse, so files stay small).
Worker processes link curves from those files. --reuse-prob skips the GPU for wells already cached, so linker
settings can be tuned quickly (ROGII_LINK_PARAMS).
"""

import argparse
import csv
import io
import json
import multiprocessing
import os
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

TILE, OVERLAP, THRESHOLD = 1024, 32, 0.15
MAX_CURVES = 300
_W = {}


def _init_worker():
    from PIL import Image

    Image.MAX_IMAGE_PIXELS = None


def _link(job):
    well_id, scan, prob_path, feat_path = job
    import numpy as np
    from PIL import Image

    mode = json.loads(os.environ.get("ROGII_LINK_PARAMS") or "{}").get("mode", "group")
    if mode == "track":
        import row_tracker as linker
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
    curves = linker.curves_from_mask(prob >= int(THRESHOLD * 255), image, features)[:MAX_CURVES]
    payload = json.dumps([[None if q is None else [int(q[0]), int(q[1])] for q in c] for c in curves],
                         separators=(",", ":"))
    return well_id, payload


def _load_model(model_dir, device):
    import torch

    import train_inst

    net = train_inst.build_model()
    net.load_state_dict(torch.load(Path(model_dir) / "unet_inst.pt", map_location="cpu", weights_only=True))
    return net.to(device).eval()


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
    with torch.no_grad():
        for b in range(0, len(tiles), 4):
            sel = tiles[b:b + 4]
            batch = np.full((len(sel), side, side, 3), 255, np.uint8)
            origin = []
            for j, (y, x) in enumerate(sel):
                y0, x0 = max(0, y - OVERLAP), max(0, x - OVERLAP)
                crop = image[y0:min(H, y + TILE + OVERLAP), x0:min(W, x + TILE + OVERLAP)]
                batch[j, :crop.shape[0], :crop.shape[1]] = crop
                origin.append((y - y0, x - x0))
            t = torch.from_numpy(batch).to(device).permute(0, 3, 1, 2).float() / 255
            with torch.autocast("cuda", dtype=amp):
                out = net(t).float()
            p = (torch.sigmoid(out[:, 0]) * 255).round().byte().cpu().numpy()
            f = torch.cat([out[:, 1:1 + E], torch.tanh(out[:, 1 + E:])], 1).permute(0, 2, 3, 1).half().cpu().numpy()
            for j, (y, x) in enumerate(sel):
                hh, ww = min(TILE, H - y), min(TILE, W - x)
                oy, ox = origin[j]
                tile_p = p[j, oy:oy + hh, ox:ox + ww]
                prob[y:y + hh, x:x + ww] = tile_p
                ty, tx = np.nonzero(tile_p >= thr)
                idx_parts.append((ty + y).astype(np.int64) * W + (tx + x))
                feat_parts.append(f[j, oy:oy + hh, ox:ox + ww][ty, tx])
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
    keep = skeletonize(prob >= int(THRESHOLD * 255)) | (prob >= 128)
    sel = keep.reshape(-1)[idx]
    idx, emb, direction = idx[sel], emb[sel], direction[sel]
    tmp = prob_path.with_name(prob_path.name + ".tmp")
    Image.fromarray(prob).save(tmp, format="PNG", compress_level=1)
    os.replace(tmp, prob_path)
    tmp = feat_path.with_name(feat_path.stem + ".tmp.npz")
    np.savez(tmp, idx=idx, emb=emb, dir=direction)
    os.replace(tmp, feat_path)


def main() -> int:
    started = perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scan-list", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--reuse-prob", action="store_true")
    parser.add_argument("--zip-template", type=Path)
    args = parser.parse_args()

    scans = [Path(l.strip()).resolve() for l in args.scan_list.read_text().splitlines() if l.strip()]
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    paths = {s: (args.cache_dir / f"{s.stem}.png", args.cache_dir / f"{s.stem}.npz") for s in scans}
    todo = [s for s in scans if not (args.reuse_prob and all(p.is_file() for p in paths[s]))]
    if todo and args.model_dir is None:
        parser.error("--model-dir is needed for wells that are not cached.")

    pool = multiprocessing.get_context("spawn").Pool(args.workers, initializer=_init_worker)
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
            saver = ThreadPoolExecutor(2)
            ahead = {}

            def read(path):
                with Image.open(path) as source:
                    return np.asarray(source.convert("RGB"))

            for k, s in enumerate(todo[:2]):
                ahead[s] = decode.submit(read, s)
            saves = []
            for k, s in enumerate(todo):
                if k + 2 < len(todo):
                    ahead[todo[k + 2]] = decode.submit(read, todo[k + 2])
                try:
                    image = ahead.pop(s).result()
                    t = perf_counter()
                    out = _predict(net, image, device, amp)
                    print(f"{s.stem}: {image.shape[1]} x {image.shape[0]} px, model {perf_counter() - t:.1f}s",
                          flush=True)
                    del image
                    saves.append((s, saver.submit(_save, *paths[s], *out)))
                    del out
                except Exception as error:
                    print(f"{s.stem}: model failed ({error}); writing []", flush=True)
                    failed += 1
                while saves and saves[0][1].done():
                    s2, fut = saves.pop(0)
                    fut.result()
                    futures[s2.stem] = pool.apply_async(_link, ((s2.stem, str(s2), *map(str, paths[s2])),))
            for s2, fut in saves:
                fut.result()
                futures[s2.stem] = pool.apply_async(_link, ((s2.stem, str(s2), *map(str, paths[s2])),))
            decode.shutdown()
            saver.shutdown()
        for s in scans:
            if s.stem not in futures and all(p.is_file() for p in paths[s]):
                futures[s.stem] = pool.apply_async(_link, ((s.stem, str(s), *map(str, paths[s])),))
        rows = []
        for s in scans:
            payload = "[]"
            if s.stem in futures:
                try:
                    _, payload = futures[s.stem].get()
                except Exception as error:
                    print(f"{s.stem}: linking failed ({error}); writing []", flush=True)
                    failed += 1
            rows.append((s.stem, payload))
    finally:
        pool.close()
        pool.join()

    # record how this file was made, next to it, so a run can be repeated exactly
    args.output.with_name(args.output.name + ".params.json").write_text(json.dumps({
        "linker_params": json.loads(os.environ.get("ROGII_LINK_PARAMS") or "{}"),
        "model_dir": str(args.model_dir) if args.model_dir else None,
        "cache_dir": str(args.cache_dir), "scan_list": str(args.scan_list), "threshold": THRESHOLD,
    }, indent=1))
    with args.output.open("x", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(("id", "curves"))
        w.writerows(rows)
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
