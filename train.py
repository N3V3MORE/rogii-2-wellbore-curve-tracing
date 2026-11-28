"""Train the organizer's U-Net on crops from many batches (batch 12 stays out for validation).

Crops are cut once per batch with all CPU cores and cached as .npy files, so later runs start training at once.
The crop sampler, model, loss and schedule follow the organizer's notebook; the output folder holds unet.pt and a
copy of the notebook, so it can be passed to run_wells.py as --baseline-dir.
"""

import argparse
import json
import multiprocessing as mp
import os
import shutil
import time
import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
NOTEBOOK = ROOT / "data" / "baseline" / "rogii-baseline-unet-2gpu-local.ipynb"
C = 256


def crops_of(job):
    """Organizer's sampler: most crops centred near a random curve pixel, the rest inside the annotated depth range."""
    image_path, mask_path, crops, positive = job
    from PIL import Image

    Image.MAX_IMAGE_PIXELS = None
    rng = np.random.default_rng(zlib.crc32(Path(image_path).stem.encode()))
    xs_ = np.full((crops, C, C, 3), 255, np.uint8)
    ys_ = np.zeros((crops, C, C), np.uint8)
    try:
        X = np.asarray(Image.open(image_path).convert("RGB"))
        M = np.asarray(Image.open(mask_path)) > 0
    except Exception as error:  # an unreadable well is skipped, not fatal
        print(f"skip {Path(image_path).stem}: {error}", flush=True)
        return xs_[:0], ys_[:0]
    H, W = M.shape
    yy, xx = np.nonzero(M)
    if len(yy) == 0:
        return xs_[:0], ys_[:0]
    lo, hi = int(yy.min()), int(yy.max())
    for t in range(crops):
        if t < positive:
            j = rng.integers(len(yy))
            y0 = int(yy[j]) - int(rng.integers(32, C - 32))
            x0 = int(xx[j]) - int(rng.integers(32, C - 32))
        else:
            y0 = int(rng.integers(lo, max(lo + 1, hi - C)))
            x0 = int(rng.integers(0, max(1, W - C + 1)))
        y0 = max(0, min(y0, H - C)) if H >= C else 0
        x0 = max(0, min(x0, W - C)) if W >= C else 0
        h, w_ = min(C, H - y0), min(C, W - x0)
        xs_[t, :h, :w_] = X[y0:y0 + h, x0:x0 + w_]
        ys_[t, :h, :w_] = M[y0:y0 + h, x0:x0 + w_]
    return xs_, ys_


def cut_batch(batch, data_dir, cache_dir, crops, positive, wells_per_batch, workers, seed):
    """Cut (or load cached) crops for one batch. Returns (images, masks) arrays."""
    tag = f"{batch}_c{crops}_p{positive}_w{wells_per_batch}_s{seed}"
    x_path, y_path = cache_dir / f"{tag}_x.npy", cache_dir / f"{tag}_y.npy"
    if x_path.is_file() and y_path.is_file():
        return np.load(x_path, mmap_mode="r"), np.load(y_path, mmap_mode="r")
    image_dir, mask_dir = data_dir / f"train_images_{batch}", data_dir / f"train_masks_{batch}"
    ids = sorted(p.stem for p in image_dir.glob("*.tif") if (mask_dir / f"{p.stem}.png").is_file())
    if wells_per_batch:
        ids = sorted(np.random.default_rng(seed).permutation(ids)[:wells_per_batch])
    jobs = [(str(image_dir / f"{i}.tif"), str(mask_dir / f"{i}.png"), crops, positive) for i in ids]
    started = time.time()
    with mp.get_context("spawn").Pool(workers) as pool:
        results = pool.map(crops_of, jobs, chunksize=2)
    X = np.concatenate([r[0] for r in results])
    Y = np.concatenate([r[1] for r in results])
    for path, array in ((x_path, X), (y_path, Y)):
        temporary = path.with_name(path.stem + ".tmp.npy")
        np.save(temporary, array)
        temporary.replace(path)
    print(f"{batch}: {len(X):,} crops from {len(ids)} wells in {time.time() - started:.0f}s", flush=True)
    return X, Y


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batches", default=",".join(f"b{k:02d}" for k in range(1, 12)),
                        help="Comma-separated training batches (default: b01..b11; never b12).")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--cache-dir", type=Path, required=True, help="Where cut crops are cached.")
    parser.add_argument("--out-dir", type=Path, required=True, help="New folder for unet.pt and the notebook copy.")
    parser.add_argument("--wells-per-batch", type=int, default=0, help="0 = every well of each batch.")
    parser.add_argument("--crops", type=int, default=64)
    parser.add_argument("--positive", type=int, default=46)
    parser.add_argument("--epochs", type=int, default=14)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--max-steps", type=int, default=0, help="Stop after this many steps (timing runs).")
    parser.add_argument("--workers", type=int, default=28)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--cut-only", action="store_true", help="Cut and cache crops, then stop.")
    args = parser.parse_args()

    batches = [b.strip() for b in args.batches.split(",") if b.strip()]
    if "b12" in batches:
        parser.error("b12 is the validation batch and must not be trained on.")
    if args.out_dir.exists() and not args.cut_only:
        parser.error(f"Output folder already exists: {args.out_dir}")
    args.cache_dir.mkdir(parents=True, exist_ok=True)

    if int(os.environ.get("WORLD_SIZE", "1")) > 1:
        # Several GPU processes must not cut the same crops at once: cut once with --cut-only first.
        tag = f"c{args.crops}_p{args.positive}_w{args.wells_per_batch}_s{args.seed}"
        missing = [b for b in batches if not (args.cache_dir / f"{b}_{tag}_y.npy").is_file()]
        if missing:
            parser.error(f"Run train.py --cut-only first; no cached crops for {', '.join(missing)}.")
    started = time.time()
    parts = [cut_batch(b, args.data_dir, args.cache_dir, args.crops, args.positive,
                       args.wells_per_batch, args.workers, args.seed) for b in batches]
    sizes = [len(x) for x, _ in parts]
    total = sum(sizes)
    print(f"Crops ready: {total:,} from {len(batches)} batches in {time.time() - started:.0f}s", flush=True)
    if args.cut_only:
        return 0

    from concurrent.futures import ThreadPoolExecutor

    import torch
    import torch.distributed as dist
    import torch.nn.functional as F
    from trace_baseline import load_baseline

    # Several GPUs: start with `torchrun --nproc_per_node=N train.py ...`. Every process trains on its share of
    # each global batch of --batch-size crops, so the recipe (steps, batch, learning rate) does not depend on N.
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world > 1:
        dist.init_process_group("nccl")
        torch.cuda.set_device(local_rank)
    main_process = rank == 0
    log = print if main_process else (lambda *a, **k: None)
    BS = args.batch_size
    if BS % world:
        parser.error(f"--batch-size {BS} must be divisible by the number of GPUs ({world}).")
    per_gpu = BS // world

    # Crops stay in the cached .npy files (memory-mapped): every process reads the same pages from the OS cache,
    # so memory is not multiplied by the number of GPUs.
    starts = np.cumsum([0] + sizes)

    def gather(idx):
        """Crops for sorted global indices, read from the per-batch arrays."""
        xs, ys = [], []
        for k, (x, y) in enumerate(parts):
            lo, hi = np.searchsorted(idx, [starts[k], starts[k + 1]])
            if hi > lo:
                sel = idx[lo:hi] - starts[k]
                xs.append(x[sel])
                ys.append(y[sel])
        return np.concatenate(xs), np.concatenate(ys)

    dev = f"cuda:{local_rank}"
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = True
    amp = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    # channels_last: faster convolutions on Ampere with bf16; the crops are already stored height x width x colour.
    memory_format = torch.contiguous_format if os.environ.get("ROGII_NO_CHANNELS_LAST") else torch.channels_last
    net = load_baseline(NOTEBOOK)["UNet"]().to(dev).to(memory_format=memory_format)
    model = torch.nn.parallel.DistributedDataParallel(net, device_ids=[local_rank]) if world > 1 else net
    steps_per_epoch = total // BS
    total_steps = max(1, args.epochs * steps_per_epoch)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=total_steps, pct_start=0.15)
    scaler = torch.amp.GradScaler(enabled=(amp == torch.float16))
    pos_weight = torch.tensor(4.0, device=dev)

    def loss_fn(logits, y):
        logits = logits.float()
        p = torch.sigmoid(logits)
        inter = (p * y).sum((1, 2, 3))
        dice = 1 - (2 * inter + 1) / (p.sum((1, 2, 3)) + y.sum((1, 2, 3)) + 1)
        return F.binary_cross_entropy_with_logits(logits, y, pos_weight=pos_weight) + dice.mean()

    rng = np.random.default_rng(args.seed)  # same in every process: they all see the same global batches
    augment = np.random.default_rng(args.seed + 1 + rank)  # flips differ between processes
    loader = ThreadPoolExecutor(max_workers=1)  # reads the next batch from disk while the GPU trains
    step, t0 = 0, time.time()
    log(f"Training: {total:,} crops, batch {BS} ({per_gpu} on each of {world} GPU(s)), "
        f"{steps_per_epoch:,} steps/epoch, {args.epochs} epochs", flush=True)
    done = False
    for epoch in range(args.epochs):
        model.train()
        perm = rng.permutation(total)
        batches_idx = [np.sort(perm[b * BS:(b + 1) * BS][rank * per_gpu:(rank + 1) * per_gpu])
                       for b in range(steps_per_epoch)]
        running, seen = 0.0, 0
        pending = loader.submit(gather, batches_idx[0])
        for b in range(steps_per_epoch):
            xb, yb = pending.result()
            if b + 1 < steps_per_epoch:
                pending = loader.submit(gather, batches_idx[b + 1])
            x = torch.from_numpy(xb).pin_memory().to(dev, non_blocking=True).permute(0, 3, 1, 2).float() / 255
            y = torch.from_numpy(yb).pin_memory().to(dev, non_blocking=True).float().unsqueeze(1)
            if augment.random() < .5:
                x, y = x.flip(3), y.flip(3)
            if augment.random() < .5:
                x, y = x.flip(2), y.flip(2)
            x = (x * (0.85 + 0.3 * torch.rand(len(x), 1, 1, 1, device=dev))).clamp_(0, 1)
            x = x.contiguous(memory_format=memory_format)
            with torch.autocast("cuda", dtype=amp):
                logits = model(x)
            loss = loss_fn(logits, y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            step += 1
            if b % 50 == 0:
                running += loss.item()
                seen += 1
            if step % 500 == 0:
                rate = step / (time.time() - t0)
                log(f"step {step:,}/{total_steps:,}  {rate:.1f} steps/s  "
                    f"full run ~{total_steps / rate / 60:.0f} min", flush=True)
            if args.max_steps and step >= args.max_steps:
                done = True
                break
        log(f"epoch {epoch + 1}/{args.epochs} loss~{running / max(1, seen):.3f}  {time.time() - t0:.0f}s", flush=True)
        if done:
            break

    loader.shutdown(cancel_futures=True)
    if main_process:
        args.out_dir.mkdir(parents=True)
        torch.save(net.state_dict(), args.out_dir / "unet.pt")
        shutil.copy(NOTEBOOK, args.out_dir / NOTEBOOK.name)
        (args.out_dir / "train_args.json").write_text(
            json.dumps({**{k: str(v) for k, v in vars(args).items()}, "gpus": world}, indent=1))
        log(f"Saved {args.out_dir / 'unet.pt'} after {step:,} steps, {time.time() - t0:.0f}s of training", flush=True)
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
