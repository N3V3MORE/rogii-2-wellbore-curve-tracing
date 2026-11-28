"""Train a U-Net that finds curve pixels, tags which curve each belongs to, and predicts their direction.

Outputs per pixel (11 channels):
  0      curve logit (same task as the organizer's model)
  1..8   embedding: pixels of the same curve get close vectors, different curves far apart
         (discriminative loss, De Brabandere et al. 2017, as used by LaneNet for lane instances)
  9..10  direction as (cos 2a, sin 2a), so a line and its reverse are the same
The encoder and decoder start from an existing organizer-style unet.pt (--init), so only the new heads start
from scratch. Several GPUs: `torchrun --nproc_per_node=N train_inst.py ...` (each takes a share of every batch).
"""

import argparse
import json
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

import instance_data as D

ROOT = Path(__file__).resolve().parent
EMB = 8
OUT = 1 + EMB + 2


def build_model():
    import torch.nn as nn
    import torch.nn.functional as F
    import torch

    def block(i, o):
        return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True),
                             nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True))

    class UNet(nn.Module):
        """The organizer's U-Net with OUT output channels."""

        def __init__(s, ch=(16, 32, 64, 128, 192), out=OUT):
            super().__init__()
            s.enc = nn.ModuleList([block(3, ch[0])] + [block(ch[k], ch[k + 1]) for k in range(len(ch) - 1)])
            s.dec = nn.ModuleList([block(ch[k + 1] + ch[k], ch[k]) for k in range(len(ch) - 1)])
            s.out = nn.Conv2d(ch[0], out, 1)

        def forward(s, x):
            x = (x - 0.5) / 0.5
            f = []
            for k, e in enumerate(s.enc):
                x = e(x if k == 0 else F.max_pool2d(x, 2))
                f.append(x)
            x = f[-1]
            for k in range(len(s.dec) - 1, -1, -1):
                x = F.interpolate(x, size=f[k].shape[-2:], mode="bilinear", align_corners=False)
                x = s.dec[k](torch.cat([x, f[k]], 1))
            return s.out(x)

    return UNet()


def warm_start(net, path):
    """Copy encoder/decoder from a 1-output unet.pt; its output layer becomes channel 0."""
    import torch

    state = torch.load(path, map_location="cpu", weights_only=True)
    own = net.state_dict()
    for k, v in state.items():
        if k == "out.weight":
            own[k][:1] = v
        elif k == "out.bias":
            own[k][:1] = v
        elif k in own and own[k].shape == v.shape:
            own[k] = v
    net.load_state_dict(own)


def instance_losses(emb, ids, delta_v=0.5, delta_d=1.5):
    """Discriminative loss over every curve instance of every crop in the batch (vectorised)."""
    import torch

    B, E, H, W = emb.shape
    valid = (ids > 0) & (ids < D.OVERLAP)
    if not valid.any():
        z = emb.sum() * 0
        return z, z, z
    e = emb.permute(0, 2, 3, 1)[valid].float()  # N x E
    b = torch.arange(B, device=emb.device).view(B, 1, 1).expand(B, H, W)[valid]
    gid = b * 256 + ids[valid].long()
    uniq, inv = torch.unique(gid, return_inverse=True)
    K = len(uniq)
    counts = torch.bincount(inv, minlength=K).float().clamp_min(1)
    mu = torch.zeros(K, E, device=emb.device).index_add_(0, inv, e) / counts[:, None]
    d = (e - mu[inv]).norm(dim=1)
    pull_px = torch.relu(d - delta_v) ** 2
    pull = (torch.zeros(K, device=emb.device).index_add_(0, inv, pull_px) / counts).mean()
    img = uniq // 256
    same = (img[:, None] == img[None, :]) & ~torch.eye(K, dtype=torch.bool, device=emb.device)
    if same.any():
        dist = torch.cdist(mu, mu)
        push = (torch.relu(2 * delta_d - dist) ** 2)[same].mean()
    else:
        push = mu.sum() * 0
    reg = mu.norm(dim=1).mean()
    return pull, push, reg


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--batches", default=",".join(f"b{k:02d}" for k in range(1, 12)))
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--init", type=Path, help="unet.pt to warm-start the encoder and decoder from.")
    parser.add_argument("--crops", type=int, default=32)
    parser.add_argument("--positive", type=int, default=28)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=4e-3)
    parser.add_argument("--w-emb", type=float, default=1.0)
    parser.add_argument("--w-dir", type=float, default=1.0)
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--workers", type=int, default=28)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--cut-only", action="store_true")
    args = parser.parse_args()

    batches = [b.strip() for b in args.batches.split(",") if b.strip()]
    if "b12" in batches:
        parser.error("b12 is the validation batch and must not be trained on.")
    if args.out_dir.exists() and not args.cut_only:
        parser.error(f"Output folder already exists: {args.out_dir}")
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if world > 1:
        tag = f"c{args.crops}_p{args.positive}_s{args.seed}"
        missing = [b for b in batches if not (args.cache_dir / f"inst_{b}_{tag}_a.npy").is_file()]
        if missing:
            parser.error(f"Run --cut-only first; no cached crops for {', '.join(missing)}.")

    started = time.time()
    parts = [D.cut_batch(b, args.data_dir, args.cache_dir, args.crops, args.positive, args.workers, args.seed)
             for b in batches]
    sizes = [len(p[0]) for p in parts]
    total = sum(sizes)
    print(f"Crops ready: {total:,} from {len(batches)} batches in {time.time() - started:.0f}s", flush=True)
    if args.cut_only:
        return 0

    import torch
    import torch.distributed as dist
    import torch.nn.functional as F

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
    starts = np.cumsum([0] + sizes)

    def gather(idx):
        out = [[], [], []]
        for k, arrays in enumerate(parts):
            lo, hi = np.searchsorted(idx, [starts[k], starts[k + 1]])
            if hi > lo:
                sel = idx[lo:hi] - starts[k]
                for j in range(3):
                    out[j].append(arrays[j][sel])
        return [np.concatenate(o) for o in out]

    dev = f"cuda:{local_rank}"
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = True
    amp = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    net = build_model()
    if args.init:
        warm_start(net, args.init)
    net = net.to(dev).to(memory_format=torch.channels_last)
    model = torch.nn.parallel.DistributedDataParallel(net, device_ids=[local_rank]) if world > 1 else net
    steps_per_epoch = total // BS
    total_steps = max(1, args.epochs * steps_per_epoch)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=total_steps, pct_start=0.15)
    pos_weight = torch.tensor(4.0, device=dev)
    deg2rad = np.pi / 180

    rng = np.random.default_rng(args.seed)
    augment = np.random.default_rng(args.seed + 1 + rank)
    loader = ThreadPoolExecutor(max_workers=1)
    step, t0 = 0, time.time()
    log(f"Training: {total:,} crops, batch {BS} ({per_gpu} x {world} GPU), {steps_per_epoch:,} steps/epoch, "
        f"{args.epochs} epochs", flush=True)
    done = False
    for epoch in range(args.epochs):
        model.train()
        perm = rng.permutation(total)
        plan = [np.sort(perm[b * BS:(b + 1) * BS][rank * per_gpu:(rank + 1) * per_gpu]) for b in range(steps_per_epoch)]
        sums = np.zeros(5)
        seen = 0
        pending = loader.submit(gather, plan[0])
        for b in range(steps_per_epoch):
            xb, ib, ab = pending.result()
            if b + 1 < steps_per_epoch:
                pending = loader.submit(gather, plan[b + 1])
            x = torch.from_numpy(xb).pin_memory().to(dev, non_blocking=True).permute(0, 3, 1, 2).float() / 255
            ids = torch.from_numpy(ib).pin_memory().to(dev, non_blocking=True).long()
            ang = torch.from_numpy(ab).pin_memory().to(dev, non_blocking=True).float()
            has_dir = (ang < D.NO_ANGLE) & (ids > 0) & (ids < D.OVERLAP)
            theta = ang * deg2rad
            target_dir = torch.stack([torch.cos(2 * theta), torch.sin(2 * theta)], 1)
            flip_x, flip_y = augment.random() < .5, augment.random() < .5
            if flip_x:
                x, ids, target_dir, has_dir = x.flip(3), ids.flip(2), target_dir.flip(3), has_dir.flip(2)
            if flip_y:
                x, ids, target_dir, has_dir = x.flip(2), ids.flip(1), target_dir.flip(2), has_dir.flip(1)
            if flip_x != flip_y:  # one mirror turns angle a into 180 - a: sin(2a) changes sign
                target_dir = target_dir * torch.tensor([1.0, -1.0], device=dev).view(1, 2, 1, 1)
            x = (x * (0.85 + 0.3 * torch.rand(len(x), 1, 1, 1, device=dev))).clamp_(0, 1)
            x = x.contiguous(memory_format=torch.channels_last)
            with torch.autocast("cuda", dtype=amp):
                out = model(x)
            out = out.float()
            seg_logit, emb, dir_pred = out[:, :1], out[:, 1:1 + EMB], torch.tanh(out[:, 1 + EMB:])
            y = (ids > 0).float().unsqueeze(1)
            p = torch.sigmoid(seg_logit)
            dice = 1 - (2 * (p * y).sum((1, 2, 3)) + 1) / (p.sum((1, 2, 3)) + y.sum((1, 2, 3)) + 1)
            seg_loss = F.binary_cross_entropy_with_logits(seg_logit, y, pos_weight=pos_weight) + dice.mean()
            pull, push, reg = instance_losses(emb, ids)
            emb_loss = pull + push + 0.001 * reg
            m = has_dir.unsqueeze(1).float()
            dir_loss = ((dir_pred - target_dir).abs() * m).sum() / m.sum().clamp_min(1) / 2
            loss = seg_loss + args.w_emb * emb_loss + args.w_dir * dir_loss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            step += 1
            if b % 50 == 0:
                sums += [loss.item(), seg_loss.item(), pull.item(), push.item(), dir_loss.item()]
                seen += 1
            if step % 250 == 0:
                rate = step / (time.time() - t0)
                log(f"step {step:,}/{total_steps:,}  {rate:.1f} steps/s  full run ~{total_steps / rate / 60:.0f} min",
                    flush=True)
            if args.max_steps and step >= args.max_steps:
                done = True
                break
        s = sums / max(1, seen)
        log(f"epoch {epoch + 1}/{args.epochs} loss {s[0]:.3f} (seg {s[1]:.3f} pull {s[2]:.3f} push {s[3]:.3f} "
            f"dir {s[4]:.3f})  {time.time() - t0:.0f}s", flush=True)
        if done:
            break

    loader.shutdown(cancel_futures=True)
    if main_process:
        args.out_dir.mkdir(parents=True)
        torch.save(net.state_dict(), args.out_dir / "unet_inst.pt")
        (args.out_dir / "train_args.json").write_text(
            json.dumps({**{k: str(v) for k, v in vars(args).items()}, "gpus": world, "outputs": OUT}, indent=1))
        log(f"Saved {args.out_dir / 'unet_inst.pt'} after {step:,} steps", flush=True)
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
