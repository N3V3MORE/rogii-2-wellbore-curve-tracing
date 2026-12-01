"""Build a submission (or a scored validation run) from scans in one command.

Stages, each skipped when its output already exists, so an interrupted build can be started again:
  1. trace   run_inst.py in single-pass mode: the line model on the GPU and, per well, every linker of the pool as
             soon as that well is saved. The scan list is split over k = GPUs x --procs-per-gpu processes that share
             the GPUs; the biggest TIFFs are dealt out first (header size only) so the parts finish together. With
             --filter-features run_inst also writes each well's filter features while the well is in hand.
  2. merge   the parts' pooled candidates into one file, and the parts' filter features into one parquet
  3. filter  candidate_filter.py apply with the trained filter. The separate features pass is only a fallback for
             work folders whose parts were made before in-line features existed.
  4. pack    with --template: submission.csv inside a zip in template order, then check_submission.py
     score   with --truth: the official score of the filtered curves (for validation sets)

  python build_submission.py --scans SCANS.txt --work DIR --model-dir models/inst_v2 \
      --link-model models/link_solver_v2.pkl --filter models/filter_pool5.pkl \
      [--template data/sample_submission.csv] [--truth data/train_curves_b12.csv] \
      [--gpus 0,1] [--procs-per-gpu 3] [--workers 60] [--threshold 0.1] [--nms 0.3] [--plan-only]

SCANS.txt holds one scan path per line. The CPU count, memory and GPUs are read from the container (CPU affinity
and cgroup limits, /proc/meminfo, nvidia-smi), not taken from the host, so a rented container uses its real cores
and every visible GPU. --plan-only prints that resource plan and stops before doing any work.
The pool (group15, group10, group25, organizer, solver) and the filter setting are the ones validated on
2026-11-28: 0.756 dev / 0.782 fresh.
"""

import argparse
import ctypes
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = sys.executable
DEFAULT_ROOT = "/"


# ----------------------------------------------------------------------------------------------------------------
# what this machine really offers (a container reports the host's CPUs and memory unless the cgroup limits are read)

def _read_text(path):
    try:
        return Path(path).read_text().strip()
    except (OSError, UnicodeDecodeError):
        return None


def _read_int(path):
    text = _read_text(path)
    if text is None:
        return None
    try:
        return int(text)
    except ValueError:
        return None


def _cpus_from_cgroup_v2(root):
    fields = (_read_text(Path(root) / "sys/fs/cgroup/cpu.max") or "").split()
    if len(fields) != 2 or fields[0] == "max":
        return None
    try:
        quota, period = int(fields[0]), int(fields[1])
    except ValueError:
        return None
    if quota <= 0 or period <= 0:
        return None
    return max(1, -(-quota // period))


def _cpus_from_cgroup_v1(root):
    base = Path(root) / "sys/fs/cgroup/cpu"
    quota = _read_int(base / "cpu.cfs_quota_us")
    period = _read_int(base / "cpu.cfs_period_us")
    if quota is None or period is None or quota <= 0 or period <= 0:
        return None
    return max(1, -(-quota // period))


def available_cpus(root=DEFAULT_ROOT):
    """(count, source) of the CPUs this process may use: the smallest of os.cpu_count(), the affinity mask and the
    cgroup quota (v2 cpu.max, then v1 cpu.cfs_*). Missing or unlimited files are ignored; on Windows only
    os.cpu_count() exists. root is for tests: point it at a fake cgroup tree."""
    limits = []
    count = os.cpu_count()
    if count:
        limits.append((count, "os.cpu_count()"))
    try:
        affinity = len(os.sched_getaffinity(0))
    except (AttributeError, OSError, NotImplementedError):
        affinity = None
    if affinity:
        limits.append((affinity, "sched_getaffinity"))
    quota = _cpus_from_cgroup_v2(root)
    if quota:
        limits.append((quota, "cgroup v2 cpu.max"))
    quota = _cpus_from_cgroup_v1(root)
    if quota:
        limits.append((quota, "cgroup v1 cpu quota"))
    if not limits:
        return 1, "no source (assuming 1)"
    return min(limits, key=lambda item: item[0])


def _meminfo_available(root):
    text = _read_text(Path(root) / "proc/meminfo")
    if not text:
        return None
    for line in text.splitlines():
        if line.startswith("MemAvailable:"):
            fields = line.split()
            try:
                return int(fields[1]) * 1024  # kB
            except (IndexError, ValueError):
                return None
    return None


def _cgroup_v2_memory(root):
    maximum = _read_text(Path(root) / "sys/fs/cgroup/memory.max")
    if not maximum or maximum == "max":
        return None
    current = _read_int(Path(root) / "sys/fs/cgroup/memory.current")
    try:
        limit = int(maximum)
    except ValueError:
        return None
    if current is None or limit <= 0:
        return None
    return max(0, limit - current)


def _cgroup_v1_memory(root):
    base = Path(root) / "sys/fs/cgroup/memory"
    limit = _read_int(base / "memory.limit_in_bytes")
    current = _read_int(base / "memory.usage_in_bytes")
    if limit is None or current is None or limit <= 0 or limit > 2**60:
        return None
    return max(0, limit - current)


def _windows_available_memory():
    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

    status = MEMORYSTATUSEX()
    status.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        return None
    return int(status.ullAvailPhys)


def available_memory(root=DEFAULT_ROOT):
    """(bytes, source) of memory this process may use: the smallest of /proc/meminfo MemAvailable, the cgroup v2
    limit and the cgroup v1 limit. On Windows, GlobalMemoryStatusEx when no fake root is given. Returns
    (None, None) when nothing can be read, and the build then runs without memory gating."""
    limits = []
    value = _meminfo_available(root)
    if value is not None:
        limits.append((value, "/proc/meminfo MemAvailable"))
    value = _cgroup_v2_memory(root)
    if value is not None:
        limits.append((value, "cgroup v2 memory.max"))
    value = _cgroup_v1_memory(root)
    if value is not None:
        limits.append((value, "cgroup v1 memory.limit_in_bytes"))
    if not limits and os.name == "nt" and Path(root) == Path(DEFAULT_ROOT):
        value = _windows_available_memory()
        if value is not None:
            limits.append((value, "GlobalMemoryStatusEx"))
    if not limits:
        return None, None
    return min(limits, key=lambda item: item[0])


def detect_gpus(override=None):
    """GPU ids to use: --gpus, else CUDA_VISIBLE_DEVICES when set, else the GPUs nvidia-smi lists."""
    if override:
        ids = [part.strip() for part in override.split(",") if part.strip()]
        if not ids:
            raise SystemExit("--gpus needs at least one id, e.g. --gpus 0,1")
        return ids
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is not None:
        return [part.strip() for part in visible.split(",") if part.strip()]
    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return []
    if out.returncode != 0:
        return []
    count = sum(1 for line in out.stdout.splitlines() if line.startswith("GPU ") and ":" in line)
    return [str(i) for i in range(count)]


# ----------------------------------------------------------------------------------------------------------------
# resource plan: parts, workers per part and the memory budget each part's worker jobs may use

def make_plan(n_scans, gpus, procs_per_gpu, gpu_procs, workers, cpus, memory_bytes,
              gpu_proc_reserve_gb=12.0, idle_worker_gb=1.0, spare_gb=4.0, no_mem_gating=False):
    """Parts, workers per part and memory budget per part, from the detected resources and the flags."""
    notes = []
    n_gpus = len(gpus)
    if gpu_procs is not None:
        raw_k = gpu_procs
        why = "total from the deprecated --gpu-procs"
        notes.append("--gpu-procs is deprecated: it sets the TOTAL number of GPU processes; use --procs-per-gpu")
    elif n_gpus:
        raw_k = n_gpus * procs_per_gpu
        why = f"{n_gpus} GPU(s) x {procs_per_gpu}"
    else:
        raw_k = 1
        why = "no GPU: one part"
    k = max(1, min(raw_k, n_scans))
    parts_note = f"{k} ({why})"
    if k != raw_k:
        parts_note += f", limited from {raw_k} to the {n_scans} scan(s)"
    if workers is not None:
        total_workers = workers
        if total_workers < k:
            total_workers = k
            notes.append(f"--workers {workers} is below the {k} parts: using {k}, one worker per part")
    else:
        total_workers = max(cpus - k, k)
    share, extra = divmod(total_workers, k)
    workers_per_part = [share + (1 if part < extra else 0) for part in range(k)]
    budget_per_part = None
    budget_note = None
    budget_error = None
    if no_mem_gating:
        budget_note = "off (--no-mem-gating)"
    elif memory_bytes is None:
        budget_note = "not gated: no memory source could be read"
    else:
        total_budget = (memory_bytes / 2**30 - k * float(gpu_proc_reserve_gb)
                        - total_workers * float(idle_worker_gb) - float(spare_gb))
        if total_budget <= 0:
            budget_error = (f"memory budget is {total_budget:.1f} GB after reserving "
                            f"{k} x {gpu_proc_reserve_gb:g} GB for GPU processes, "
                            f"{total_workers} x {idle_worker_gb:g} GB for idle workers and {spare_gb:g} GB spare: "
                            f"use fewer --workers or --procs-per-gpu, or --no-mem-gating")
        else:
            budget_per_part = total_budget / k
    return {"gpus": list(gpus), "n_gpus": n_gpus, "k": k, "parts_note": parts_note,
            "total_workers": total_workers, "workers_per_part": workers_per_part,
            "budget_per_part_gb": budget_per_part, "budget_note": budget_note, "budget_error": budget_error,
            "notes": notes}


def print_plan(plan, cpus, cpu_source, memory_bytes, memory_source):
    print("[resource plan]", flush=True)
    print(f"  CPUs: {cpus} (limited by {cpu_source})", flush=True)
    if memory_bytes is None:
        print("  memory: unknown, no source could be read: no memory gating", flush=True)
    else:
        print(f"  memory: {memory_bytes / 2**30:.1f} GB available ({memory_source})", flush=True)
    if plan["gpus"]:
        print(f"  GPUs: {', '.join(plan['gpus'])} ({len(plan['gpus'])} found)", flush=True)
    else:
        print("  GPUs: none found", flush=True)
    print(f"  parts: {plan['parts_note']}", flush=True)
    print(f"  workers: {plan['total_workers']} total, per part {plan['workers_per_part']}", flush=True)
    if plan["budget_per_part_gb"] is not None:
        print(f"  memory budget: {plan['budget_per_part_gb']:.1f} GB per part (--mem-budget-gb)", flush=True)
    elif plan["budget_error"]:
        print(f"  memory budget: TOO LOW. {plan['budget_error']}", flush=True)
    else:
        print(f"  memory budget: {plan['budget_note']}", flush=True)
    for note in plan["notes"]:
        print(f"  note: {note}", flush=True)


# ----------------------------------------------------------------------------------------------------------------
# splitting the scans: big wells first, dealt round-robin, so all parts take about the same time

def scan_pixels(path):
    """Pixel count straight from the TIFF header (no decode)."""
    from PIL import Image

    Image.MAX_IMAGE_PIXELS = None
    try:
        with Image.open(path) as image:
            width, height = image.size
    except OSError as error:
        raise SystemExit(f"cannot read the TIFF header of {path}: {error}")
    return int(width) * int(height)


def scan_order(scans):
    """Scans sorted by pixel count, biggest first; equal sizes keep their original order (stable sort)."""
    sizes = {scan: scan_pixels(scan) for scan in scans}
    return sorted(scans, key=lambda scan: -sizes[scan])


def split_scans(ordered, k):
    """Deal the ordered scans round-robin (part i takes ordered[i::k]): every part gets a similar mix, biggest
    first inside each part."""
    return [list(ordered[part::k]) for part in range(k)]


def parts_meta(k, gpus, part_scans):
    """What work/parts.json records, so a restart can tell whether the part files on disk belong to this split."""
    return {"k": k, "gpu_ids": list(gpus),
            "gpu_per_part": [gpus[part % len(gpus)] if gpus else None for part in range(k)],
            "parts": [[str(scan) for scan in part] for part in part_scans]}


def check_parts_meta(path, meta):
    """Stop instead of mixing part files made with a different number of parts or a different scan split."""
    if not path.is_file():
        return
    try:
        old = json.loads(path.read_text())
    except ValueError:
        raise SystemExit(f"{path} is not valid JSON; delete it and the part files to start over")
    if old.get("k") != meta["k"] or old.get("parts") != meta["parts"]:
        raise SystemExit(
            f"{path} was written by a run with a different split ({old.get('k')} parts instead of {meta['k']}, "
            f"or other scans per part); the part files must not be mixed. Delete {path.parent}/part* and {path} "
            f"to start over.")


# ----------------------------------------------------------------------------------------------------------------
# in-line filter features: merge the parts' parquet files and never lose a well that has curves

def part_feature_files(work):
    """The part feature files on disk, in part-number order (any k, so an older work folder also works)."""
    found = []
    for path in work.glob("part*_features.parquet"):
        middle = path.name[len("part"):-len("_features.parquet")]
        if middle.isdigit():
            found.append((int(middle), path))
    return [path for _, path in sorted(found)]


def _has_curves(cell):
    """True when a pool 'curves' cell holds at least one curve."""
    if not isinstance(cell, str) or not cell.strip():
        return False
    try:
        curves = json.loads(cell)
    except ValueError:
        return True  # unreadable: treat it as holding curves, so a missing well is still reported
    return bool(curves)


def merge_part_features(paths, wells, pool_path, out_path):
    """Merge the parts' feature parquet files into out_path in wells.txt order (stable inside a well) and check
    that every well whose pool cell holds a curve has features. Stops with an error naming the wells otherwise."""
    import pandas as pd

    frames = [pd.read_parquet(path) for path in paths]
    frame = pd.concat(frames, ignore_index=True)
    order = {well: index for index, well in enumerate(wells)}
    frame["_order"] = frame["well"].map(order)
    unknown = sorted(frame.loc[frame["_order"].isna(), "well"].astype(str).unique())
    if unknown:
        raise SystemExit(f"the part features hold wells outside wells.txt: {', '.join(unknown[:10])}")
    frame = frame.sort_values("_order", kind="stable").drop(columns="_order").reset_index(drop=True)

    pool = pd.read_csv(pool_path, dtype=str).set_index("id")["curves"]
    if not pool.index.is_unique:
        raise SystemExit(f"{pool_path} has duplicate well ids; delete it and the part files to rebuild")
    have = set(frame["well"].astype(str))
    missing = [well for well in wells if well in pool.index and _has_curves(pool[well]) and well not in have]
    if missing:
        shown = ", ".join(missing[:50]) + (f" and {len(missing) - 50} more" if len(missing) > 50 else "")
        raise SystemExit(
            f"{len(missing)} well(s) have curves in {pool_path.name} but no filter features: {shown}. "
            f"See {pool_path.parent}/part*.log. Delete {pool_path.parent}/part*_features.parquet to rebuild the "
            f"features in a separate pass.")
    temporary = out_path.with_name(out_path.name + ".tmp.parquet")
    frame.to_parquet(temporary)
    os.replace(temporary, out_path)
    print(f"merged filter features: {len(frame):,} pieces from {len(have)} wells -> {out_path}", flush=True)


# ----------------------------------------------------------------------------------------------------------------
# running the stages

def linker_spec(link_model):
    return {
        "group15": {"touch_emb": 1.5},
        "group10": {"touch_emb": 1.0},
        "group25": {"touch_emb": 2.5},
        "organizer": {"mode": "organizer"},
        "solver": {"mode": "solver", "link_model": str(link_model)},
    }


def run(cmd, log=None):
    print("  $ " + " ".join(str(c) for c in cmd), flush=True)
    if log is None:
        subprocess.run([str(c) for c in cmd], check=True, cwd=ROOT)
    else:
        with open(log, "w") as fh:
            subprocess.run([str(c) for c in cmd], check=True, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT)


def stage(name, started):
    print(f"[{time.time() - started:6.0f}s] {name}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scans", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True, help="Folder for caches, logs and outputs of this build.")
    parser.add_argument("--model-dir", type=Path, default=ROOT / "models" / "inst_v2")
    parser.add_argument("--link-model", type=Path, default=ROOT / "models" / "link_solver_v2.pkl")
    parser.add_argument("--filter", type=Path, default=ROOT / "models" / "filter_pool5.pkl")
    parser.add_argument("--baseline-dir", type=Path, default=ROOT / "data" / "baseline")
    parser.add_argument("--template", type=Path, help="sample_submission.csv: write and check the upload zip.")
    parser.add_argument("--truth", type=Path, help="Labels csv: print the official score of the result.")
    parser.add_argument("--gpus", type=str, default=None,
                        help="GPU ids to use, comma separated, e.g. 0,1 (default: CUDA_VISIBLE_DEVICES, else "
                             "every GPU nvidia-smi lists).")
    parser.add_argument("--procs-per-gpu", type=int, default=3,
                        help="GPU processes per graphics card (default 3).")
    parser.add_argument("--gpu-procs", type=int, default=None,
                        help="Deprecated: the TOTAL number of GPU processes (overrides --procs-per-gpu).")
    parser.add_argument("--workers", type=int, default=None,
                        help="Total CPU worker processes (default: the usable CPUs minus one per GPU process).")
    parser.add_argument("--gpu-proc-reserve-gb", type=float, default=12.0,
                        help="Memory kept aside for each GPU process (default 12 GB).")
    parser.add_argument("--idle-worker-gb", type=float, default=1.0,
                        help="Memory kept aside for each CPU worker (default 1.0 GB).")
    parser.add_argument("--spare-gb", type=float, default=4.0, help="Memory kept spare (default 4 GB).")
    parser.add_argument("--no-mem-gating", action="store_true", help="Do not pass a memory budget to the parts.")
    parser.add_argument("--bytes-per-pixel", type=float, default=16.0,
                        help="run_inst's estimate of the memory one image pixel needs (default 16).")
    parser.add_argument("--plan-only", action="store_true",
                        help="Print the resource plan and stop before doing any work.")
    parser.add_argument("--threshold", type=float, default=0.1)
    parser.add_argument("--nms", type=float, default=0.3)
    args = parser.parse_args()
    if args.procs_per_gpu < 1:
        parser.error("--procs-per-gpu must be at least 1")
    if args.gpu_procs is not None and args.gpu_procs < 1:
        parser.error("--gpu-procs must be at least 1")

    started = time.time()
    scans = [Path(line.strip()).resolve() for line in args.scans.read_text().splitlines() if line.strip()]
    if not scans:
        parser.error(f"no scans in {args.scans}")
    wells = [scan.stem for scan in scans]
    if len(set(wells)) != len(wells):
        parser.error("two scans have the same well id")
    work = args.work.resolve()
    cache = work / "cache"

    # counts come from the container, not the host that the runtime reports
    cpus, cpu_source = available_cpus()
    memory_bytes, memory_source = available_memory()
    gpus = detect_gpus(args.gpus)
    plan = make_plan(len(scans), gpus, args.procs_per_gpu, args.gpu_procs, args.workers, cpus, memory_bytes,
                     args.gpu_proc_reserve_gb, args.idle_worker_gb, args.spare_gb, args.no_mem_gating)
    print_plan(plan, cpus, cpu_source, memory_bytes, memory_source)
    if args.plan_only:
        return 0
    if plan["budget_error"]:
        raise SystemExit(plan["budget_error"])

    import pandas as pd

    work.mkdir(parents=True, exist_ok=True)
    scan_dirs = {scan.parent for scan in scans}
    for path in (args.model_dir / "unet_inst.pt", args.link_model, args.filter):
        if not path.is_file():
            parser.error(f"file not found: {path}")
    # wells.txt stays in the user's scan order: every final output is built from it
    (work / "wells.txt").write_text("\n".join(wells) + "\n")
    spec_path = work / "linkers.json"
    spec_path.write_text(json.dumps(linker_spec(args.link_model.resolve()), indent=1))
    names = list(linker_spec(args.link_model))

    # 1. trace: the model and all linkers, one pass per well
    pool_path = work / "pool.csv"
    if not pool_path.is_file():
        k = plan["k"]
        todo = [scan for scan in scans
                if not (cache / f"{scan.stem}.png").is_file() or not (cache / f"{scan.stem}.npz").is_file()]
        if todo and not gpus:
            raise SystemExit(
                f"no GPU found but {len(todo)} of {len(scans)} wells are not cached yet "
                f"({', '.join(scan.stem for scan in todo[:10])}{', ...' if len(todo) > 10 else ''}). "
                f"Set --gpus or CUDA_VISIBLE_DEVICES, or put the cached wells in --work first.")
        part_scans = split_scans(scan_order(scans), k)
        meta = parts_meta(k, gpus, part_scans)
        meta_path = work / "parts.json"
        existing_pools = [f"part{part}_pool.csv" for part in range(k)
                          if (work / f"part{part}_pool.csv").is_file()]
        if existing_pools and not meta_path.is_file():
            raise SystemExit(f"found {', '.join(existing_pools)} in {work} but no parts.json: they may come from "
                             f"a different split. Delete them to rebuild.")
        check_parts_meta(meta_path, meta)
        meta_path.write_text(json.dumps(meta, indent=1))
        stage(f"trace: {len(scans)} wells, {k} part(s), GPUs {', '.join(gpus) if gpus else 'none'}", started)
        procs = []
        for part in range(k):
            if (work / f"part{part}_pool.csv").is_file():
                continue
            prefix = work / f"part{part}"
            for name in names + ["pool"]:  # leftovers of an interrupted part: run_inst refuses to overwrite
                for suffix in ("", ".params.json"):
                    (work / f"part{part}_{name}.csv{suffix}").unlink(missing_ok=True)
            for suffix in ("", ".params.json"):
                (work / f"part{part}_features.parquet{suffix}").unlink(missing_ok=True)
            part_list = work / f"part{part}_scans.txt"
            part_list.write_text("".join(f"{scan}\n" for scan in part_scans[part]))
            cmd = [PY, "run_inst.py", "--scan-list", part_list, "--output", f"{prefix}.csv", "--cache-dir", cache,
                   "--model-dir", args.model_dir, "--reuse-prob", "--workers", plan["workers_per_part"][part],
                   "--linkers", spec_path, "--baseline-dir", args.baseline_dir, "--filter-features",
                   "--bytes-per-pixel", args.bytes_per_pixel]
            if plan["budget_per_part_gb"] is not None:
                cmd += ["--mem-budget-gb", f"{plan['budget_per_part_gb']:.3f}"]
            env = dict(os.environ)
            if gpus:
                env["CUDA_VISIBLE_DEVICES"] = gpus[part % len(gpus)]
            log_path = work / f"part{part}.log"
            print(f"  part{part}: GPU {env.get('CUDA_VISIBLE_DEVICES', '-')}, "
                  f"workers {plan['workers_per_part'][part]}, {len(part_scans[part])} wells, log {log_path.name}",
                  flush=True)
            log = open(log_path, "w")
            log.write(" ".join(str(c) for c in cmd) + "\n")
            log.flush()
            procs.append((part, log, subprocess.Popen([str(c) for c in cmd], cwd=ROOT, stdout=log,
                                                      stderr=subprocess.STDOUT, env=env)))
        failed = [part for part, log, process in procs if process.wait() != 0]
        for _, log, _ in procs:
            log.close()
        if failed:
            print(f"trace failed in part(s) {failed}; see {work}/part*.log")
            return 1
        missing_parts = [part for part in range(k) if not (work / f"part{part}_pool.csv").is_file()]
        if missing_parts:
            print(f"part(s) {missing_parts} wrote no pool file; see {work}/part*.log")
            return 1
        # 2. merge the pools (the features are merged once, below, in wells.txt order)
        frames = [pd.read_csv(work / f"part{part}_pool.csv", dtype=str) for part in range(k)]
        merged = pd.concat(frames).set_index("id").reindex(wells).reset_index()
        missing = int(merged["curves"].isna().sum())
        if missing:
            print(f"{missing} wells have no traced candidates; see {work}/part*.log")
            return 1
        temporary = pool_path.with_name(pool_path.name + ".tmp")
        merged.to_csv(temporary, index=False)
        os.replace(temporary, pool_path)
    stage(f"pool ready: {pool_path}", started)

    # 3. filter
    features = work / "features.parquet"
    final = work / "final.csv"
    if not final.is_file():
        if not features.is_file():
            part_files = part_feature_files(work)
            if part_files:  # made in-line by the parts: merge them, then check no well lost its curves
                stage(f"merge filter features from {len(part_files)} part(s)", started)
                merge_part_features(part_files, wells, pool_path, features)
            else:  # older work folder without in-line features: build them in a separate pass
                if len(scan_dirs) != 1:
                    parser.error("all scans must be in one folder for the filter step (link them into one folder)")
                cmd = [PY, "candidate_filter.py", "features", "--wells", work / "wells.txt",
                       "--candidates", pool_path, "--cache", cache, "--scan-dir", next(iter(scan_dirs)),
                       "--out", features, "--workers", plan["total_workers"]]
                run(cmd, work / "features.log")
            stage("filter features ready", started)
        run([PY, "candidate_filter.py", "apply", "--wells", work / "wells.txt", "--candidates", pool_path,
             "--features", features, "--model", args.filter, "--threshold", args.threshold, "--nms", args.nms,
             "--out", final, "--workers", min(plan["total_workers"], 40)], work / "apply.log")
    stage(f"filtered curves ready: {final}", started)

    # 4. score and/or pack
    if args.truth:
        cmd = [PY, "score_local.py", args.truth, final]
        for well in wells:
            cmd += ["--well-id", well]
        out = subprocess.run([str(c) for c in cmd], cwd=ROOT, capture_output=True, text=True)
        print((out.stdout or out.stderr).strip().splitlines()[0])
    if args.template:
        import csv
        import io
        import zipfile

        ids = list(pd.read_csv(args.template, dtype=str)["id"])
        got = pd.read_csv(final, dtype=str).set_index("id")["curves"].to_dict()
        buffer = io.StringIO()
        writer = csv.writer(buffer)
        writer.writerow(("id", "curves"))
        for well in ids:
            writer.writerow((well, got.get(well, "[]")))
        zip_path = work / "submission.csv.zip"
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("submission.csv", buffer.getvalue())
        stage(f"zip written: {zip_path}", started)
        run([PY, "check_submission.py", zip_path, "--sample", args.template])
    stage("done", started)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
