"""Trace wells with cached U-Net probabilities and CPU curve linking in parallel."""

import argparse
import csv
import io
import json
import multiprocessing
import os
import zipfile
from concurrent.futures import ThreadPoolExecutor
from math import dist, isfinite
from pathlib import Path
from time import perf_counter

NOTEBOOK_NAME = "rogii-baseline-unet-2gpu-local.ipynb"
WEIGHTS_NAME = "unet.pt"
MAX_CURVES = 300
PREFETCH = 2  # scans decoded ahead of the GPU; one RGB scan can be ~500 MB
MAX_PENDING_SAVES = 4  # probability maps waiting to be written
DEFAULT_BASELINE_DIR = Path(__file__).resolve().parent / "data" / "baseline"

_WORKER = {}


def _ink_length(curve: list) -> float:
    """Measure traced ink in source pixels without counting gaps between fragments."""
    return sum(
        dist(start, end)
        for start, end in zip(curve, curve[1:])
        if start is not None and end is not None
    )


def _link_well(job: tuple) -> tuple:
    """Worker: re-open the scan and its cached probability map, then trace and link curves."""
    well_id, scan_path, prob_path = job
    import numpy as np
    from PIL import Image

    with Image.open(scan_path) as source:
        image = np.asarray(source.convert("RGB"))
    with Image.open(prob_path) as source:
        probability = np.asarray(source)
    mask = probability >= _WORKER["threshold"]
    curves = _WORKER["curves_from_mask"](mask, image)
    curves = _WORKER["filter_short_curves"](curves, _WORKER["min_ink_length"])
    if len(curves) > MAX_CURVES:
        curves = sorted(curves, key=_ink_length, reverse=True)[:MAX_CURVES]
    payload = json.dumps(
        [
            [None if point is None else [int(point[0]), int(point[1])] for point in curve]
            for curve in curves
        ],
        separators=(",", ":"),
    )
    return well_id, payload


def _init_worker(baseline_dir: str, linker: str, min_ink_length: float) -> None:
    """Load the organizer notebook on the CPU in every spawn worker; never touch CUDA here."""
    from PIL import Image
    from trace_baseline import filter_short_curves, load_baseline

    Image.MAX_IMAGE_PIXELS = None  # Official well scans can exceed Pillow's default limit.
    namespace = load_baseline(Path(baseline_dir) / NOTEBOOK_NAME)
    if linker == "directional":
        from directional_linker import curves_from_mask
    elif linker == "chain":
        from chain_linker import curves_from_mask
    else:
        curves_from_mask = namespace["curves_from_mask"]
    _WORKER.update(
        threshold=int(namespace["THRESHOLD"] * 255),
        curves_from_mask=curves_from_mask,
        filter_short_curves=filter_short_curves,
        min_ink_length=min_ink_length,
    )


def _load_predict(baseline_dir: Path):
    """Load and warm up the organizer's U-Net exactly like trace_baseline.py does."""
    import numpy as np
    import torch
    from trace_baseline import load_baseline

    device = torch.device("cuda:0")
    print(f"Device: {torch.cuda.get_device_name(device)}", flush=True)
    baseline = load_baseline(baseline_dir / NOTEBOOK_NAME)
    net = baseline["UNet"]().to(device).eval()
    net.load_state_dict(torch.load(baseline_dir / WEIGHTS_NAME, map_location=device, weights_only=True))
    baseline.update(
        nets=[net],
        devices=[device],
        amp=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
    )
    predict = baseline["predict"]
    predict(np.full((2048, 2048, 3), 255, dtype=np.uint8))
    return predict


def _decode_scan(path: Path):
    import numpy as np
    from PIL import Image

    with Image.open(path) as source:
        return np.asarray(source.convert("RGB"))


def _save_probability(path: Path, probability) -> None:
    """Write the uint8 probability map losslessly, replacing the cache atomically."""
    import numpy as np
    from PIL import Image

    temporary = path.with_name(path.name + ".tmp")
    # Level 1 is several times faster than the default and still lossless; the maps are mostly zeros.
    Image.fromarray(np.ascontiguousarray(probability, dtype=np.uint8)).save(
        temporary, format="PNG", compress_level=1
    )
    os.replace(temporary, path)


def _read_template_ids(path: Path) -> list:
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames is None or "id" not in reader.fieldnames:
            raise ValueError("no 'id' column")
        ids = []
        for row in reader:
            well_id = row.get("id")
            if well_id is None:
                raise ValueError("a row has no id")
            ids.append(well_id)
        return ids


def _write_submission_zip(path: Path, template_ids: list, rows: list) -> None:
    """Write one submission.csv inside a zip, in template order, [] for missing wells."""
    curves_by_id = dict(rows)
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(("id", "curves"))
    for well_id in template_ids:
        writer.writerow((well_id, curves_by_id.get(well_id, "[]")))
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("submission.csv", buffer.getvalue())
    print(f"Saved {len(template_ids):,} submission row(s) to {path}")


def main() -> int:
    started = perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scans", type=Path, nargs="*", help="One or more well TIFF paths.")
    parser.add_argument("--scan-list", type=Path, help="A file with one well TIFF path per line.")
    parser.add_argument("--output", type=Path, required=True, help="A new prediction CSV.")
    parser.add_argument(
        "--prob-dir",
        type=Path,
        required=True,
        help="Directory holding one cached <well_id>.png probability map per well.",
    )
    parser.add_argument("--workers", type=int, default=8, help="CPU linking worker processes (default: 8).")
    parser.add_argument(
        "--min-ink-length",
        type=float,
        default=0,
        help="Discard curves with less traced ink than this many source pixels (default: 0).",
    )
    parser.add_argument(
        "--linker",
        choices=("baseline", "directional", "chain"),
        default="baseline",
        help="Curve linker to run in the workers (default: baseline).",
    )
    parser.add_argument(
        "--reuse-prob",
        action="store_true",
        help="Reuse cached probability maps and skip the GPU for wells that already have one.",
    )
    parser.add_argument(
        "--baseline-dir",
        type=Path,
        default=DEFAULT_BASELINE_DIR,
        help="Directory with the organizer notebook and unet.pt (default: data/baseline).",
    )
    parser.add_argument(
        "--zip-template",
        type=Path,
        help="A sample_submission.csv: also write <output stem>.zip with one submission.csv in template order.",
    )
    args = parser.parse_args()

    if args.scans and args.scan_list is not None:
        parser.error("Provide scans either as positional paths or with --scan-list, not both.")
    if not args.scans and args.scan_list is None:
        parser.error("Provide at least one TIFF scan or --scan-list.")
    if args.workers < 1:
        parser.error("--workers must be at least 1.")
    if not isfinite(args.min_ink_length) or args.min_ink_length < 0:
        parser.error("--min-ink-length must be a finite, nonnegative number.")

    if args.scan_list is not None:
        if not args.scan_list.is_file():
            parser.error(f"File not found: {args.scan_list}")
        scans = [
            Path(line.strip()).resolve()
            for line in args.scan_list.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if not scans:
            parser.error(f"No scan paths listed in {args.scan_list}")
    else:
        scans = [scan.resolve() for scan in args.scans]

    if len({scan.stem for scan in scans}) != len(scans):
        parser.error("Each input must have a different well ID.")
    for scan in scans:
        if not scan.is_file():
            parser.error(f"File not found: {scan}")

    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    if not args.output.parent.is_dir():
        parser.error(f"Output directory does not exist: {args.output.parent}")

    baseline_dir = args.baseline_dir.resolve()
    notebook_path = baseline_dir / NOTEBOOK_NAME
    weights_path = baseline_dir / WEIGHTS_NAME
    if not notebook_path.is_file():
        parser.error(f"File not found: {notebook_path}")

    prob_dir = args.prob_dir
    if prob_dir.exists() and not prob_dir.is_dir():
        parser.error(f"--prob-dir is not a directory: {prob_dir}")
    try:
        prob_dir.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        parser.error(f"Cannot create --prob-dir {prob_dir}: {error}")
    prob_dir = prob_dir.resolve()

    template_ids = None
    if args.zip_template is not None:
        if not args.zip_template.is_file():
            parser.error(f"File not found: {args.zip_template}")
        try:
            template_ids = _read_template_ids(args.zip_template)
        except (OSError, csv.Error, KeyError, ValueError) as error:
            parser.error(f"Cannot read template {args.zip_template}: {error}")

    prob_paths = {scan: prob_dir / f"{scan.stem}.png" for scan in scans}
    all_cached = all(path.is_file() for path in prob_paths.values())
    need_gpu = not (args.reuse_prob and all_cached)
    if need_gpu and not weights_path.is_file():
        parser.error(f"File not found: {weights_path}")

    # The pool must exist before this process touches CUDA: a CUDA context does not survive spawn.
    context = multiprocessing.get_context("spawn")
    pool = context.Pool(
        args.workers,
        initializer=_init_worker,
        initargs=(str(baseline_dir), args.linker, args.min_ink_length),
    )
    completed_at = {}
    records = []
    failed = 0
    try:
        predict = None
        if need_gpu:
            import torch

            if not torch.cuda.is_available():
                parser.error("CUDA is required. Check the NVIDIA driver and CUDA-enabled PyTorch.")
            predict = _load_predict(baseline_dir)
        else:
            print("All wells are cached; CUDA and the model are not used.", flush=True)

        from PIL import Image

        Image.MAX_IMAGE_PIXELS = None  # Official well scans can exceed Pillow's default limit.

        def timed_decode(path):
            before = perf_counter()
            image = _decode_scan(path)
            return image, perf_counter() - before

        def failed_record(well_id, stage, error):
            nonlocal failed
            print(f"{well_id}: {stage} failed ({type(error).__name__}: {error}); writing [].", flush=True)
            failed += 1
            return {"well_id": well_id, "shape": None, "decode": None, "inference": None,
                    "submitted": None, "future": None, "payload": "[]"}

        def submit_link(record, scan, prob_path):
            well_id = record["well_id"]
            record["submitted"] = perf_counter()
            record["future"] = pool.apply_async(
                _link_well,
                ((well_id, str(scan), str(prob_path)),),
                callback=lambda _result, well_id=well_id: completed_at.__setitem__(well_id, perf_counter()),
                error_callback=lambda _error, well_id=well_id: completed_at.__setitem__(well_id, perf_counter()),
            )

        # Overlap the stages: the next scans decode in threads while the GPU works on the current one,
        # and probability maps are written in threads. Linking starts only after its map is on disk.
        gpu_scans = [scan for scan in scans if not (args.reuse_prob and prob_paths[scan].is_file())]
        decode_pool = ThreadPoolExecutor(max_workers=PREFETCH)
        save_pool = ThreadPoolExecutor(max_workers=MAX_PENDING_SAVES)
        decodes = {}
        pending_saves = []  # (record, scan, prob_path, save future), in submission order

        def prefetch(index):
            for scan in gpu_scans[index:index + PREFETCH]:
                if scan not in decodes:
                    decodes[scan] = decode_pool.submit(timed_decode, scan)

        def drain_saves(block_until=None):
            """Submit linking for finished writes; block until at most block_until writes remain."""
            while pending_saves:
                record, scan, prob_path, save = pending_saves[0]
                if not save.done() and (block_until is None or len(pending_saves) <= block_until):
                    break
                pending_saves.pop(0)
                try:
                    save.result()
                except Exception as error:
                    records[records.index(record)] = failed_record(record["well_id"], "saving", error)
                    continue
                submit_link(record, scan, prob_path)

        try:
            gpu_index = 0
            for scan in scans:
                well_id = scan.stem
                prob_path = prob_paths[scan]
                if args.reuse_prob and prob_path.is_file():
                    print(f"{well_id}: reusing cached probabilities {prob_path}", flush=True)
                    record = {"well_id": well_id, "shape": None, "decode": None, "inference": None,
                              "submitted": None, "future": None, "payload": None}
                    records.append(record)
                    submit_link(record, scan, prob_path)
                    continue

                prefetch(gpu_index)
                gpu_index += 1
                try:
                    image, decode_seconds = decodes.pop(scan).result()
                    prefetch(gpu_index)
                    before_predict = perf_counter()
                    probability = predict(image)
                    inference_seconds = perf_counter() - before_predict
                except Exception as error:
                    records.append(failed_record(well_id, "decode or inference", error))
                    continue
                record = {"well_id": well_id, "shape": image.shape[:2], "decode": decode_seconds,
                          "inference": inference_seconds, "submitted": None, "future": None, "payload": None}
                records.append(record)
                del image
                # Bound memory: wait while too many maps are still being written.
                drain_saves(block_until=MAX_PENDING_SAVES - 1)
                pending_saves.append((record, scan, prob_path, save_pool.submit(_save_probability, prob_path, probability)))
                del probability
                drain_saves()
            drain_saves(block_until=0)
        finally:
            decode_pool.shutdown(wait=True, cancel_futures=True)
            save_pool.shutdown(wait=True)

        rows = []
        for record in records:
            well_id = record["well_id"]
            if record["future"] is None:
                rows.append((well_id, record["payload"]))
                continue
            try:
                returned_id, payload = record["future"].get()
                if returned_id != well_id:
                    raise RuntimeError(f"worker returned {returned_id!r}")
                curve_count = len(json.loads(payload))
                link_seconds = completed_at.get(well_id, perf_counter()) - record["submitted"]
            except Exception as error:
                print(f"{well_id}: linking failed ({type(error).__name__}: {error}); writing [].", flush=True)
                failed += 1
                rows.append((well_id, "[]"))
                continue
            if record["shape"] is None:
                print(
                    f"{well_id}: {curve_count} curves. Decode cached, inference cached, "
                    f"CPU curve linking {link_seconds:.2f}s.",
                    flush=True,
                )
            else:
                height, width = record["shape"]
                print(
                    f"{well_id}: {width:,} x {height:,} px, {curve_count} curves. "
                    f"Decode {record['decode']:.2f}s, tiled inference {record['inference']:.2f}s, "
                    f"CPU curve linking {link_seconds:.2f}s.",
                    flush=True,
                )
            rows.append((well_id, payload))

        from trace_baseline import write_predictions

        write_predictions(args.output, rows)
        if template_ids is not None:
            _write_submission_zip(args.output.with_suffix(".zip"), template_ids, rows)
        print(
            f"Summary: {len(rows) - failed} well(s) done, {failed} failed, "
            f"total wall time {perf_counter() - started:.1f}s.",
            flush=True,
        )
        return 0
    finally:
        pool.close()
        pool.join()


if __name__ == "__main__":
    raise SystemExit(main())
