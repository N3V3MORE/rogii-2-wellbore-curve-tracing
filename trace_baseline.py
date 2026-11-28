"""Trace a small set of TIFF wells with the organizer's trained U-Net."""

import argparse
import ast
import csv
import json
from math import dist, isfinite
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from skimage.measure import approximate_polygon
from skimage.morphology import skeletonize
import torch
from torch import nn
from torch.nn import functional as F


BASELINE_DIR = Path(__file__).resolve().parent / "data" / "baseline"


def load_baseline(notebook_path: Path):
    """Reuse the published model and tracer without running training or worker cells."""
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    names = {
        "block", "UNet", "predict", "curves_from_mask",
        "TILE", "OVERLAP", "THRESHOLD", "MIN_LINK", "MIN_TRACK", "MAX_CURVES",
        "GAP_MAX", "COL_MAX",
    }
    found = set()
    statements = []
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        for statement in ast.parse("".join(cell["source"])).body:
            if isinstance(statement, (ast.FunctionDef, ast.ClassDef)):
                defined = {statement.name}
            elif isinstance(statement, ast.Assign):
                defined = {
                    node.id
                    for target in statement.targets
                    for node in ast.walk(target)
                    if isinstance(node, ast.Name)
                }
            else:
                continue
            if defined and defined <= names:
                statements.append(statement)
                found.update(defined)
    if found != names:
        raise ValueError(f"Missing definitions in the organizer notebook: {', '.join(sorted(names - found))}")

    namespace = {
        "np": np,
        "torch": torch,
        "nn": nn,
        "F": F,
        "coo_matrix": coo_matrix,
        "connected_components": connected_components,
        "approximate_polygon": approximate_polygon,
        "skeletonize": skeletonize,
    }
    module = ast.Module(body=statements, type_ignores=[])
    exec(compile(module, str(notebook_path), "exec"), namespace)
    return namespace


def filter_short_curves(curves: list, min_ink_length: float) -> list:
    """Measure traced ink in source pixels without counting gaps between fragments."""
    if min_ink_length == 0:
        return curves
    return [
        curve
        for curve in curves
        if sum(
            dist(start, end)
            for start, end in zip(curve, curve[1:])
            if start is not None and end is not None
        ) >= min_ink_length
    ]


def write_predictions(path: Path, rows: list[tuple[str, str]]) -> None:
    with path.open("x", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("id", "curves"))
        writer.writerows(rows)
    print(f"Saved {len(rows)} well(s) to {path}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scans", type=Path, nargs="+", help="One or more well TIFF paths.")
    parser.add_argument("--output", type=Path, required=True, help="A new prediction CSV.")
    parser.add_argument("--baseline-dir", type=Path, default=BASELINE_DIR)
    parser.add_argument(
        "--directional-output",
        type=Path,
        help="Also run the experimental linker on the same masks and save its predictions here.",
    )
    parser.add_argument(
        "--min-ink-length",
        type=float,
        default=0,
        help="Discard curves with less traced ink than this many source pixels (default: 0).",
    )
    args = parser.parse_args()

    if not isfinite(args.min_ink_length) or args.min_ink_length < 0:
        parser.error("--min-ink-length must be a finite, nonnegative number.")
    output_paths = [args.output]
    if args.directional_output is not None:
        output_paths.append(args.directional_output)
        if args.output.resolve() == args.directional_output.resolve():
            parser.error("The two output paths must be different.")
    for path in output_paths:
        if path.exists():
            parser.error(f"Output already exists: {path}")
        if not path.parent.is_dir():
            parser.error(f"Output directory does not exist: {path.parent}")
    if len({scan.stem for scan in args.scans}) != len(args.scans):
        parser.error("Each input must have a different well ID.")
    if not torch.cuda.is_available():
        parser.error("CUDA is required. Check the NVIDIA driver and CUDA-enabled PyTorch.")
    notebook = args.baseline_dir / "rogii-baseline-unet-2gpu-local.ipynb"
    weights = args.baseline_dir / "unet.pt"
    for path in (notebook, weights, *args.scans):
        if not path.is_file():
            parser.error(f"File not found: {path}")

    device = torch.device("cuda:0")
    print(f"Device: {torch.cuda.get_device_name(device)}", flush=True)
    baseline = load_baseline(notebook)
    net = baseline["UNet"]().to(device).eval()
    net.load_state_dict(torch.load(weights, map_location=device, weights_only=True))
    baseline.update(
        nets=[net],
        devices=[device],
        amp=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
    )
    predict = baseline["predict"]
    trace = baseline["curves_from_mask"]
    threshold = int(baseline["THRESHOLD"] * 255)
    directional_trace = None
    if args.directional_output is not None:
        from directional_linker import curves_from_mask

        directional_trace = curves_from_mask

    # Warm up the model once so the first well's time omits GPU startup.
    predict(np.full((2048, 2048, 3), 255, dtype=np.uint8))
    Image.MAX_IMAGE_PIXELS = None  # Official well scans can exceed Pillow's default limit.
    rows = []
    directional_rows = []
    for scan in args.scans:
        before_decode = perf_counter()
        with Image.open(scan) as source:
            image = np.asarray(source.convert("RGB"))
        before_predict = perf_counter()
        probability = predict(image)
        mask = probability >= threshold
        before_trace = perf_counter()
        curves = filter_short_curves(trace(mask, image), args.min_ink_length)
        after_trace = perf_counter()
        rows.append((scan.stem, json.dumps(curves, separators=(",", ":"))))
        print(
            f"{scan.stem}: {image.shape[1]:,} x {image.shape[0]:,} px, {len(curves)} curves. "
            f"Decode {before_predict - before_decode:.2f}s, "
            f"tiled inference {before_trace - before_predict:.2f}s, "
            f"CPU curve linking {after_trace - before_trace:.2f}s.",
            flush=True,
        )

        if directional_trace is not None:
            started = perf_counter()
            directional_curves = filter_short_curves(directional_trace(mask, image), args.min_ink_length)
            elapsed = perf_counter() - started
            directional_rows.append((scan.stem, json.dumps(directional_curves, separators=(",", ":"))))
            print(f"{scan.stem}: {len(directional_curves)} directional curves. CPU linking {elapsed:.2f}s.", flush=True)

    write_predictions(args.output, rows)
    if args.directional_output is not None:
        write_predictions(args.directional_output, directional_rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
