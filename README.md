# ROGII Wellbore curves recognition

Trace individual curves in scanned well logs. For each test well, submit a JSON
list of curves with points in the original image coordinates.
[Kaggle competition](https://www.kaggle.com/competitions/rogii-2-wellbore-curve-tracing)

## Set up Python

Run from the project folder in PowerShell.

```powershell
uv venv --python 3.11
uv pip install --python .\.venv\Scripts\python.exe -r requirements.txt
```

For the organizer's model on an NVIDIA GPU with a compatible driver, install
CUDA-enabled PyTorch separately.

```powershell
uv pip install --python .\.venv\Scripts\python.exe torch --index-url https://download.pytorch.org/whl/cu128
```

## Get the data

The organizer publishes a [training mirror](https://www.kaggle.com/datasets/asimandia/rogii-wellbore-train)
and a [test and tools mirror](https://www.kaggle.com/datasets/asimandia/rogii-wellbore-test).
Keep their folder structure inside data/. Download individual files for a small
run. The two full mirrors list about 104 GB before working files.

```powershell
.\.venv\Scripts\python.exe .\inspect_data.py
```

## Run and score a baseline

The [organizer's notebook](https://www.kaggle.com/code/asimandia/rogii-baseline-unet-2gpu-local)
trains on batch 01 masks and uses batch 12 wells for validation. Run the notebook
on Kaggle or Linux with both mirrors attached or downloaded. Keep whole wells
out of training when choosing a validation set.

For a quick local check on Windows, download the notebook and its published
weights into data/baseline/. The runner reuses the organizer's model and tracer
and prints separate timings for TIFF decoding, GPU inference, and CPU linking.

```powershell
uvx --python 3.11 --with six kaggle@2.2.5 kernels pull asimandia/rogii-baseline-unet-2gpu-local -p data/baseline
uvx --python 3.11 --with six kaggle@2.2.5 kernels output asimandia/rogii-baseline-unet-2gpu-local --file-pattern '^unet[.]pt$' -p data/baseline
$well = 'fde67e61'
.\.venv\Scripts\python.exe .\trace_baseline.py ".\data\train_images_b12\$well.tif" --output .\outputs\baseline-one-well.csv
.\.venv\Scripts\python.exe .\score_local.py .\data\train_curves_b12.csv .\outputs\baseline-one-well.csv --well-id $well
```

Score your batch 12 predictions against the labels using the official metric
downloaded to data/metric.py. Use a labels file covering the same held-out
well IDs, or select known IDs explicitly with repeated --well-id options.
Missing predictions in the selected set count as empty curves.

```powershell
.\.venv\Scripts\python.exe .\score_local.py .\data\train_curves_b12.csv .\outputs\validation.csv
```

The final Kaggle upload is submission.csv.zip with one CSV inside and columns
id,curves. Accept the [competition rules](https://www.kaggle.com/competitions/rogii-2-wellbore-curve-tracing/rules)
before submitting. Use outputs/ for generated files.

## Current best pipeline (public 0.690, 2026-11-28)

Well sets, all from batch 12, which is never used for training: `dev_wells.txt` (80, tuning),
`filter_train_wells.txt` (215, teaches the filter), `fresh_wells.txt` (80, honest comparison) and
`locked_wells.txt` (40, untouched until the end). Copies of the lists and of the trained models
(line model `inst_v2/unet_inst.pt`, filter `filter_pool.pkl`) are kept in `models/`.

1. `train_inst.py`: line model with 11 outputs per pixel (line, 8-number tag, direction). Cut crops once
   with `--cut-only`, then train with `torchrun --nproc_per_node=N` (warm start `--init` from a
   1-output `unet.pt`).
2. `run_inst.py`: runs the model, saves `<well>.png` (line probability) and `<well>.npz` (tags and
   directions of skeleton and confident pixels), then links curves. The linker is chosen with the
   environment variable `ROGII_LINK_PARAMS`, which is saved next to every output as
   `<output>.params.json`:
   - `{"touch_emb": 1.5, "min_track": 100}`: group linker (`inst_linker.py`), name `group15`
   - `{"touch_emb": 1.0, ...}` and `{"touch_emb": 2.5, ...}`: names `group10`, `group25`
   - `run_wells.py --reuse-prob` on the same cache: organizer's linker, name `organizer`
   - `{"mode": "track"}`: experimental row tracker (`row_tracker.py`), name `tracker`
3. `pool_candidates.py OUT.csv group15=a.csv group10=b.csv group25=c.csv organizer=d.csv`
4. `candidate_filter.py features` (with `--truth` for labelled wells), `train`, then
   `apply --threshold 0.1 --nms 0.3`.
5. `check_submission.py submission.csv.zip` before every upload.

Diagnostics: `analyse_errors.py` (where the score is lost), `diagnose.py` (why real curves are missed,
ink ceiling, tag separation) and `candidate_filter.py apply --oracle` (best score possible from the pool).
