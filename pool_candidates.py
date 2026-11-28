"""Pool candidate curves from several linker runs into one candidate file (one row per well).

Different linkers make different mistakes: where one merges two curves, another often keeps them apart. The learned
filter (candidate_filter.py) then picks, window by window, the pieces that look like real curves; its duplicate
features let it prefer one of several overlapping candidates.

Inputs are given as NAME=PATH, where NAME says which linker made the file (see candidate_filter.SOURCES, e.g.
group15, group10, group25, organizer, tracker). The output has columns id, curves, src: src is a JSON list giving
the linker name of every pooled curve. Names, not positions, reach the filter, so the order of the inputs does not
matter. A bare PATH is accepted too; its file name (without extension) is then used as the name.

  python pool_candidates.py OUT.csv group15=c15.csv group10=c10.csv organizer=corg.csv ...
"""

import json
import sys
from pathlib import Path

import pandas as pd


def main():
    out, specs = sys.argv[1], sys.argv[2:]
    inputs = []
    for spec in specs:
        name, _, path = spec.partition("=") if "=" in spec else (Path(spec).stem, "", spec)
        inputs.append((name, path))
    frames = [(name, pd.read_csv(path, dtype=str).set_index("id")["curves"]) for name, path in inputs]
    ids = list(frames[0][1].index)
    rows = []
    sizes = []
    for i in ids:
        pooled, src = [], []
        for name, f in frames:
            cell = f.get(i)
            if isinstance(cell, str):
                curves = json.loads(cell)
                pooled += curves
                src += [name] * len(curves)
        sizes.append(len(pooled))
        rows.append((i, json.dumps(pooled, separators=(",", ":")), json.dumps(src)))
    pd.DataFrame(rows, columns=["id", "curves", "src"]).to_csv(out, index=False)
    print(f"pooled {', '.join(n for n, _ in inputs)} into {out}: {len(ids)} wells, "
          f"median {int(pd.Series(sizes).median())} candidates per well, max {max(sizes)}")


if __name__ == "__main__":
    main()
