"""Load each task through RelArena and print split sizes and label rates.

Fails if a split is too small or too one-sided to score. Test labels are
computed from the full database; nothing here is sent to the API.
"""

import sys

import pandas as pd

from common import TASK_NAMES, load_context


def check(name):
    ctx = load_context(name)
    task = ctx.task
    target = task.target_col
    rows = []
    for split in ("train", "val"):
        df = task.get_table(split, mask_input_cols=False).df
        for t, g in df.groupby(task.time_col):
            rows.append((split, t.date(), len(g), g[target].mean(), g[target].median()))
    test = ctx.compute_test_labels()
    for t, g in test.groupby(task.time_col):
        rows.append(("test", t.date(), len(g), g[target].mean(), g[target].median()))
    out = pd.DataFrame(rows, columns=["split", "anchor", "rows", "mean", "median"])
    print(f"\n{name} ({target})")
    print(out.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    ok = True
    by_split = out.groupby("split")["rows"].sum()
    for split in ("train", "val", "test"):
        if by_split.get(split, 0) < 200:
            print(f"  FAIL: {split} has fewer than 200 rows")
            ok = False
    if "binary" in str(task.task_type).lower():
        for split, g in out.groupby("split"):
            rate = (g["mean"] * g["rows"]).sum() / g["rows"].sum()
            if not 0.02 <= rate <= 0.98:
                print(f"  FAIL: {split} positive rate {rate:.3f} outside 2-98%")
                ok = False
    return ok


if __name__ == "__main__":
    names = sys.argv[1:] or TASK_NAMES
    results = [check(n) for n in names]
    sys.exit(0 if all(results) else 1)
