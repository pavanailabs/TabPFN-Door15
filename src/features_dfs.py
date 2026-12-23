"""The feature matrices TabPFN-Rel builds, saved so other models can use them.

These are RelArena's own calls (depth-4 Deep Feature Synthesis plus the label
history table), written to the same cache TabPFN-Rel reads, so the LightGBM
runs see exactly the columns TabPFN-4 sees. No API calls.

    python src/features_dfs.py lapse --schema unrolled
    python src/features_dfs.py lapse@2024-12-14      the same task, tested a year earlier
"""

import argparse
import re
import time
import warnings

import pandas as pd

from common import CACHE, SCHEMAS, TASK_NAMES, load_context, original_ids


def dfs_frames(ctx):
    """Four frames keyed by (timestamp, crate_id): inner train/val, outer train/test.

    inner: database cut at the validation date, train rows -> validation rows.
    outer: database cut at the test date, train + validation rows -> test rows.
    """
    from relarena_core.cache import resolve_cache_config
    from relarena_core.dataset import concat_tables
    from relarena_core.featurization import DFS_MAX_DEPTH, build_dfs_features

    src, task = ctx._source, ctx.task
    cache = resolve_cache_config(CACHE / "dfs", on_miss="fill")

    def build(db, rows, history, phase):
        X, _ = build_dfs_features(
            task,
            db,
            rows,
            depth=DFS_MAX_DEPTH,
            max_depth=DFS_MAX_DEPTH,
            history_table=history,
            keep_anchor_columns=True,
            cache=cache,
            run_identity=src.run_identity(phase),
        )
        X = X.reset_index(drop=True)
        X.insert(0, "_timestamp", rows.df[task.time_col].to_numpy())
        X.insert(1, "_crate_id", original_ids(ctx, rows.df[task.entity_col]))
        if task.target_col in rows.df:
            X.insert(2, "_y", rows.df[task.target_col].to_numpy())
        return X

    inner, outer = src.inner_split(), src.outer_split()
    full = concat_tables(outer.train_table, outer.val_table)
    return {
        "inner_train": build(inner.db_state, inner.train_table, inner.train_table, "inner"),
        "inner_val": build(inner.db_state, inner.eval_table, inner.train_table, "inner"),
        "outer_train": build(outer.db_state, full, full, "outer"),
        "outer_test": build(outer.db_state, outer.eval_table, full, "outer"),
    }


# In the plain schema deps has two keys to crates, and synthesis adds the most
# common value of each key per crate. Every pair occurs once, so that is an
# arbitrary neighbour's id (or the crate's own). The unrolled schema has no
# such columns, so runs named "noids" drop them to keep the comparison fair.
KEY_MODES = re.compile(r"MODE\(deps\[\w+\]\.\w+\)")


def drop_key_modes(X):
    return X[[c for c in X.columns if not KEY_MODES.search(c)]]


def path(task, schema, name):
    return CACHE / "frames" / f"{task}-{schema}-{name}.parquet"


def load(task, schema):
    return {
        n: pd.read_parquet(path(task, schema, n))
        for n in ("inner_train", "inner_val", "outer_train", "outer_test")
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("tasks", nargs="*", default=TASK_NAMES)
    ap.add_argument("--schema", choices=list(SCHEMAS), default="plain")
    args = ap.parse_args()
    warnings.filterwarnings("ignore")
    for task in args.tasks:
        t0 = time.time()
        ctx = load_context(task, args.schema)
        frames = dfs_frames(ctx)
        for name, X in frames.items():
            p = path(task, args.schema, name)
            p.parent.mkdir(parents=True, exist_ok=True)
            X.to_parquet(p)
            print(f"{task} {args.schema} {name}: {X.shape[0]:,} rows x {X.shape[1] - 2} columns")
        print(f"{task} {args.schema}: {time.time() - t0:.0f}s", flush=True)
