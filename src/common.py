"""Shared paths and loaders."""

import json
import os
from dataclasses import replace
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
TABLES = ROOT / "data" / "tables"
TASKS = ROOT / "tasks"
CACHE = ROOT / "cache"
RESULTS = ROOT / "results"
PREDS = RESULTS / "preds"
TASK_NAMES = ["lapse", "adoption", "growth"]
KINDS = {"lapse": "binary", "adoption": "binary", "growth": "regression"}
SCHEMAS = {"plain": "database.yaml", "unrolled": "database_unrolled.yaml"}


def data_version():
    """The dump's own timestamp, used to key the feature cache."""
    src = ROOT / "data" / "source.json"
    return json.loads(src.read_text())["dump_timestamp"] if src.exists() else None


def load_env():
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            if "=" in line and not line.startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip("'\""))


def split_name(task):
    """'lapse@2024-12-14' is the lapse task with the test cut moved to that date."""
    name, _, cut = task.partition("@")
    return name, cut or None


def kind_of(task):
    return KINDS[split_name(task)[0]]


def load_spec(task, schema="plain", sample=None):
    """Load a task against one of the schemas.

    sample=k keeps one crate in k, for cheap trial runs. A cut after the task
    name moves the test date, with validation 366 days before it.
    """
    from relarena_core.userdb import PredictiveQuerySpec
    from relarena_core.userdb.ingest import DatabaseSpec

    name, test_timestamp = split_name(task)
    spec = PredictiveQuerySpec.from_yaml(str(TASKS / f"{name}.yaml"), data_dir=str(TABLES))
    db = DatabaseSpec.from_yaml(str(TASKS / SCHEMAS[schema]), data_dir=str(TABLES))
    t = spec.task
    if sample:
        q = f"SELECT * FROM ({t.query}) WHERE crate_id % {int(sample)} = 0"
        t = replace(t, query=q)
    if test_timestamp is not None:
        test = pd.Timestamp(test_timestamp)
        t = replace(t, test_timestamp=test, val_timestamp=test - pd.Timedelta(days=366))
    return replace(spec, database=db, task=t)


def load_context(task, schema="plain", sample=None):
    from relarena_core.userdb import PredictiveContext

    spec = load_spec(task, schema, sample)
    return PredictiveContext(spec, data_version=data_version())


def original_ids(ctx, ids):
    """RelArena renumbers primary keys; map crate indices back to crates.io ids."""
    id_map = ctx._source._dataset.pkey_maps[ctx.task.entity_table]
    back = pd.Series(id_map.index, index=id_map.to_numpy())
    return back.reindex(ids).to_numpy()


def label_table(ctx):
    """Every labelled row: split, timestamp, crate_id (crates.io id), y."""
    task = ctx.task
    parts = []
    for split in ("train", "val"):
        df = task.get_table(split, mask_input_cols=False).df
        parts.append(
            pd.DataFrame(
                {
                    "split": split,
                    "timestamp": df[task.time_col].to_numpy(),
                    "crate_id": original_ids(ctx, df[task.entity_col]),
                    "y": df[task.target_col].to_numpy(),
                }
            )
        )
    test = ctx.compute_test_labels()
    parts.append(
        pd.DataFrame(
            {
                "split": "test",
                "timestamp": test[task.time_col].to_numpy(),
                "crate_id": test[task.entity_col].to_numpy(),
                "y": test[task.target_col].to_numpy(),
            }
        )
    )
    return pd.concat(parts, ignore_index=True)
