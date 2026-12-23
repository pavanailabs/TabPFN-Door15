"""Run src/hand_features.sql for every labelled row of a task.

    python src/features_hand.py lapse

Writes cache/frames/<task>-hand.parquet: split, timestamp, crate_id, y, the
features, and three columns summarising the crate's own earlier labels (the
same information TabPFN-Rel gets from its label-history table).
"""

import argparse
import time
import warnings
from pathlib import Path

import duckdb
import pandas as pd

from common import CACHE, TABLES, TASK_NAMES, label_table, load_context

SQL = Path(__file__).with_name("hand_features.sql")
SOURCES = ["crates", "versions", "deps", "crate_keywords", "crate_categories", "categories"]


def hand_features(anchors):
    """anchors: DataFrame with crate_id (crates.io id) and timestamp."""
    con = duckdb.connect()
    con.execute("SET threads=16; SET memory_limit='40GB'")
    for name in SOURCES:
        con.execute(f"CREATE VIEW {name} AS SELECT * FROM '{TABLES}/{name}.parquet'")
    con.register("anchors", anchors[["crate_id", "timestamp"]].drop_duplicates())
    con.execute(SQL.read_text())
    out = con.execute("SELECT * FROM hand").df()
    con.close()
    return out


def label_history(labels):
    """Count, mean and latest of each crate's labels at earlier timestamps."""
    con = duckdb.connect()
    con.register("l", labels[labels.split != "test"][["crate_id", "timestamp", "y"]])
    con.register("a", labels[["crate_id", "timestamp"]])
    out = con.execute(
        """SELECT a.crate_id, a.timestamp, count(l.y) AS past_labels,
                  avg(l.y) AS past_label_mean, arg_max(l.y, l.timestamp) AS past_label_last
           FROM a LEFT JOIN l ON l.crate_id = a.crate_id AND l.timestamp < a.timestamp
           GROUP BY ALL"""
    ).df()
    con.close()
    return out


def path(task):
    return CACHE / "frames" / f"{task}-hand.parquet"


def build(task):
    ctx = load_context(task)
    labels = label_table(ctx)
    feats = hand_features(labels)
    out = labels.merge(feats, on=["crate_id", "timestamp"], how="left", validate="1:1")
    out = out.merge(label_history(labels), on=["crate_id", "timestamp"], how="left", validate="1:1")
    p = path(task)
    p.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(p)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("tasks", nargs="*", default=TASK_NAMES)
    args = ap.parse_args()
    warnings.filterwarnings("ignore")
    for task in args.tasks:
        t0 = time.time()
        df = build(task)
        print(f"{task}: {len(df):,} rows x {df.shape[1] - 4} features, {time.time() - t0:.0f}s")
