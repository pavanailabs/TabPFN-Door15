"""Where runs are recorded: results/runs.csv, results/labels, results/preds."""

import csv
import datetime as dt

import pandas as pd

from common import PREDS, RESULTS

RUNS = RESULTS / "runs.csv"
FIELDS = [
    "task", "run", "features", "model", "seed", "train_rows", "test_rows", "columns",
    "val_score", "config", "tokens_estimated", "tokens_used", "seconds", "finished",
]


def pred_path(task, run):
    return PREDS / task / f"{run}.parquet"


def done(task, run):
    return pred_path(task, run).exists()


def save_labels(task, labels):
    """Test labels, once per task: crate_id, timestamp, y."""
    p = RESULTS / "labels" / f"{task}.parquet"
    p.parent.mkdir(parents=True, exist_ok=True)
    test = labels[labels.split == "test"][["crate_id", "timestamp", "y"]]
    test.sort_values("crate_id").reset_index(drop=True).to_parquet(p)


def load_labels(task):
    return pd.read_parquet(RESULTS / "labels" / f"{task}.parquet")


def save(task, run, crate_id, pred, **row):
    p = pred_path(task, run)
    p.parent.mkdir(parents=True, exist_ok=True)
    out = pd.DataFrame({"crate_id": crate_id, "pred": pd.Series(pred, dtype="float32")})
    out.sort_values("crate_id").reset_index(drop=True).to_parquet(p)
    row = {"task": task, "run": run, **row}
    row["finished"] = dt.datetime.now().isoformat(timespec="seconds")
    new = not RUNS.exists()
    with RUNS.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in FIELDS})


def load_pred(task, run):
    """Predictions joined to the test labels: crate_id, y, pred."""
    return load_labels(task).merge(pd.read_parquet(pred_path(task, run)), on="crate_id", validate="1:1")
