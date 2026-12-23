"""GraphSAGE on the same database and tasks: RelArena's registered `graphsage`
model (RelBench's relational deep learning baseline) at its default settings.

    python src/gnn.py lapse
    python src/gnn.py lapse --sample 20     1 crate in 20, saved under "smoke-gnn"

Runs in its own environment (.venv-gnn), because PyTorch Geometric's neighbour
sampler is built against a specific torch. No tuning and no API calls.
"""

import argparse
import json
import time
import warnings

import numpy as np

import store
from common import TASK_NAMES, kind_of, load_context
from metrics import score

RUN = "graphsage"


def patch(seed):
    """Two workarounds for running RelArena's graphsage on our own tables."""
    import relarena.models.graphsage.model as model
    import relbench.modeling.graph as graph

    # relbench reads every time column as nanoseconds. Ours are microseconds in
    # the tables and whole seconds in the rows to predict, which would switch
    # off the cut on neighbours newer than the prediction date.
    to_unix_time = graph.to_unix_time
    graph.to_unix_time = lambda ser: to_unix_time(ser.astype("datetime64[ns]"))

    # Column types are guessed from 1,000 random rows, once for the fit and
    # again for the prediction. Seed the draw so both graphs get the same columns.
    build_graph = model.build_graph

    def seeded(db, device):
        np.random.seed(seed)
        return build_graph(db, device)

    model.build_graph = seeded


def fit_predict(task, sample=None, seed=0):
    from relarena_core.userdb import PredictiveQuery

    patch(seed)
    ctx = load_context(task, "plain", sample)
    labels = ctx.compute_test_labels()
    ids = labels[ctx.task.entity_col].tolist()
    # the default settings are refit on train + validation, with no early stopping
    train_rows = sum(len(ctx.task.get_table(s, mask_input_cols=False).df) for s in ("train", "val"))
    fitted = ctx.fit(RUN, n_trials=0, seed=seed)
    preds = fitted.predict(PredictiveQuery(entities=ids, at_timestamp="test_timestamp"))
    preds = preds.set_index(ctx.task.entity_col)[f"{ctx.task.target_col}_pred"].reindex(ids)
    y = labels[ctx.task.target_col].to_numpy()
    return np.asarray(ids), preds.to_numpy(), y, train_rows, fitted.config


def run(task, sample=None):
    name = "smoke-gnn" if sample else task
    kind = kind_of(task)
    labels = store.RESULTS / "labels" / f"{name}.parquet"
    y = pred = None
    if store.done(name, RUN):
        print(f"{name}/{RUN}: done")
    else:
        t0 = time.time()
        ids, pred, y, train_rows, config = fit_predict(task, sample)
        store.save(
            name, RUN, ids, pred, features="graph", model="graphsage (RelArena default)", seed=0,
            train_rows=train_rows, test_rows=len(ids), config=json.dumps(config),
            seconds=round(time.time() - t0),
        )
        print(f"{name}/{RUN}: train {train_rows:,}, test {len(ids):,}, {time.time() - t0:.0f}s", flush=True)
    if labels.exists():
        d = store.load_pred(name, RUN)
        y, pred = d.y, d.pred
    if y is not None:
        print({k: round(float(v), 4) for k, v in score(y, pred, kind).items()})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("task", choices=TASK_NAMES)
    ap.add_argument("--sample", type=int)
    args = ap.parse_args()
    warnings.filterwarnings("ignore")
    run(args.task, args.sample)
