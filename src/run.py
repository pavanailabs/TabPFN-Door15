"""The runs that call the TabPFN API.

    python src/run.py --dry-run            every planned run with its token estimate
    python src/run.py                      run whatever is not done yet
    python src/run.py --only lapse         filter by substring of "task/run"
    python src/run.py --smoke              one small run (1 crate in 20) to test the pipeline

Three kinds of run:
  tabpfn-rel-<schema>      TabPFNRel(model="client"), exactly as shipped, on tasks/<schema>.yaml
  hand+tabpfn4             the hand-built table sent to TabPFN-4 with TabPFN-Rel's backend settings
  dfs-<subset>+tabpfn4     TabPFN-Rel's own feature matrix restricted to some tables (ablation)

Each run is skipped if its predictions exist. Tokens are measured from the
account counter before and after, and the door's total is capped.
"""

import argparse
import os
import re
import time
import warnings

import numpy as np
import pandas as pd

import features_dfs
import features_hand
import store
from common import CACHE, TABLES, kind_of, load_context, load_env

CAP = 6_500_000
RECIPE = "tabpfn-rel-client-2026-12-01"  # what TabPFNRel(model="client") resolves to

# Column subsets of the plain-schema matrix, by the tables a feature walks through.
TABLE = re.compile(r"_RDBL_target_history|crate_keywords|crate_categories|versions|deps|users|keywords|categories")
SUBSETS = {"own": {"versions", "_RDBL_target_history"}}


def in_subset(column, subset):
    """True for the anchor columns and for features built only from the subset's tables."""
    return set(TABLE.findall(column)) <= SUBSETS[subset]


PLAN = [
    ("lapse", "tabpfn-rel-plain", 0),
    ("lapse", "tabpfn-rel-unrolled", 0),
    ("lapse", "hand+tabpfn4", 0),
    ("adoption", "tabpfn-rel-plain", 0),
    ("adoption", "tabpfn-rel-unrolled", 0),
    ("adoption", "hand+tabpfn4", 0),
    ("growth", "tabpfn-rel-plain", 0),
    ("growth", "tabpfn-rel-unrolled", 0),
    ("growth", "hand+tabpfn4", 0),
    ("lapse", "dfs-own+tabpfn4", 0),
    ("lapse", "tabpfn-rel-unrolled", 1),
    ("lapse", "tabpfn-rel-unrolled", 2),
]


def run_name(run, seed):
    return run if seed == 0 else f"{run}-seed{seed}"


def api_usage():
    from tabpfn_client import get_api_usage

    m = re.search(r"used (\d+)", str(get_api_usage()))
    return int(m.group(1)) if m else None


def spent():
    if not store.RUNS.exists():
        return 0
    return int(pd.to_numeric(pd.read_csv(store.RUNS).tokens_used, errors="coerce").fillna(0).sum())


def crate_names(ids):
    names = pd.read_parquet(TABLES / "crates.parquet", columns=["id", "name"]).set_index("id").name
    return names.reindex(ids).to_numpy()


def typed(df):
    """Numeric columns as float, everything else as strings: what TabPFN-Rel sends."""
    from relarena_core.featurization.columns import type_columns

    return type_columns(df, set())[0]


def frames(task, run):
    """Train and test frames for a run, as they are uploaded: X, y, cutoff times, test ids."""
    if run == "hand+tabpfn4":
        hand = pd.read_parquet(features_hand.path(task))
        fit, test = hand[hand.split != "test"], hand[hand.split == "test"]
        drop = ["split", "timestamp", "crate_id", "y"]
        Xa, Xb = typed(fit.drop(columns=drop)), typed(test.drop(columns=drop))
        ya, ta, ids_a, ids_b = fit.y.to_numpy(), fit.timestamp.to_numpy(), fit.crate_id, test.crate_id
    else:
        schema = "unrolled" if "unrolled" in run else "plain"
        f = features_dfs.load(task, schema)
        fit, test = f["outer_train"], f["outer_test"]
        keys = ["_timestamp", "_crate_id", "_y"]
        Xa, Xb = fit.drop(columns=keys), test.drop(columns=keys, errors="ignore")
        if run.startswith("dfs-"):
            keep = [c for c in Xa.columns if in_subset(c, run[4:].split("+")[0])]
            Xa, Xb = Xa[keep], Xb[keep]
        ya, ta, ids_a, ids_b = fit._y.to_numpy(), fit._timestamp.to_numpy(), fit._crate_id, test._crate_id
    Xa = Xa.reset_index(drop=True).assign(name__raw_text=crate_names(ids_a))
    Xb = Xb.reset_index(drop=True).assign(name__raw_text=crate_names(ids_b))
    return Xa, ya, ta, Xb, ids_b.to_numpy()


def estimate(task, run):
    """Token estimate from the frame shapes (free; only shapes are sent)."""
    from tabpfn_client import estimate_cost

    Xa, ya, _, Xb, _ = frames(task, run)
    shape = lambda n: np.empty((n, Xa.shape[1]), dtype=np.int8)
    calls = [len(Xa)]
    if kind_of(task) == "regression" and np.mean(ya == 0) >= 0.05:
        calls.append(int(np.sum(ya != 0)))  # hurdle: classifier on all rows, regressor on the non-zero ones
    cost = sum(
        estimate_cost(shape(n), shape(len(Xb)), model_version="v4", n_estimators=4).estimated_cost
        for n in calls
    )
    return cost, Xa.shape, Xb.shape


def fit_predict_tfm(Xa, ya, ta, Xb, kind, seed):
    """TabPFN-4 with the backend settings of the TabPFN-Rel release recipe."""
    import tabpfn_rel.model  # noqa: F401  registers the recipes
    from relarena_core.registry import registry
    from relarena_core.tfm import predict_tfm
    from relbench.base import TaskType
    from tabpfn_rel.context import ContextStrategy
    from tabpfn_rel.hurdle import fit_auto_hurdle

    config = dict(registry.search_space(RECIPE).default_overrides)
    context = ContextStrategy.from_config(config)
    if kind == "regression":
        fitted = fit_auto_hurdle(
            Xa, pd.Series(ya), context, tfm=config["tfm"], seed=seed, context_time=ta,
            zero_threshold=float(config["hurdle_zero_threshold"]),
        )
    else:
        fitted = context.fit(
            Xa, pd.Series(ya), TaskType.BINARY_CLASSIFICATION, tfm=config["tfm"], seed=seed,
            context_time=ta,
        )
    return predict_tfm(fitted, Xb)


def fit_predict_rel(task, schema, seed, sample=None):
    """TabPFN-Rel as shipped: two YAML files in, predictions out."""
    from relarena_core.userdb import PredictiveQuery
    from tabpfn_rel import TabPFNRel

    ctx = load_context(task, schema, sample)
    labels = ctx.compute_test_labels()
    ids = labels[ctx.task.entity_col].tolist()
    model = TabPFNRel(model="client").fit(ctx, n_trials=0, seed=seed, cache_dir=CACHE / "dfs")
    preds = model.predict(PredictiveQuery(entities=ids, at_timestamp="test_timestamp"))
    preds = preds.set_index(ctx.task.entity_col)[f"{ctx.task.target_col}_pred"].reindex(ids)
    return np.asarray(ids), preds.to_numpy(), labels[ctx.task.target_col].to_numpy()


def execute(task, run, seed, cost, shape_a, shape_b):
    name = run_name(run, seed)
    before, t0 = api_usage(), time.time()
    if run.startswith("tabpfn-rel-"):
        ids, pred, _ = fit_predict_rel(task, run.removeprefix("tabpfn-rel-"), seed)
        model, feats = "tabpfn-rel client", f"dfs-{run.removeprefix('tabpfn-rel-')}"
    else:
        Xa, ya, ta, Xb, ids = frames(task, run)
        pred = fit_predict_tfm(Xa, ya, ta, Xb, kind_of(task), seed)
        model, feats = "tabpfn-4", run.split("+")[0]
    used = api_usage() - before
    store.save(
        task, name, ids, pred, features=feats, model=model, seed=seed, train_rows=shape_a[0],
        test_rows=shape_b[0], columns=shape_a[1], tokens_estimated=cost, tokens_used=used,
        seconds=round(time.time() - t0),
    )
    print(f"  done: {used:,} tokens (estimate {cost:,}), {time.time() - t0:.0f}s", flush=True)


def smoke():
    """1 crate in 20 of the lapse task through TabPFN-Rel, end to end."""
    from metrics import score

    before, t0 = api_usage(), time.time()
    ids, pred, y = fit_predict_rel("lapse", "unrolled", 0, sample=20)
    used = api_usage() - before
    store.save(
        "smoke", "tabpfn-rel-unrolled", ids, pred, features="dfs-unrolled", model="tabpfn-rel client",
        seed=0, test_rows=len(ids), tokens_used=used, seconds=round(time.time() - t0),
    )
    print(f"smoke: {len(ids):,} test crates, {used:,} tokens, {time.time() - t0:.0f}s")
    print({k: round(v, 4) for k, v in score(y, pred, "binary").items()})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    warnings.filterwarnings("ignore")
    load_env()
    import tabpfn_client

    tabpfn_client.set_access_token(os.environ["TABPFN_TOKEN"])
    if args.smoke:
        smoke()
        raise SystemExit
    total = spent()
    print(f"door total so far: {total:,} of {CAP:,} tokens")
    for task, run, seed in PLAN:
        name = run_name(run, seed)
        if args.only not in f"{task}/{name}":
            continue
        if store.done(task, name):
            print(f"{task}/{name}: done")
            continue
        cost, shape_a, shape_b = estimate(task, run)
        print(f"{task}/{name}: train {shape_a[0]:,} x {shape_a[1]}, test {shape_b[0]:,}, estimate {cost:,} tokens", flush=True)
        if args.dry_run:
            total += cost
            continue
        if total + cost > CAP:
            print(f"  skipped: would pass the cap ({total:,} + {cost:,} > {CAP:,})")
            continue
        execute(task, run, seed, cost, shape_a, shape_b)
        total = spent()
    print(f"door total{' if all planned runs go ahead' if args.dry_run else ''}: {total:,} tokens")
