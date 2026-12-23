"""A forecast with no answer yet: which crates will go a year without a release.

The test cut is moved to the dump date, so TabPFN-Rel is fitted on every
labelled year and predicts the twelve months after the dump. Writes
results/forecast.csv, to be checked against a dump taken a year later.

    python src/forecast.py --dry-run
    python src/forecast.py
"""

import argparse
import json
import os
import time
import warnings

import duckdb
import numpy as np
import pandas as pd

import store
from common import CACHE, RESULTS, ROOT, TABLES, load_context, load_env, original_ids

SCHEMA = "unrolled"


def allow_open_test():
    """RelBench will not build a test table without a full label window after the
    cut. A forecast has none, so list the cohort at the cut and ignore its labels."""
    from relarena_core.userdb.task import UserEntityTask

    labelled = UserEntityTask._get_table

    def _get_table(self, split):
        if split != "test":
            return labelled(self, split)
        db = self.dataset.get_db(upto_test_timestamp=False)
        return self.filter_dangling_entities(self.make_table(db, pd.Series([self.dataset.test_timestamp])))

    UserEntityTask._get_table = _get_table


def describe(ids, cut):
    con = duckdb.connect()
    con.register("ids", pd.DataFrame({"crate_id": ids}))
    return con.execute(
        f"""SELECT i.crate_id, c.name,
                   (SELECT count(*) FROM '{TABLES}/deps.parquet' d
                    WHERE d.dep_crate_id = i.crate_id AND d.kind < 2 AND d.created_at <= TIMESTAMP '{cut}') AS dependents,
                   (SELECT date_diff('day', max(v.created_at), TIMESTAMP '{cut}') FROM '{TABLES}/versions.parquet' v
                    WHERE v.crate_id = i.crate_id AND v.created_at <= TIMESTAMP '{cut}') AS days_since_release
            FROM ids i JOIN '{TABLES}/crates.parquet' c ON c.id = i.crate_id"""
    ).df()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    warnings.filterwarnings("ignore")
    load_env()
    import tabpfn_client
    from relarena_core.userdb import PredictiveQuery
    from tabpfn_client import estimate_cost
    from tabpfn_rel import TabPFNRel

    import run

    tabpfn_client.set_access_token(os.environ["TABPFN_TOKEN"])
    cut = json.loads((ROOT / "data" / "source.json").read_text())["dump_timestamp"][:10]
    allow_open_test()
    ctx = load_context(f"lapse@{cut}", SCHEMA)
    ids = original_ids(ctx, ctx.task.get_table("test").df[ctx.task.entity_col]).tolist()
    n_train = sum(len(ctx.task.get_table(s, mask_input_cols=False).df) for s in ("train", "val"))
    shape = lambda n: np.empty((n, 513), dtype=np.int8)
    cost = estimate_cost(shape(n_train), shape(len(ids)), model_version="v4", n_estimators=4).estimated_cost
    print(f"forecast from {cut}: train {n_train:,} rows, {len(ids):,} crates to score, estimate {cost:,} tokens")
    if args.dry_run or (RESULTS / "forecast.csv").exists():
        raise SystemExit
    if run.spent() + cost > run.CAP:
        raise SystemExit("would pass the token cap")
    before, t0 = run.api_usage(), time.time()
    model = TabPFNRel(model="client").fit(ctx, n_trials=0, seed=0, cache_dir=CACHE / "dfs")
    preds = model.predict(PredictiveQuery(entities=ids, at_timestamp="test_timestamp"))
    used = run.api_usage() - before
    preds = preds.rename(columns={"lapse_pred": "p_no_release"})[["crate_id", "p_no_release"]]
    out = describe(ids, cut).merge(preds, on="crate_id").sort_values("dependents", ascending=False)
    out["p_no_release"] = out.p_no_release.round(4)
    out.to_csv(RESULTS / "forecast.csv", index=False)
    store.save(
        f"lapse@{cut}", f"forecast-tabpfn-rel-{SCHEMA}", out.crate_id.to_numpy(), out.p_no_release.to_numpy(),
        features=f"dfs-{SCHEMA}", model="tabpfn-rel client", seed=0, train_rows=n_train, test_rows=len(ids),
        columns=513, tokens_estimated=cost, tokens_used=used, seconds=round(time.time() - t0),
    )
    print(f"done: {used:,} tokens, {time.time() - t0:.0f}s")
    print(out.head(20).to_string(index=False))
