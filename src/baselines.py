"""Everything that costs no tokens: floors, single-column rules and LightGBM
on hand-built features and on TabPFN-Rel's own feature matrices.

    python src/baselines.py lapse

Tuning uses the validation year only; the chosen setting is then refit on
train + validation and scored on the test year.
"""

import argparse
import itertools
import json
import time
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd

import features_dfs
import features_hand
import store
from common import SCHEMAS, TASK_NAMES, kind_of
from metrics import score

KEYS = ["split", "timestamp", "crate_id", "y", "_timestamp", "_crate_id", "_y"]
GRID = [
    dict(num_leaves=nl, min_child_samples=mc, colsample_bytree=cs)
    for nl, mc, cs in itertools.product([15, 63], [20, 200], [0.5])
]


def val_score(y, p, kind):
    s = score(y, p, kind)
    return s["auroc"] if kind == "binary" else -s["mae"]


def prepare(train, test):
    """Feature frames for LightGBM: drop keys and the entity id, align categories."""
    cols = [c for c in train.columns if c not in KEYS and c != "crate_id"]
    Xa, Xb = train[cols].copy(), test[cols].copy()
    for c in cols:
        if Xa[c].dtype == object or str(Xa[c].dtype) in ("bool", "boolean", "category", "string"):
            cats = pd.Categorical(Xa[c].astype("string")).categories
            Xa[c] = pd.Categorical(Xa[c].astype("string"), categories=cats)
            Xb[c] = pd.Categorical(Xb[c].astype("string"), categories=cats)
    Xa.columns = Xb.columns = [f"f{i}" for i in range(len(cols))]
    return Xa, Xb, cols


def fit_lgb(Xa, ya, Xb, kind, params, rounds=None, Xv=None, yv=None, log_target=False):
    if kind == "binary":
        objective = dict(objective="binary", metric="auc")
    elif log_target:
        objective, ya = dict(objective="l2", metric="l1"), np.log1p(ya)
        yv = None if yv is None else np.log1p(yv)
    else:
        objective = dict(objective="l1", metric="l1")
    model = lgb.LGBMRegressor if kind == "regression" else lgb.LGBMClassifier
    m = model(
        n_estimators=rounds or 4000, learning_rate=0.03, subsample=1.0, max_cat_to_onehot=8,
        cat_smooth=20, random_state=0, n_jobs=8, verbose=-1, **objective, **params,
    )
    if Xv is not None:
        m.fit(Xa, ya, eval_set=[(Xv, yv)], callbacks=[lgb.early_stopping(150, verbose=False)])
    else:
        m.fit(Xa, ya)
    p = m.predict(Xb) if kind == "regression" else m.predict_proba(Xb)[:, 1]
    if kind == "regression" and log_target:
        p = np.expm1(p)
    return (np.clip(p, 0, None) if kind == "regression" else p), m


def tuned_lgb(task, name, inner_train, inner_val, outer_train, outer_test, ycol, idcol):
    """Pick a setting on validation, refit on train + validation, predict test."""
    kind = kind_of(task)
    t0 = time.time()
    Xa, Xv, _ = prepare(inner_train, inner_val)
    ya, yv = inner_train[ycol].to_numpy(float), inner_val[ycol].to_numpy(float)
    targets = [False, True] if kind == "regression" else [False]
    best = None
    for params, log_target in itertools.product(GRID, targets):
        p, m = fit_lgb(Xa, ya, Xv, kind, params, Xv=Xv, yv=yv, log_target=log_target)
        s = val_score(yv, p, kind)
        if best is None or s > best[0]:
            best = (s, params, log_target, m.best_iteration_)
    s, params, log_target, rounds = best
    Xa, Xb, cols = prepare(outer_train, outer_test)
    p, m = fit_lgb(
        Xa, outer_train[ycol].to_numpy(float), Xb, kind, params,
        rounds=int(rounds * 1.2) + 1, log_target=log_target,
    )
    gain = pd.Series(m.booster_.feature_importance("gain"), index=cols).sort_values(ascending=False)
    out = store.RESULTS / "importance" / f"{task}-{name}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    (gain / gain.sum()).head(40).round(5).to_csv(out, header=["gain_share"])
    store.save(
        task, name, outer_test[idcol].to_numpy(), p, features=name.split("+")[0], model="lightgbm",
        seed=0, train_rows=len(Xa), test_rows=len(Xb), columns=len(cols), val_score=round(abs(s), 5),
        config=json.dumps({**params, "rounds": int(rounds * 1.2) + 1, "log_target": log_target}),
        seconds=round(time.time() - t0),
    )
    print(f"  {name}: validation {abs(s):.4f} with {params}, {time.time() - t0:.0f}s", flush=True)


def simple(task, hand):
    """Floors and single-column rules. Rule columns are picked on validation."""
    kind = kind_of(task)
    fit = hand[hand.split != "test"]
    val, test = hand[hand.split == "val"], hand[hand.split == "test"]
    ids = test.crate_id.to_numpy()
    base = fit.y.mean() if kind == "binary" else fit.y.median()
    common = dict(seed=0, train_rows=len(fit), test_rows=len(test))

    store.save(task, "constant", ids, np.full(len(test), base), features="none", model="constant", **common)
    per = test.past_label_mean.fillna(base).to_numpy(float)
    store.save(task, "own-history", ids, per, features="past labels", model="mean of the crate's past labels", **common)

    if kind == "regression":
        store.save(
            task, "same-as-last-year", ids, test.outside_dependents_365.fillna(0).to_numpy(float),
            features="1 column", model="new dependents in the past 365 days", **common,
        )
        return
    # best single column, either direction, chosen on the validation year
    numeric = [c for c in hand.columns if c not in KEYS and pd.api.types.is_numeric_dtype(hand[c])]
    best = None
    for c in numeric:
        v = val[c].astype(float)
        if v.notna().sum() < 100 or v.nunique() < 2:
            continue
        s = score(val.y, v.fillna(v.median()), kind)["auroc"]
        sign = 1 if s >= 0.5 else -1
        if best is None or max(s, 1 - s) > best[0]:
            best = (max(s, 1 - s), c, sign)
    s, c, sign = best
    p = sign * test[c].astype(float).fillna(val[c].astype(float).median())
    store.save(
        task, "best-single-column", ids, p.to_numpy(), features="1 column",
        model=f"{'' if sign > 0 else 'minus '}{c}", val_score=round(s, 5), columns=1, **common,
    )
    print(f"  best single column: {'-' if sign < 0 else ''}{c}, validation {s:.4f}")
    if task.startswith("lapse"):
        store.save(
            task, "days-since-release", ids, test.days_since_release.to_numpy(float),
            features="1 column", model="days since last release", columns=1, **common,
        )


def run(task, schemas):
    hand = features_hand.path(task)
    hand = pd.read_parquet(hand) if hand.exists() else features_hand.build(task)
    store.save_labels(task, hand)
    if not store.done(task, "constant"):
        simple(task, hand)
    if not store.done(task, "hand+lightgbm"):
        tr, va = hand[hand.split == "train"], hand[hand.split == "val"]
        tuned_lgb(task, "hand+lightgbm", tr, va, hand[hand.split != "test"], hand[hand.split == "test"], "y", "crate_id")
    for schema in schemas:
        name = f"dfs-{schema}+lightgbm"
        if store.done(task, name) or not features_dfs.path(task, schema, "outer_test").exists():
            continue
        f = features_dfs.load(task, schema)
        tuned_lgb(task, name, f["inner_train"], f["inner_val"], f["outer_train"], f["outer_test"], "_y", "_crate_id")
    name = "dfs-plain-noids+lightgbm"
    if "plain" in schemas and features_dfs.path(task, "plain", "outer_test").exists() and not store.done(task, name):
        f = {k: features_dfs.drop_key_modes(v) for k, v in features_dfs.load(task, "plain").items()}
        tuned_lgb(task, name, f["inner_train"], f["inner_val"], f["outer_train"], f["outer_test"], "_y", "_crate_id")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("tasks", nargs="*", default=TASK_NAMES)
    ap.add_argument("--schemas", nargs="*", default=list(SCHEMAS))
    args = ap.parse_args()
    warnings.filterwarnings("ignore")
    for task in args.tasks:
        print(task, flush=True)
        run(task, args.schemas)
        labels = store.load_labels(task)
        for p in sorted((store.PREDS / task).glob("*.parquet")):
            s = score(*store.load_pred(task, p.stem)[["y", "pred"]].to_numpy().T, kind_of(task))
            print(f"  {p.stem:<28}" + "  ".join(f"{k} {v:.4f}" for k, v in s.items()))
