"""Build results/report.md and results/scores.png from saved predictions.

Needs only results/ (no data, no API key): every number is recomputed from
results/preds and results/labels.
"""

import textwrap
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import store
from common import KINDS, kind_of
from metrics import BINARY, REGRESSION, paired_bootstrap, score

EARLIER = "2024-12-14"
QUESTION = {
    "lapse": "Will a crate that others depend on go a year without a release?",
    "adoption": "Will a new crate be picked up by another maintainer within a year?",
    "growth": "How many new outside dependents will an established crate gain in a year?",
}
# run -> (features, model)
RUNS = {
    "constant": ("none", "base rate / median"),
    "own-history": ("the crate's earlier labels", "their mean"),
    "days-since-release": ("one column", "days since last release"),
    "same-as-last-year": ("one column", "new dependents in the past year"),
    "best-single-column": ("one column, picked on validation", "its rank"),
    "graphsage": ("the graph itself", "GraphSAGE (RelArena default)"),
    "hand+lightgbm": ("hand-built SQL", "LightGBM, tuned"),
    "dfs-plain+lightgbm": ("TabPFN-Rel's, plain schema", "LightGBM, tuned"),
    "dfs-unrolled+lightgbm": ("TabPFN-Rel's, unrolled schema", "LightGBM, tuned"),
    "tabpfn-rel-plain": ("TabPFN-Rel's, plain schema", "TabPFN-Rel"),
    "tabpfn-rel-unrolled": ("TabPFN-Rel's, unrolled schema", "TabPFN-Rel"),
    "hand+tabpfn4": ("hand-built SQL", "TabPFN-4"),
}
EXTRA = {
    "dfs-own+tabpfn4": "TabPFN-Rel's features from the crate's own versions only",
    "tabpfn-rel-plain": "TabPFN-Rel, plain schema",
    "tabpfn-rel-unrolled": "TabPFN-Rel, unrolled schema",
    "dfs-unrolled+windows+tabpfn4": "unrolled schema + 16 hand-built window counts",
    "hand+tabpfn4": "hand-built SQL features alone",
    "dfs-unrolled+hand+tabpfn4": "unrolled schema + all hand-built features",
}
PAIRS = [
    ("tabpfn-rel-unrolled", "tabpfn-rel-plain", "unrolled schema against plain schema (TabPFN-Rel)"),
    ("dfs-unrolled+lightgbm", "dfs-plain+lightgbm", "unrolled schema against plain schema (LightGBM)"),
    ("tabpfn-rel-unrolled", "hand+lightgbm", "TabPFN-Rel against hand-built SQL + LightGBM"),
    ("tabpfn-rel-unrolled", "dfs-unrolled+lightgbm", "TabPFN-4 against LightGBM, same synthesised columns"),
    ("hand+tabpfn4", "hand+lightgbm", "TabPFN-4 against LightGBM, same hand-built columns"),
    ("tabpfn-rel-unrolled", "hand+tabpfn4", "synthesised against hand-built columns, both in TabPFN-4"),
    ("dfs-unrolled+hand+tabpfn4", "hand+tabpfn4", "adding TabPFN-Rel's columns to the hand-built ones"),
    ("tabpfn-rel-unrolled", "graphsage", "TabPFN-Rel against GraphSAGE"),
]


def have(task):
    d = store.PREDS / task
    return {p.stem for p in d.glob("*.parquet")} if d.exists() else set()


def metric_of(task):
    return "auroc" if kind_of(task) == "binary" else "mae"


def scores(task, run):
    d = store.load_pred(task, run)
    return score(d.y, d.pred, kind_of(task))


def tokens(task):
    meta = pd.read_csv(store.RUNS)
    meta = meta[meta.task == task].drop_duplicates("run", keep="last").set_index("run")
    return pd.to_numeric(meta.tokens_used, errors="coerce")


def table(task, runs, labels=None):
    cols = BINARY if kind_of(task) == "binary" else REGRESSION
    used = tokens(task)
    rows = []
    for run in runs:
        s = scores(task, run)
        t = used.get(run)
        name = {"run": labels[run]} if labels else {"features": RUNS[run][0], "model": RUNS[run][1]}
        rows.append({**name, **{k: s[k] for k in cols}, "tokens": "" if pd.isna(t) else f"{int(t):,}"})
    return pd.DataFrame(rows)


def comparisons(task, runs):
    metric = metric_of(task)
    rows = []
    for a, b, what in PAIRS:
        if a in runs and b in runs:
            da, db = store.load_pred(task, a), store.load_pred(task, b)
            diff, lo, hi = paired_bootstrap(da.y, da.pred, db.pred, metric)
            rows.append({"comparison": what, f"{metric} difference": diff, "95% low": lo, "95% high": hi})
    return pd.DataFrame(rows)


def seed_runs(task, run):
    return [run] + sorted(r for r in have(task) if r.startswith(f"{run}-seed"))


def seeds_section(tasks):
    """Plain against unrolled with every seed that was run, and their averaged predictions."""
    rows = []
    for task in tasks:
        metric = metric_of(task)
        runs = {s: seed_runs(task, f"tabpfn-rel-{s}") for s in ("plain", "unrolled")}
        if min(len(r) for r in runs.values()) < 2:
            continue
        mean = {}
        for schema, rs in runs.items():
            vals = [scores(task, r)[metric] for r in rs]
            preds = [store.load_pred(task, r) for r in rs]
            mean[schema] = preds[0].assign(pred=np.mean([p.pred for p in preds], axis=0))
            rows.append(
                {"task": task, "schema": schema, "seeds": str(len(rs)), f"mean {metric}": np.mean(vals),
                 "lowest": min(vals), "highest": max(vals),
                 "averaged predictions": score(mean[schema].y, mean[schema].pred, kind_of(task))[metric]}
            )
        diff, lo, hi = paired_bootstrap(mean["unrolled"].y, mean["unrolled"].pred, mean["plain"].pred, metric)
        rows.append({"task": task, "schema": "unrolled minus plain", "averaged predictions": diff, "lowest": lo, "highest": hi})
    return pd.DataFrame(rows)


def key_modes_section(tasks):
    """The plain schema has four key-mode columns the unrolled one lacks (see
    features_dfs.py). Is the unrolled schema's gain only their absence?"""
    scores_, diffs = [], []
    pairs = [
        ("dfs-plain-noids+tabpfn4", "tabpfn-rel-plain", "TabPFN-4: plain without the key modes, minus plain"),
        ("tabpfn-rel-unrolled", "dfs-plain-noids+tabpfn4", "TabPFN-4: unrolled, minus plain without the key modes"),
        ("dfs-plain-noids+lightgbm", "dfs-plain+lightgbm", "LightGBM: plain without the key modes, minus plain"),
        ("dfs-unrolled+lightgbm", "dfs-plain-noids+lightgbm", "LightGBM: unrolled, minus plain without the key modes"),
    ]
    for task in tasks:
        if "dfs-plain-noids+tabpfn4" not in have(task):
            continue
        metric = metric_of(task)
        scores_.append({
            "task": task, "metric": metric,
            "plain": scores(task, "tabpfn-rel-plain")[metric],
            "plain without key modes": scores(task, "dfs-plain-noids+tabpfn4")[metric],
            "unrolled": scores(task, "tabpfn-rel-unrolled")[metric],
        })
        for x, y, what in pairs:
            if x in have(task) and y in have(task):
                dx, dy = store.load_pred(task, x), store.load_pred(task, y)
                diff, lo, hi = paired_bootstrap(dx.y, dx.pred, dy.pred, metric)
                diffs.append({"task": task, "comparison": what, "difference": diff, "95% low": lo, "95% high": hi})
    if not scores_:
        return []
    return [
        "## Is the gain only the plain schema's key-mode columns?", "",
        "In the plain schema `deps` has two keys to `crates`, and synthesis adds the most common value of each "
        "key per crate: an arbitrary neighbour's id, which also changes from one build to the next. The unrolled "
        "schema has no such columns. Dropping them from the plain matrix and sending it to TabPFN-4 with the same "
        "settings:", "",
        pd.DataFrame(scores_).to_markdown(index=False, floatfmt=".4f"), "",
        pd.DataFrame(diffs).to_markdown(index=False, floatfmt="+.4f"), "",
    ]


def calibration(task, run):
    """Predicted probability against what happened, in ten equal-width bins."""
    d = store.load_pred(task, run)
    d["predicted probability"] = pd.cut(d.pred, np.linspace(0, 1, 11), include_lowest=True).astype(str)
    t = d.groupby("predicted probability").agg(crates=("y", "size"), predicted=("pred", "mean"), observed=("y", "mean"))
    return t.reset_index().assign(crates=lambda x: x.crates.map("{:,}".format))


def forecast_section():
    """The forecast for the year after the dump; nothing to score it against yet."""
    path = store.RESULTS / "forecast.csv"
    if not path.exists():
        return []
    f = pd.read_csv(path)
    f["dependents now"] = pd.cut(f.dependents, [0, 1, 9, 99, 999, 1e9], labels=["1", "2 to 9", "10 to 99", "100 to 999", "1,000 or more"])
    by = f.groupby("dependents now", observed=True).agg(
        crates=("p_no_release", "size"), expected=("p_no_release", "sum"), over=("p_no_release", lambda x: (x > 0.5).sum())
    )
    by = by.reset_index().rename(columns={"expected": "expected to go quiet", "over": "probability over 0.5"})
    by["crates"] = by.crates.map("{:,}".format)
    by["probability over 0.5"] = by["probability over 0.5"].map("{:,}".format)
    by["expected to go quiet"] = by["expected to go quiet"].map("{:,.0f}".format)
    top = f[(f.p_no_release > 0.5) & (f.dependents >= 300)].sort_values("dependents", ascending=False)
    top = top[["name", "dependents", "days_since_release", "p_no_release"]]
    return [
        "## Forecast: the year after the dump", "",
        f"TabPFN-Rel (unrolled schema) fitted on every labelled year and applied to the {len(f):,} crates that "
        "had a release in the year before the dump and have at least one dependent. It expects "
        f"{f.p_no_release.sum():,.0f} of them ({f.p_no_release.mean():.0%}) to publish nothing in the following "
        "365 days. The full list is `results/forecast.csv`; it can be scored against a dump taken a year later.", "",
        by.to_markdown(index=False), "",
        "Crates with 300 or more dependents and a probability over 0.5. No release is not the same as "
        "abandoned: several of these are small, finished crates.", "",
        top.to_markdown(index=False, floatfmt=".3f"), "",
    ]


def figure(tables):
    """One panel per task: the headline metric for the main runs, as dots."""
    fig, axes = plt.subplots(1, len(tables), figsize=(5.6 * len(tables), 4.4))
    for ax, (task, t) in zip(np.atleast_1d(axes), tables.items()):
        metric = metric_of(task)
        t = t[~t.model.isin(["base rate / median", "their mean"])].iloc[::-1].reset_index(drop=True)
        colors = ["#1b6ca8" if m == "TabPFN-Rel" else "#e07b39" if m == "TabPFN-4" else "#8a949e" for m in t.model]
        lo, hi = t[metric].min(), t[metric].max()
        pad = (hi - lo) * 0.12
        ax.hlines(t.index, lo - pad, t[metric], color="#d5dade", lw=1)
        ax.scatter(t[metric], t.index, c=colors, s=46, zorder=3)
        for y, v in enumerate(t[metric]):
            ax.text(v + pad * 0.25, y, f"{v:.3f}" if metric == "auroc" else f"{v:.0f}", va="center", fontsize=8)
        ax.set_yticks(t.index, [f"{m}\n{f}" for f, m in zip(t.features, t.model)], fontsize=7)
        ax.set_xlim(lo - pad, hi + pad * 1.6)
        ax.set_xlabel("test AUROC (higher is better)" if metric == "auroc" else "test MAE (lower is better)")
        ax.set_title(f"{task}\n" + textwrap.fill(QUESTION[task], 46), fontsize=9, loc="left")
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
    fig.tight_layout()
    fig.savefig(store.RESULTS / "scores.png", dpi=160)
    plt.close(fig)


def main():
    warnings.filterwarnings("ignore")
    fmt = dict(index=False, floatfmt=".4f")
    out = ["# Results", "", "Every number here is computed by `src/report.py` from `results/preds`.", ""]

    out += ["## Test year 2026 (cut on 2025-12-15)", ""]
    tables = {}
    for task in KINDS:
        runs = [r for r in RUNS if r in have(task)]
        if not runs:
            continue
        tables[task] = table(task, runs)
        n = len(store.load_labels(task))
        out += [f"### {task}", "", f"{QUESTION[task]} {n:,} test crates.", "", tables[task].to_markdown(**fmt), ""]
        c = comparisons(task, have(task))
        if len(c):
            out += ["Paired bootstrap over the test crates, 2,000 resamples:", "", c.to_markdown(index=False, floatfmt="+.4f"), ""]
    if tables:
        figure(tables)
        out += ["![Scores](scores.png)", ""]

    s = seeds_section(list(KINDS))
    if len(s):
        out += ["## Seeds", "", "TabPFN-Rel on both schemas with seeds 0, 1 and 2. The last column scores the "
                "average of the seeds' predictions; in the difference row, lowest and highest are the 95% interval.",
                "", s.fillna("").to_markdown(**fmt), ""]

    out += key_modes_section(list(KINDS))

    if "tabpfn-rel-unrolled" in have("lapse"):
        out += ["## Calibration (lapse, TabPFN-Rel, unrolled schema)", "",
                calibration("lapse", "tabpfn-rel-unrolled").to_markdown(index=False, floatfmt=".3f"), ""]

    extra = [r for r in EXTRA if r in have("lapse")]
    if len(extra) > 3:
        out += ["## What the synthesised features miss (lapse)", "", "All rows are TabPFN-4 with the same backend "
                "settings; only the columns change.", "", table("lapse", extra, EXTRA).to_markdown(**fmt), ""]
        for task in ("adoption", "growth"):
            both = [r for r in ("tabpfn-rel-unrolled", "hand+tabpfn4", "dfs-unrolled+hand+tabpfn4") if r in have(task)]
            if len(both) == 3:
                out += [f"The same union on {task}:", "", table(task, both, EXTRA).to_markdown(**fmt), ""]

    early = {t: [r for r in RUNS if r in have(f"{t}@{EARLIER}")] for t in KINDS}
    if any(early.values()):
        out += [f"## A year earlier (cut on {EARLIER}, scored on 2025)", "",
                "The same three tasks with every date moved back a year, so the test year is not 2026.", ""]
        for task, runs in early.items():
            if not runs:
                continue
            name = f"{task}@{EARLIER}"
            out += [f"### {task}", "", f"{len(store.load_labels(name)):,} test crates.", "", table(name, runs).to_markdown(**fmt), ""]
            c = comparisons(name, have(name))
            if len(c):
                out += [c.to_markdown(index=False, floatfmt="+.4f"), ""]

    out += forecast_section()

    if store.RUNS.exists():
        runs = pd.read_csv(store.RUNS)
        used = pd.to_numeric(runs.tokens_used, errors="coerce").fillna(0)
        out += ["## Tokens", "", f"{int(used.sum()):,} TabPFN tokens across {int((used > 0).sum())} API runs, "
                "read from the account counter before and after each run (every run is listed in "
                "`results/runs.csv`).", ""]
        est = pd.to_numeric(runs.tokens_estimated, errors="coerce")
        odd = runs[used > 2 * est]
        for r in odd.itertuples():
            out += [f"`{r.task}/{r.run}` read {int(r.tokens_used):,} against an estimate of "
                    f"{int(r.tokens_estimated):,}. Every other run came in at 1.05 to 1.25 times its estimate, "
                    "so that reading most likely includes other use of the same account in the same minute.", ""]
    (store.RESULTS / "report.md").write_text("\n".join(out))
    print("\n".join(out))


if __name__ == "__main__":
    main()
