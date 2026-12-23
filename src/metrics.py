"""Scores and paired bootstrap intervals, all from saved predictions."""

import numpy as np
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score

BINARY = ["auroc", "ap", "p@100", "p@1000"]
REGRESSION = ["mae", "spearman", "mae_log"]


def precision_at(y, p, k):
    k = min(k, len(y))
    top = np.argsort(-p, kind="stable")[:k]
    return float(np.mean(y[top]))


def score(y, p, kind):
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    if kind == "binary":
        return {
            "auroc": roc_auc_score(y, p),
            "ap": average_precision_score(y, p),
            "p@100": precision_at(y, p, 100),
            "p@1000": precision_at(y, p, 1000),
        }
    return {
        "mae": float(np.mean(np.abs(y - p))),
        "spearman": float(spearmanr(y, p).statistic),
        "mae_log": float(np.mean(np.abs(np.log1p(y) - np.log1p(np.clip(p, 0, None))))),
    }


def _auc(y, p):
    # rank form of AUROC, quick enough to run inside the bootstrap
    r = rankdata(p)
    n1 = y.sum()
    n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def paired_bootstrap(y, a, b, metric, n=2000, seed=0):
    """Difference a - b on the same resampled rows: mean and 95% interval."""
    y, a, b = (np.asarray(v, dtype=float) for v in (y, a, b))
    f = {
        "auroc": _auc,
        "ap": average_precision_score,
        "mae": lambda y, p: np.mean(np.abs(y - p)),
        "spearman": lambda y, p: spearmanr(y, p).statistic,
    }[metric]
    rng = np.random.default_rng(seed)
    diffs = np.empty(n)
    for i in range(n):
        idx = rng.integers(0, len(y), len(y))
        diffs[i] = f(y[idx], a[idx]) - f(y[idx], b[idx])
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return float(f(y, a) - f(y, b)), float(lo), float(hi)
