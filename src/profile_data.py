"""Profile the prepared tables and write results/profile.md.

Row counts and date ranges, how fast the registry grew, the label rate at each
yearly cut, and the check that led to dropping crate_owners.
"""

import json
import warnings

import duckdb
import pandas as pd

from common import RESULTS, ROOT, TABLES, TASK_NAMES, label_table, load_context


def md(df):
    return df.to_markdown(index=False, floatfmt=".3f")


def main():
    warnings.filterwarnings("ignore")
    con = duckdb.connect()
    names = sorted(p.stem for p in TABLES.glob("*.parquet"))
    for n in names:
        con.execute(f"CREATE VIEW {n} AS SELECT * FROM '{TABLES}/{n}.parquet'")
    src = json.loads((ROOT / "data" / "source.json").read_text())
    out = [
        "# Data profile",
        "",
        f"crates.io database dump of {src['dump_timestamp'][:19]}Z "
        f"(sha256 `{src['archive_sha256'][:16]}...`).",
        "",
        "## Prepared tables",
        "",
    ]
    rows = []
    for n in names:
        cols = [r[0] for r in con.execute(f"DESCRIBE {n}").fetchall()]
        count = con.execute(f"SELECT count(*) FROM {n}").fetchone()[0]
        span = ""
        if "created_at" in cols:
            lo, hi = con.execute(f"SELECT min(created_at)::DATE, max(created_at)::DATE FROM {n}").fetchone()
            span = f"{lo} to {hi}"
        rows.append((n, count, len(cols), span))
    out += [md(pd.DataFrame(rows, columns=["table", "rows", "columns", "created_at"])), ""]

    out += ["## Growth of the registry", ""]
    growth = con.execute(
        """SELECT y AS year, new_crates, versions, crates_releasing, new_dependency_edges FROM
           (SELECT year(created_at) y, count(*) versions, count(DISTINCT crate_id) crates_releasing
            FROM versions GROUP BY 1)
           JOIN (SELECT year(created_at) y, count(*) new_crates FROM crates GROUP BY 1) USING (y)
           JOIN (SELECT year(created_at) y, count(*) new_dependency_edges FROM deps GROUP BY 1) USING (y)
           ORDER BY 1"""
    ).df()
    out += [md(growth), "", "2026 is not like the years before it: about half of all crates and "
            "versions in the dump were published in 2026. The test window is that year.", ""]

    out += ["## Labels at each yearly cut", ""]
    labels = {}
    for task in TASK_NAMES:
        labels[task] = label_table(load_context(task))
        t = labels[task].groupby(["split", "timestamp"], sort=False).y.agg(["size", "mean", "median"]).reset_index()
        t["timestamp"] = t.timestamp.dt.date
        t.columns = ["split", "cut", "rows", "mean", "median"]
        out += [f"### {task}", "", md(t), ""]

    out += [
        "## Why crate_owners is not used",
        "",
        "The dump lists only the owners a crate has today. Replayed at an earlier date, a crate "
        "whose owner changed since then shows no owner at all. For the crates scored in the lapse "
        "task:",
        "",
    ]
    con.register("l", labels["lapse"])
    leak = con.execute(
        """WITH a AS (
             SELECT l.timestamp, l.y, EXISTS (SELECT 1 FROM owners o WHERE o.crate_id = l.crate_id
                                               AND o.created_at <= l.timestamp) AS has_owner
             FROM l)
           SELECT strftime(timestamp, '%Y-%m-%d') AS cut, count(*) AS crates,
                  avg((NOT has_owner)::INT) AS no_owner_visible,
                  avg(y) FILTER (WHERE has_owner) AS lapse_rate_with_owner,
                  avg(y) FILTER (WHERE NOT has_owner) AS lapse_rate_without
           FROM a GROUP BY 1 ORDER BY 1"""
    ).df()
    out += [md(leak), "", "Having no visible owner means somebody took the crate over later, which is "
            "information from the future. The table is therefore left out, and maintainers are "
            "identified by who published each version (`versions.published_by`), which never changes.", ""]
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "profile.md").write_text("\n".join(out))
    print("\n".join(out))


if __name__ == "__main__":
    main()
