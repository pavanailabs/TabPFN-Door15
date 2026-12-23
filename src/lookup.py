"""Look a crate up: what its newest release depended on at the test date, what
the model said about each of those crates, and what happened in the year after.

    python src/lookup.py polars
    python src/lookup.py uv --run hand+lightgbm

Needs the downloaded dump (make data) and the saved predictions.
"""

import argparse

import duckdb

import store
from common import ROOT, TABLES

CUT = "2025-12-15"
RAW = ROOT / "data" / "raw" / "dump" / "dependencies.csv"


def lookup(name, run="tabpfn-rel-unrolled"):
    con = duckdb.connect()
    con.register("p", store.load_pred("lapse", run))
    return con.execute(
        f"""WITH latest AS (
                SELECT v.id FROM '{TABLES}/versions.parquet' v
                JOIN '{TABLES}/crates.parquet' c ON c.id = v.crate_id
                WHERE c.name = ? AND v.created_at <= TIMESTAMP '{CUT}'
                ORDER BY v.is_prerelease, v.created_at DESC LIMIT 1),
            d AS (
                SELECT crate_id::BIGINT AS dep_crate_id, min(kind::INTEGER) AS kind
                FROM read_csv('{RAW}', header=true, all_varchar=true)
                WHERE version_id::BIGINT = (SELECT id FROM latest) AND kind::INTEGER < 2
                GROUP BY 1),
            scored AS (SELECT *, percent_rank() OVER (ORDER BY pred) AS pct FROM p)
            SELECT c.name AS dependency,
                   round(s.pred, 3) AS p_no_release,
                   round(100 * s.pct) AS riskier_than_pct,
                   CASE s.y WHEN 1 THEN 'no release' WHEN 0 THEN 'released' END AS next_365_days
            FROM d
            JOIN '{TABLES}/crates.parquet' c ON c.id = d.dep_crate_id
            LEFT JOIN scored s ON s.crate_id = d.dep_crate_id
            ORDER BY s.pred DESC NULLS LAST, c.name""",
        [name],
    ).df()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("crate")
    ap.add_argument("--run", default="tabpfn-rel-unrolled")
    args = ap.parse_args()
    df = lookup(args.crate, args.run)
    scored = df.p_no_release.notna()
    print(f"{args.crate}: {len(df)} dependencies in its newest release on {CUT}, {scored.sum()} scored")
    print("(a crate is scored if it had a release in the year before that date)\n")
    print(df[scored].to_string(index=False))
    if (~scored).any():
        print("\nnot scored, already a year without a release: " + ", ".join(df[~scored].dependency))
