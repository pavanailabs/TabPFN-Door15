"""Turn the raw crates.io CSVs into the Parquet tables TabPFN-Rel reads.

Only three kinds of change are made, and each is listed in the README:
  - columns that change after a row is written, or that summarise later
    activity, are dropped (downloads, yanked, updated_at, crate-level
    description and links);
  - child rows without a date get the date of the version they belong to;
  - structured cells (semver strings, JSON, arrays) are parsed into numbers.
No row is filtered out, except a crate's dependency on itself.
"""

from pathlib import Path

import duckdb

RAW = Path("data/raw/dump")
OUT = Path("data/tables")


def src(table):
    return (
        f"read_csv('{RAW}/{table}.csv', header=true, all_varchar=true, "
        "quote='\"', escape='\"', max_line_size=200000000)"
    )


def write(con, name, sql):
    path = OUT / f"{name}.parquet"
    con.execute(f"COPY ({sql}) TO '{path}' (FORMAT parquet, COMPRESSION zstd)")
    n = con.execute(f"SELECT count(*) FROM '{path}'").fetchone()[0]
    print(f"{name:<18} {n:>12,} rows", flush=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute("SET threads=16; SET memory_limit='40GB'; SET TimeZone='UTC'")

    # Entity table. The crate-level description, readme and URLs hold the
    # latest release's values, so they are left out.
    write(
        con,
        "crates",
        f"""SELECT id::BIGINT AS id, name,
                   created_at::TIMESTAMPTZ::TIMESTAMP AS created_at
            FROM {src('crates')}""",
    )

    con.execute(
        f"""CREATE TEMP TABLE v AS
            SELECT id::BIGINT AS id, crate_id::BIGINT AS crate_id,
                   created_at::TIMESTAMPTZ::TIMESTAMP AS created_at,
                   published_by::BIGINT AS published_by,
                   num, license, edition, rust_version, has_lib, crate_size,
                   bin_names, features, linecounts, trustpub_data, links,
                   keywords, categories
            FROM {src('versions')}"""
    )
    write(
        con,
        "versions",
        r"""SELECT id, crate_id, created_at, published_by,
                   TRY_CAST(regexp_extract(num, '^(\d+)\.(\d+)\.(\d+)', 1) AS DOUBLE) AS major,
                   TRY_CAST(regexp_extract(num, '^(\d+)\.(\d+)\.(\d+)', 2) AS DOUBLE) AS minor,
                   TRY_CAST(regexp_extract(num, '^(\d+)\.(\d+)\.(\d+)', 3) AS DOUBLE) AS patch,
                   regexp_matches(num, '^\d+\.\d+\.\d+-') AS is_prerelease,
                   license,
                   TRY_CAST(edition AS INTEGER) AS edition,
                   TRY_CAST(regexp_extract(rust_version, '^1\.(\d+)', 1) AS INTEGER) AS msrv_minor,
                   has_lib = 't' AS has_lib,
                   crate_size::BIGINT AS crate_size,
                   CASE WHEN bin_names IS NULL OR bin_names = '{}' THEN 0
                        ELSE len(string_split(bin_names, ',')) END AS n_bins,
                   TRY_CAST(json_array_length(json_keys(features::JSON)) AS INTEGER) AS n_features,
                   TRY_CAST(linecounts::JSON ->> 'total_code_lines' AS BIGINT) AS code_lines,
                   TRY_CAST(linecounts::JSON ->> 'total_comment_lines' AS BIGINT) AS comment_lines,
                   TRY_CAST(json_array_length(json_keys(linecounts::JSON -> 'languages')) AS INTEGER) AS n_languages,
                   (trustpub_data IS NOT NULL AND trustpub_data <> '') AS trusted_publish,
                   links IS NOT NULL AS links_native
            FROM v""",
    )

    # crate_owners lists only the owners a crate has today, so it cannot be
    # replayed: a crate whose owner changed later shows no owner at earlier
    # dates. It is not given to the models (see README). It is used once, below,
    # to help mark dependencies between crates of the same maintainer.
    con.execute(
        f"""CREATE TEMP TABLE o AS
            SELECT crate_id::BIGINT AS crate_id,
                   CASE WHEN owner_kind = '0' THEN owner_id::BIGINT END AS user_id,
                   CASE WHEN owner_kind = '1' THEN owner_id::BIGINT END AS team_id,
                   created_at::TIMESTAMPTZ::TIMESTAMP AS created_at
            FROM {src('crate_owners')}"""
    )
    write(con, "owners", "SELECT * FROM o ORDER BY created_at, crate_id")
    con.execute(
        """CREATE TEMP TABLE pub AS
           SELECT crate_id, published_by AS user_id, min(created_at) AS created_at
           FROM v WHERE published_by IS NOT NULL GROUP BY 1, 2"""
    )

    # One row per (dependent crate, dependency crate), dated at the first
    # version of the dependent that declared it. kind: 0 normal, 1 build, 2 dev.
    # same_maintainer: by that date one user had published both crates, or the
    # two crates had an owner in common.
    con.execute(
        f"""CREATE TEMP TABLE e AS
            WITH d AS (
                SELECT v.crate_id, d.crate_id::BIGINT AS dep_crate_id,
                       v.created_at, d.kind::INTEGER AS kind,
                       d.optional = 't' AS optional
                FROM {src('dependencies')} d JOIN v ON v.id = d.version_id::BIGINT
                WHERE v.crate_id <> d.crate_id::BIGINT),
            r AS (
                SELECT *, row_number() OVER (
                    PARTITION BY crate_id, dep_crate_id
                    ORDER BY created_at, kind, optional) AS rn
                FROM d)
            SELECT row_number() OVER (ORDER BY created_at, crate_id, dep_crate_id) AS id,
                   crate_id, dep_crate_id, created_at, kind, optional
            FROM r WHERE rn = 1"""
    )
    same = " UNION ".join(
        f"""SELECT e.id FROM e
            JOIN {t} a ON a.crate_id = e.crate_id AND a.created_at <= e.created_at
            JOIN {t} b ON b.crate_id = e.dep_crate_id AND b.{k} = a.{k}
                      AND b.created_at <= e.created_at"""
        for t, k in (("pub", "user_id"), ("o", "user_id"), ("o", "team_id"))
    )
    write(
        con,
        "deps",
        f"""SELECT e.*, e.id IN ({same}) AS same_maintainer FROM e ORDER BY e.id""",
    )
    # Ids only: no logins, names or avatars.
    write(con, "users", f"SELECT id::BIGINT AS id FROM {src('users')}")

    # Keywords and categories come from each version's own list, so a link is
    # dated at the first version that carried it.
    write(
        con,
        "keywords",
        f"""SELECT id::BIGINT AS id, keyword,
                   created_at::TIMESTAMPTZ::TIMESTAMP AS created_at
            FROM {src('keywords')}""",
    )
    write(
        con,
        "categories",
        f"""SELECT id::BIGINT AS id, slug, category,
                   created_at::TIMESTAMPTZ::TIMESTAMP AS created_at
            FROM {src('categories')}""",
    )
    for name, col, dim, key, fk in [
        ("crate_keywords", "keywords", "keywords", "keyword", "keyword_id"),
        ("crate_categories", "categories", "categories", "slug", "category_id"),
    ]:
        write(
            con,
            name,
            f"""WITH e AS (
                    SELECT crate_id, created_at,
                           lower(trim(unnest(string_split(trim({col}, '{{}}'), ',')), '"')) AS item
                    FROM v WHERE {col} IS NOT NULL AND {col} <> '{{}}'),
                f AS (
                    SELECT crate_id, item, min(created_at) AS created_at
                    FROM e GROUP BY 1, 2)
                SELECT row_number() OVER (ORDER BY f.created_at, f.crate_id, k.id) AS id,
                       f.crate_id, k.id AS {fk}, f.created_at
                FROM f JOIN '{OUT}/{dim}.parquet' k ON lower(k.{key}) = f.item""",
        )

    print("\nforeign keys: rows without a parent")
    for child, col, parent in [
        ("versions", "crate_id", "crates"),
        ("versions", "published_by", "users"),
        ("deps", "crate_id", "crates"),
        ("deps", "dep_crate_id", "crates"),
        ("crate_keywords", "crate_id", "crates"),
        ("crate_categories", "crate_id", "crates"),
    ]:
        n, null, dangling = con.execute(
            f"""SELECT count(*), count(*) FILTER (WHERE c.{col} IS NULL),
                       count(*) FILTER (WHERE c.{col} IS NOT NULL AND p.id IS NULL)
                FROM '{OUT}/{child}.parquet' c
                LEFT JOIN '{OUT}/{parent}.parquet' p ON p.id = c.{col}"""
        ).fetchone()
        print(f"  {child}.{col} -> {parent}: {null:,} null, {dangling:,} dangling of {n:,}")


if __name__ == "__main__":
    main()
