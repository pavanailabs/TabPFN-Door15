-- Hand-built features: the flat table a careful analyst would write for these
-- tasks. One row per (crate_id, timestamp) in `anchors`. Every source table is
-- cut at the anchor's timestamp, so nothing from the label window gets in.
-- Inputs: anchors, crates, versions, deps, crate_keywords, crate_categories,
-- categories.

CREATE OR REPLACE TEMP TABLE ts AS SELECT DISTINCT timestamp FROM anchors;

-- Releases with the gap to the crate's previous release.
CREATE OR REPLACE TEMP TABLE rel AS
SELECT *,
  date_diff('second', lag(created_at) OVER (PARTITION BY crate_id ORDER BY created_at),
            created_at) / 86400.0 AS gap
FROM versions;

-- Release history of every crate at each anchor date. Used for the crate
-- itself and again for its dependencies, dependents and maintainers' other crates.
CREATE OR REPLACE TEMP TABLE crate_t AS
SELECT t.timestamp, r.crate_id,
  count(*) AS n_versions,
  date_diff('second', max(r.created_at), t.timestamp) / 86400.0 AS days_since_release,
  date_diff('second', min(r.created_at), t.timestamp) / 86400.0 AS age_days,
  count(*) FILTER (WHERE r.created_at > t.timestamp - INTERVAL 30 DAY) AS rel_30,
  count(*) FILTER (WHERE r.created_at > t.timestamp - INTERVAL 90 DAY) AS rel_90,
  count(*) FILTER (WHERE r.created_at > t.timestamp - INTERVAL 180 DAY) AS rel_180,
  count(*) FILTER (WHERE r.created_at > t.timestamp - INTERVAL 365 DAY) AS rel_365,
  count(*) FILTER (WHERE r.created_at <= t.timestamp - INTERVAL 365 DAY
                     AND r.created_at > t.timestamp - INTERVAL 730 DAY) AS rel_year2,
  count(*) FILTER (WHERE r.created_at <= t.timestamp - INTERVAL 730 DAY
                     AND r.created_at > t.timestamp - INTERVAL 1095 DAY) AS rel_year3,
  count(DISTINCT date_trunc('month', r.created_at))
    FILTER (WHERE r.created_at > t.timestamp - INTERVAL 365 DAY) AS active_months_365,
  avg(r.gap) AS gap_mean,
  median(r.gap) AS gap_median,
  stddev(r.gap) AS gap_std,
  max(r.gap) AS gap_max,
  arg_max(r.gap, r.created_at) AS gap_last,
  avg(r.gap) FILTER (WHERE r.created_at > t.timestamp - INTERVAL 365 DAY) AS gap_mean_365,
  count(*) FILTER (WHERE r.is_prerelease) AS n_prerelease,
  count(*) FILTER (WHERE r.is_prerelease
                     AND r.created_at > t.timestamp - INTERVAL 365 DAY) AS prerelease_365,
  count(DISTINCT r.major) AS n_majors,
  count(DISTINCT (r.major, r.minor)) AS n_minors,
  count(DISTINCT r.published_by) AS n_publishers,
  count(DISTINCT r.published_by)
    FILTER (WHERE r.created_at > t.timestamp - INTERVAL 365 DAY) AS n_publishers_365,
  arg_max(r.published_by, r.created_at) AS last_publisher,
  arg_max(r.major, r.created_at) AS major,
  arg_max(r.minor, r.created_at) AS minor,
  arg_max(r.patch, r.created_at) AS patch,
  arg_max(r.is_prerelease, r.created_at) AS is_prerelease,
  arg_max(r.license, r.created_at) AS license,
  arg_max(r.edition, r.created_at) AS edition,
  arg_max(r.msrv_minor, r.created_at) AS msrv_minor,
  arg_max(r.has_lib, r.created_at) AS has_lib,
  arg_max(r.n_bins, r.created_at) AS n_bins,
  arg_max(r.n_features, r.created_at) AS n_features,
  arg_max(r.crate_size, r.created_at) AS crate_size,
  arg_max(r.code_lines, r.created_at) AS code_lines,
  arg_max(r.comment_lines, r.created_at) AS comment_lines,
  arg_max(r.n_languages, r.created_at) AS n_languages,
  arg_max(r.trusted_publish, r.created_at) AS trusted_publish,
  arg_max(r.links_native, r.created_at) AS links_native,
  arg_max(r.code_lines, r.created_at) - arg_min(r.code_lines, r.created_at) AS code_lines_growth,
  arg_max(r.code_lines, r.created_at)
    - arg_max(r.code_lines, r.created_at)
        FILTER (WHERE r.created_at <= t.timestamp - INTERVAL 365 DAY) AS code_lines_growth_365
FROM ts t JOIN rel r ON r.created_at <= t.timestamp
GROUP BY t.timestamp, r.crate_id;

-- Who depends on each crate, and how alive those dependents are.
CREATE OR REPLACE TEMP TABLE dep_in AS
SELECT t.timestamp, d.dep_crate_id AS crate_id,
  count(*) FILTER (WHERE d.kind < 2) AS dependents,
  count(*) FILTER (WHERE d.kind < 2 AND NOT d.same_maintainer) AS outside_dependents,
  count(*) FILTER (WHERE d.kind = 2) AS dev_dependents,
  avg(d.optional::INT) FILTER (WHERE d.kind < 2) AS dependents_optional_share,
  count(*) FILTER (WHERE d.kind < 2 AND d.created_at > t.timestamp - INTERVAL 30 DAY) AS dependents_30,
  count(*) FILTER (WHERE d.kind < 2 AND d.created_at > t.timestamp - INTERVAL 90 DAY) AS dependents_90,
  count(*) FILTER (WHERE d.kind < 2 AND d.created_at > t.timestamp - INTERVAL 365 DAY) AS dependents_365,
  count(*) FILTER (WHERE d.kind < 2 AND NOT d.same_maintainer
                     AND d.created_at > t.timestamp - INTERVAL 90 DAY) AS outside_dependents_90,
  count(*) FILTER (WHERE d.kind < 2 AND NOT d.same_maintainer
                     AND d.created_at > t.timestamp - INTERVAL 365 DAY) AS outside_dependents_365,
  count(*) FILTER (WHERE d.kind < 2 AND NOT d.same_maintainer
                     AND d.created_at <= t.timestamp - INTERVAL 365 DAY
                     AND d.created_at > t.timestamp - INTERVAL 730 DAY) AS outside_dependents_year2,
  date_diff('second', max(d.created_at) FILTER (WHERE d.kind < 2), t.timestamp) / 86400.0
    AS days_since_new_dependent,
  date_diff('second', min(d.created_at) FILTER (WHERE d.kind < 2), t.timestamp) / 86400.0
    AS days_since_first_dependent,
  count(*) FILTER (WHERE d.kind < 2 AND s.rel_365 > 0) AS dependents_active,
  avg((s.rel_365 > 0)::INT) FILTER (WHERE d.kind < 2) AS dependents_active_share,
  avg(s.days_since_release) FILTER (WHERE d.kind < 2) AS dependents_days_since_release,
  sum(s.rel_365) FILTER (WHERE d.kind < 2) AS dependents_rel_365,
  avg(s.age_days) FILTER (WHERE d.kind < 2) AS dependents_age_days
FROM ts t
JOIN deps d ON d.created_at <= t.timestamp
JOIN crate_t s ON s.timestamp = t.timestamp AND s.crate_id = d.crate_id
GROUP BY t.timestamp, d.dep_crate_id;

-- Two hops out: how widely used are the crates that depend on this one.
CREATE OR REPLACE TEMP TABLE reach AS
SELECT t.timestamp, d.dep_crate_id AS crate_id,
  sum(i.dependents) AS dependents_of_dependents,
  max(i.dependents) AS biggest_dependent
FROM ts t
JOIN deps d ON d.created_at <= t.timestamp AND d.kind < 2
JOIN dep_in i ON i.timestamp = t.timestamp AND i.crate_id = d.crate_id
GROUP BY t.timestamp, d.dep_crate_id;

-- What each crate depends on, and how alive and popular those crates are.
CREATE OR REPLACE TEMP TABLE dep_out AS
SELECT t.timestamp, d.crate_id,
  count(*) FILTER (WHERE d.kind = 0) AS deps,
  count(*) FILTER (WHERE d.kind = 1) AS build_deps,
  count(*) FILTER (WHERE d.kind = 2) AS dev_deps,
  avg(d.optional::INT) FILTER (WHERE d.kind = 0) AS deps_optional_share,
  avg(d.same_maintainer::INT) FILTER (WHERE d.kind < 2) AS deps_same_maintainer_share,
  count(*) FILTER (WHERE d.kind < 2 AND d.created_at > t.timestamp - INTERVAL 365 DAY) AS deps_added_365,
  date_diff('second', max(d.created_at), t.timestamp) / 86400.0 AS days_since_new_dep,
  avg((s.rel_365 > 0)::INT) FILTER (WHERE d.kind < 2) AS deps_active_share,
  avg(s.days_since_release) FILTER (WHERE d.kind < 2) AS deps_days_since_release,
  max(s.days_since_release) FILTER (WHERE d.kind < 2) AS deps_stalest_days,
  min(s.days_since_release) FILTER (WHERE d.kind < 2) AS deps_freshest_days,
  avg(s.age_days) FILTER (WHERE d.kind < 2) AS deps_age_days,
  avg(ln(1 + coalesce(i.dependents, 0))) FILTER (WHERE d.kind < 2) AS deps_log_popularity,
  min(coalesce(i.dependents, 0)) FILTER (WHERE d.kind < 2) AS deps_least_popular,
  max(coalesce(i.dependents, 0)) FILTER (WHERE d.kind < 2) AS deps_most_popular
FROM ts t
JOIN deps d ON d.created_at <= t.timestamp
JOIN crate_t s ON s.timestamp = t.timestamp AND s.crate_id = d.dep_crate_id
LEFT JOIN dep_in i ON i.timestamp = t.timestamp AND i.crate_id = d.dep_crate_id
GROUP BY t.timestamp, d.crate_id;

-- What each user publishes, anywhere on the registry.
CREATE OR REPLACE TEMP TABLE user_pub AS
SELECT t.timestamp, v.published_by AS user_id,
  count(*) AS pub,
  count(*) FILTER (WHERE v.created_at > t.timestamp - INTERVAL 90 DAY) AS pub_90,
  count(*) FILTER (WHERE v.created_at > t.timestamp - INTERVAL 365 DAY) AS pub_365,
  count(DISTINCT v.crate_id) AS pub_crates,
  count(DISTINCT v.crate_id)
    FILTER (WHERE v.created_at > t.timestamp - INTERVAL 365 DAY) AS pub_crates_365,
  date_diff('second', max(v.created_at), t.timestamp) / 86400.0 AS days_since_pub
FROM ts t JOIN versions v ON v.created_at <= t.timestamp
WHERE v.published_by IS NOT NULL
GROUP BY t.timestamp, v.published_by;

-- Which crates each user has published, and how those crates are doing.
CREATE OR REPLACE TEMP TABLE pub AS
SELECT crate_id, published_by AS user_id, min(created_at) AS created_at
FROM versions WHERE published_by IS NOT NULL
GROUP BY 1, 2;

CREATE OR REPLACE TEMP TABLE user_crates AS
SELECT t.timestamp, p.user_id,
  count(*) AS crates,
  count(*) FILTER (WHERE s.rel_365 > 0) AS crates_active,
  min(s.days_since_release) AS days_since_release,
  sum(coalesce(i.outside_dependents, 0)) AS outside_dependents,
  max(coalesce(i.outside_dependents, 0)) AS best_outside_dependents,
  count(*) FILTER (WHERE i.outside_dependents > 0) AS crates_with_dependents,
  sum(coalesce(i.outside_dependents_365, 0)) AS outside_dependents_365
FROM ts t
JOIN pub p ON p.created_at <= t.timestamp
LEFT JOIN crate_t s ON s.timestamp = t.timestamp AND s.crate_id = p.crate_id
LEFT JOIN dep_in i ON i.timestamp = t.timestamp AND i.crate_id = p.crate_id
GROUP BY t.timestamp, p.user_id;

-- The crate's maintainers (everyone who has published it), summarised.
CREATE OR REPLACE TEMP TABLE maintainer_side AS
SELECT a.timestamp, a.crate_id,
  date_diff('second', max(p.created_at), a.timestamp) / 86400.0 AS days_since_new_maintainer,
  max(u.crates) AS maintainer_crates,
  max(u.crates_active) AS maintainer_active_crates,
  min(u.days_since_release) AS maintainer_days_since_release,
  max(u.outside_dependents) AS maintainer_outside_dependents,
  max(u.best_outside_dependents) AS maintainer_best_outside_dependents,
  max(u.crates_with_dependents) AS maintainer_crates_with_dependents,
  max(u.outside_dependents_365) AS maintainer_outside_dependents_365,
  max(q.pub_90) AS maintainer_pub_90,
  max(q.pub_365) AS maintainer_pub_365,
  max(q.pub_crates_365) AS maintainer_pub_crates_365,
  min(q.days_since_pub) AS maintainer_days_since_pub
FROM anchors a
JOIN pub p ON p.crate_id = a.crate_id AND p.created_at <= a.timestamp
LEFT JOIN user_crates u ON u.timestamp = a.timestamp AND u.user_id = p.user_id
LEFT JOIN user_pub q ON q.timestamp = a.timestamp AND q.user_id = p.user_id
GROUP BY a.timestamp, a.crate_id;

-- Keywords and categories, with how crowded each keyword is.
CREATE OR REPLACE TEMP TABLE keyword_t AS
SELECT t.timestamp, k.keyword_id, count(*) AS crates
FROM ts t JOIN crate_keywords k ON k.created_at <= t.timestamp
GROUP BY t.timestamp, k.keyword_id;

CREATE OR REPLACE TEMP TABLE keyword_side AS
SELECT a.timestamp, a.crate_id,
  count(*) AS keywords,
  avg(ln(kt.crates)) AS keyword_log_crates,
  max(kt.crates) AS keyword_max_crates
FROM anchors a
JOIN crate_keywords k ON k.crate_id = a.crate_id AND k.created_at <= a.timestamp
JOIN keyword_t kt ON kt.timestamp = a.timestamp AND kt.keyword_id = k.keyword_id
GROUP BY a.timestamp, a.crate_id;

CREATE OR REPLACE TEMP TABLE category_side AS
SELECT a.timestamp, a.crate_id,
  count(*) AS categories,
  arg_min(split_part(c.slug, '::', 1), k.created_at) AS category
FROM anchors a
JOIN crate_categories k ON k.crate_id = a.crate_id AND k.created_at <= a.timestamp
JOIN categories c ON c.id = k.category_id
GROUP BY a.timestamp, a.crate_id;

-- Crates sharing a name prefix (tokio-*, serde_*): a rough family size.
CREATE OR REPLACE TEMP TABLE family AS
SELECT t.timestamp, regexp_extract(lower(c.name), '^[a-z0-9]+') AS prefix, count(*) AS crates
FROM ts t JOIN crates c ON c.created_at <= t.timestamp
GROUP BY 1, 2;

CREATE OR REPLACE TEMP TABLE hand AS
SELECT a.timestamp, a.crate_id,
  length(c.name) AS name_length,
  len(regexp_split_to_array(c.name, '[-_]')) AS name_parts,
  regexp_matches(c.name, '[0-9]') AS name_has_digit,
  f.crates AS family_crates,
  date_diff('second', c.created_at, a.timestamp) / 86400.0 AS crate_age_days,
  s.* EXCLUDE (timestamp, crate_id, last_publisher),
  s.days_since_release / nullif(s.gap_median, 0) AS overdue_ratio,
  s.rel_365 - s.rel_year2 AS rel_change,
  lp.pub_365 AS publisher_pub_365,
  lp.pub_crates_365 AS publisher_pub_crates_365,
  lp.days_since_pub AS publisher_days_since_pub,
  lp.pub_365 - s.rel_365 AS publisher_pub_elsewhere_365,
  m.* EXCLUDE (timestamp, crate_id),
  m.maintainer_pub_365 - s.rel_365 AS maintainer_pub_elsewhere_365,
  dout.* EXCLUDE (timestamp, crate_id),
  din.* EXCLUDE (timestamp, crate_id),
  din.outside_dependents_365 - din.outside_dependents_year2 AS outside_dependents_change,
  r.dependents_of_dependents,
  r.biggest_dependent,
  k.keywords, k.keyword_log_crates, k.keyword_max_crates,
  g.categories, g.category
FROM anchors a
JOIN crates c ON c.id = a.crate_id
LEFT JOIN family f ON f.timestamp = a.timestamp
  AND f.prefix = regexp_extract(lower(c.name), '^[a-z0-9]+')
LEFT JOIN crate_t s ON s.timestamp = a.timestamp AND s.crate_id = a.crate_id
LEFT JOIN user_pub lp ON lp.timestamp = a.timestamp AND lp.user_id = s.last_publisher
LEFT JOIN maintainer_side m ON m.timestamp = a.timestamp AND m.crate_id = a.crate_id
LEFT JOIN dep_out dout ON dout.timestamp = a.timestamp AND dout.crate_id = a.crate_id
LEFT JOIN dep_in din ON din.timestamp = a.timestamp AND din.crate_id = a.crate_id
LEFT JOIN reach r ON r.timestamp = a.timestamp AND r.crate_id = a.crate_id
LEFT JOIN keyword_side k ON k.timestamp = a.timestamp AND k.crate_id = a.crate_id
LEFT JOIN category_side g ON g.timestamp = a.timestamp AND g.crate_id = a.crate_id;
