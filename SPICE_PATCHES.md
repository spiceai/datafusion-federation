# Spice patches

What this fork carries on top of
[datafusion-contrib/datafusion-federation](https://github.com/datafusion-contrib/datafusion-federation).
The two lines split at `b78e02d` (2026-03-04) and are maintained separately: this one does not
merge upstream releases. A DataFusion upgrade bumps the dependency here and takes the API changes
from upstream's own move.

The rows come from `git log --no-merges b78e02d..1f12127` (`1f12127` is the head of `spiceai-55`
this file describes), compared with upstream at `10ee9e2` (v0.6.3).

**Loss** says how a missing patch shows: `silent` compiles and changes what a query does, `query
failure` fails some queries with an error, `build` breaks the build of spiceai/spiceai. **Guard**
is the test in spiceai/spiceai that fails when the patch is missing, as defined in
[`docs/dev/fork_patches.md`](https://github.com/spiceai/spiceai/blob/trunk/docs/dev/fork_patches.md);
`GAP` means there is none, and `no ledger row` means that file does not list the patch yet. A loss
marked "unverified, by reading" was judged from the code, not by removing the patch.

## Analyzer rule

In `src/analyzer/`, with the provider interface in `src/lib.rs`.

| Patch | Commits | Loss | Guard in spiceai/spiceai | Upstream |
|---|---|---|---|---|
| Federation runs as an analyzer rule instead of an optimizer rule: it sends the largest part of a query that one provider can run, subqueries included | `a852cd3`, `749a4f5`, `9feca88`, `04487ba`, `634cdd0` | build (unverified, by reading) | GAP: no ledger row; the compiler catches the loss of the API | not proposed |
| A provider is asked about each plan (`can_execute_plan`). When it refuses one, the parts below it are still federated and the refused part runs in DataFusion | `357f6a0`, `0111ebb`, `42e56af`, `0ae4021`, `a38b715`, `b2f447b` (#79) | build (unverified, by reading) | GAP: no ledger row; the compiler catches the loss of the API, not a refusal that stops federation below it | not proposed |
| Optimizer rules can run before federation, so filters and column pruning reach the remote query | `0aabd42`, `914bd08`, `9bc4a1f`, `391d8e5`, `6a03bbc`, `b2497ae`, `062c147`, `8193217` | build (unverified, by reading) | GAP: no ledger row; the compiler catches the loss of `federation_analyzer_rule`, not of the rules it runs | not proposed |
| A provider can name optimizer rules to run on its part of the query before it is asked whether it can run it | `095504d` (#82) | build (unverified, by reading) | GAP: no ledger row; the compiler catches the loss of the API | not proposed |
| `INSERT`, `UPDATE` and `DELETE` are not federated, and a federated table passes `delete_from` and `update` to the provider it wraps | `a4fce79` (#73) | silent (query failure) | `crates/data_components/src/federation.rs::nothing_under_a_dml_plan_is_federated_by_the_analyzer`, `::the_adaptor_forwards_dml_to_the_provider_it_wraps` | not proposed |
| `EXISTS` and `NOT EXISTS` subqueries are federated | `6b6bfb0` (#74) | silent (much slower) | `crates/data_components/src/federation.rs::an_exists_subquery_over_a_federated_table_is_federated`, `::a_not_exists_subquery_is_federated_and_stays_negated` | not proposed |
| A query whose only tables are inside a subquery is federated, and a correlated reference to a relation that reads no table does not block it | `a6c88ab` (#83) | silent (much slower) | `test/scripts/bigquery_pushdown.py::correlated-subquery-over-constant-relation` | not proposed |
| A recursive CTE that joins a remote table is federated whole, when the dialect can write it | `9939173` (#84) | silent (query failure, slower) | `crates/data-connectors/connector-adbc/src/lib.rs::function_support_tests::bigquery_federates_a_recursive_cte_and_its_remote_join`; `test/scripts/bigquery_pushdown.py::recursive-cte-joined-to-a-table` | not proposed |
| A recursive CTE is considered whole before its terms, so one bounded by a remote scalar subquery is federated | `3af703d` (#85) | silent (extra remote queries) | `crates/data-connectors/connector-adbc/src/lib.rs::function_support_tests::bigquery_federates_a_recursive_cte_and_its_remote_join`, the scalar-bound case | not proposed |
| A subquery federated on its own binds a correlated reference only to a relation it defines itself | `2fc4617` (#90) | silent (query failure) | GAP: its guard ran on the SQLite accelerator, since removed. A guard needs a source that refuses one predicate of the query around a correlated scalar subquery | not proposed |
| A `ROLLUP`, `CUBE` or `GROUPING SETS` aggregate federated below a local node is not asked for DataFusion's internal grouping id | `c5f1094` (#96) | query failure | `test/spicescript/unparse-aggregate-scopes.yaml`, the `mysql` variant | not proposed |
| A `DISTINCT ON` with an `ORDER BY` that stays local above a federated scan keeps its sort keys | `1f12127` (#97) | query failure | GAP: covered by the fork's test only. A guard runs a federated `DISTINCT ON ... ORDER BY` whose sort stays local and checks that the query answers | not proposed |
| A filter above a `DISTINCT ON` stays local, and the schema of a rewritten `DISTINCT ON` is rebuilt | `42d2d55`, `812a761`, `bd808b3` (#95) | silent (unverified, by reading) | GAP: no ledger row | not proposed |

## SQL optimizer rules

In `src/sql/optimizer/`.

| Patch | Commits | Loss | Guard in spiceai/spiceai | Upstream |
|---|---|---|---|---|
| Column pruning on the federated part keeps the projections the SQL needs, with a copy of DataFusion's rule | `bbc0f89`, `062c147`, `64e0fb9`, `33fd35c` | silent (unverified, by reading) | GAP: no ledger row | not proposed |
| A filter is not pushed below a subquery alias, where the plan could no longer be written as SQL | `062c147` | silent (unverified, by reading) | GAP: no ledger row | not proposed |

## Table rewrites

In `src/sql/analyzer/`, `src/sql/ast_analyzer/` and `src/sql/table_reference.rs`. Upstream has a simpler form of the first two rows.

| Patch | Commits | Loss | Guard in spiceai/spiceai | Upstream |
|---|---|---|---|---|
| Column references, aliases, aggregates, limits and join keys move to the remote table's name, and the plan's schemas are recalculated after the move | `8ba03bd`, `c3f696a`, `8fcda49`, `f5d4797`, `532ecd0`, `e85aa96`, `eeb9b9c`, `ce91d5a`, `d0eeb2d`, `4e65b2b`, `eb85244`, `dad691b`, `2092bbf`, `40f3167`, `76edd15` | silent (unverified, by reading) | GAP: no ledger row | partly: a simpler rewrite is upstream |
| AST rules are composed from a list, and a table function's arguments are one of them | `cdc9e17`, `0f5c29d`, `796bd54` | build (unverified, by reading) | GAP: no ledger row; the compiler catches the loss of the API | partly: table function arguments are upstream, the list is not |
| A remote table name can have any number of parts, such as `a.b.c.d` | `691226f`, `a889f4b`, `d75edc0`, `cdc9e17`, `9fcf224`, `05892e9`, `4599c0d` | build (unverified, by reading) | GAP: no ledger row; the compiler catches the loss of the API | not proposed |
| A table source can be built from any federation provider, and from any type that turns into a remote table name | `43d8095`, `06343d2`, `9b4bfa8` | build (unverified, by reading) | GAP: no ledger row; the compiler catches the loss of the API | not proposed |
| A correlated reference in a subquery moves with its table and stays bound to the query block it names | `d869741`, `eba20fd`, `02752f0`, `a070abb` (#39, #81, #95) | silent (unverified, by reading) | GAP: no ledger row | partly: the first form is upstream |
| `UNNEST` columns move with their table | `06b9000`, `72374f6` | silent (unverified, by reading) | GAP: no ledger row | partly: a simpler form is upstream |
| An output name that is already set, an alias and field metadata survive a table rewrite, `UNNEST` included | `9939173` (#84) | silent (query failure, wrong output schema) | the grouped-expression cases of `test/scripts/bigquery_pushdown.py` | not proposed |
| An unnamed computed column keeps its name when its table is renamed | `0057db2` (#95) | query failure | `test/spicescript/unparse-set-operations.yaml` | not proposed |

## Physical pushdown

In `src/sql/mod.rs` and `src/sql/executor.rs`.

| Patch | Commits | Loss | Guard in spiceai/spiceai | Upstream |
|---|---|---|---|---|
| A federated scan takes a filter pushed to it only when its executor says it applies it. A filter applied only in part is also applied locally, and any other stays local | `a38b715` (#79) | build (unverified, by reading) | GAP: no ledger row; the compiler catches the loss of the API, not a scan that takes a filter and ignores it | not proposed |
| A scan that needs no column asks for the `SELECT 1` placeholder when the dialect has no empty select list, and reduces it to a row count | `750561d` (#91) | silent (query failure) | GAP: its guard ran on the SQLite accelerator, since removed. A guard needs a `DuckDB` dataset that a statement only filters while another part of the plan stays local | not proposed |
| A sort goes into the federated scan when the executor orders rows as DataFusion does and every key is an output column; the default is no | `0ef7d34` (#93) | silent (slower; wrong order for the default and the type check) | `crates/data_components/src/federation.rs::tests::scan_pushdown::a_sort_above_a_refused_projection_reaches_the_source`, `::an_executor_that_does_not_opt_in_keeps_the_sort_local`, `::a_schema_cast_passes_a_sort_only_on_columns_it_keeps_at_their_type` | not proposed |
| A sort goes into the federated scan only when the executor can run the sorted plan | `1f12127` (#97) | silent (wrong rows) | `crates/data-connectors/connector-clickhouse/src/federation.rs::tests::the_federated_scan_declines_a_sort_by_a_stored_value` | not proposed |
| A limit goes into the federated scan when the remote SQL carries exactly that count; a scan that holds a limit takes no more filters, and a sort does not move past a limit | `109661c` (#94) | silent (slower; query failure or wrong rows for the checks) | `crates/data_components/src/federation.rs::tests::scan_pushdown::a_limit_above_a_refused_projection_reaches_the_source`, `::a_limit_stays_where_the_source_cannot_take_it`. No guard covers the filter half: no executor in spiceai/spiceai takes a pushed filter | not proposed |

## Remote plans

In `src/sql/remote_plan.rs` and `src/plan_node.rs`.

| Patch | Commits | Loss | Guard in spiceai/spiceai | Upstream |
|---|---|---|---|---|
| `EXPLAIN` and `EXPLAIN ANALYZE` of a federated query run the query unchanged, and show the remote engine's own plan when the executor gives it | `69e2d95`, `d50ac90` (#62, #66) | build (unverified, by reading) | GAP: no ledger row; the compiler catches the loss of the API | partly: `EXPLAIN ANALYZE` was fixed upstream in another form (upstream #168); the remote plan is not there |
| A federated scan shows the final SQL it sends (`rewritten_sql`) | `a0c2012` | silent (unverified, by reading) | GAP: no ledger row | not proposed |
| The planner of a federated node and the executor of a SQL provider are read through accessors | `051719c` | build (unverified, by reading) | GAP: no ledger row; the compiler catches the loss of the API | not proposed |

## Schema cast

In `src/schema_cast/`.

| Patch | Commits | Loss | Guard in spiceai/spiceai | Upstream |
|---|---|---|---|---|
| A remote value that does not fit its declared type is an error, not NULL | `9b7e0f4` (#67) | silent (wrong data) | `crates/data_components/src/federation.rs::a_federated_value_too_wide_for_its_declared_type_is_an_error_not_a_null` | not proposed |
| A failed cast names the column and both types | `afcbd1c` (#63) | silent (unverified, by reading) | GAP: no ledger row | not proposed |
| The cast passes its input's statistics on | `b150542` | silent (perf) | `crates/data_components/src/federation.rs::a_schema_cast_scan_reports_its_inputs_statistics` | upstream has its own form in 0.6.3 |

## Commits with no patch of their own

Every other commit in the range: work the upstream base already has, version moves, tests and layout.

| Group | Commits |
|---|---|
| Already in the upstream base: schema casts for lists, structs and intervals, the fallback provider, plan display, the public planner and the remote name on the table source | 12: `3de50a9`, `1c77d8c`, `bf5fac6`, `ae9da45`, `21cfcc8`, `2cb3330`, `e0a4eae`, `21f07be`, `f1e7b17`, `65d4be2`, `6d714cb`, `b668294` |
| Replaced or reverted later on this line | 18: `4c0ff79`, `0cdae99`, `16ade95`, `a0da3a0`, `5e34daf`, `61eacf1`, `7b2147e`, `5dd7972`, `0019919`, `edccff9`, `8ebba4d`, `802292f`, `060255d`, `bda2122`, `3de8e20`, `42245bd`, `8b373f9`, `ce1ce61` |
| Moves to a new DataFusion, Arrow or upstream version, and dependency pins | 57: `a25a523`, `5d9b98f`, `b221f4e`, `f5d20bb`, `9dc7404`, `4ea973e`, `15d4bd9`, `776930f`, `1becf0c`, `77548d3`, `f430401`, `9b4392f`, `7c69f7b`, `5af0df8`, `884b2a5`, `1c81442`, `a4c752a`, `8472744`, `ed16b0e`, `dc11bd6`, `e58da17`, `2462306`, `d3c4a83`, `452e19d`, `fdfef4f`, `dbe2615`, `d9892fb`, `26cdc83`, `efc8c01`, `3d8c4f8`, `c01d318`, `234b7fa`, `d451c7c`, `7515a1f`, `43c04eb`, `4361384`, `40b6319`, `edaca77`, `c4b762d`, `490d3a2`, `0cb3781`, `98a4315`, `6efd966`, `de92148`, `2fb5ab5`, `0d431aa`, `9ca84a3`, `2e2b9a6`, `57466d7`, `b5988d7`, `a9644a7`, `87b19f8`, `410324d`, `46b60fb`, `4c202b5`, `3d648ad`, `0285a15` |
| Tests, CI, lint, formatting and layout | 22: `c81a766`, `924096a`, `11705dd`, `3fce484`, `6be3715`, `4f8add3`, `04ae794`, `973e644`, `955bef7`, `ec00d54`, `19ba76f`, `c6c9542`, `0fadae1`, `5033dee`, `4a1942c`, `9328fdd`, `10b205e`, `a99494a`, `c881523`, `eacf652`, `d5eb1b5`, `d3e8bd7` |

## Not taken from upstream

Dynamic filter pushdown into the remote SQL and `FederationOptions` (upstream #189, #201), and the
rewrite of unqualified alias names (upstream #196).
