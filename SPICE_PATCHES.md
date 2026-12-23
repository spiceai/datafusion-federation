# Spice patches

What this fork carries on top of
[datafusion-contrib/datafusion-federation](https://github.com/datafusion-contrib/datafusion-federation).
The two lines split at `b78e02d` (2026-03-04) and are maintained separately: this one does not
merge upstream releases. A DataFusion upgrade bumps the dependency here and takes the API changes
from upstream's own move.

The groups come from `git log --no-merges b78e02d..1f12127` (`1f12127` is the `spiceai-55` commit
this line was cut from) and `git diff upstream/main 1f12127 --stat`, with upstream at `10ee9e2`
(v0.6.3).

| Area | What the line carries | Where |
|---|---|---|
| Analyzer rule | Federation runs as an analyzer rule, not an optimizer rule, with optional optimizer rules before it. It federates subqueries, complete recursive CTEs and correlated `EXISTS`, leaves DML alone, and splits a plan the provider cannot run | `src/analyzer/` |
| SQL optimizer rules | Versions of DataFusion's projection and filter pushdown that keep a plan the unparser can write | `src/sql/optimizer/` |
| Table rewrites | Remote names of any depth, table function arguments, and column bindings that keep correlated references, output names and `UNNEST` columns right | `src/sql/analyzer/`, `src/sql/ast_analyzer/`, `src/sql/table_reference.rs` |
| Physical pushdown | A sort, a limit and filters go into the federated scan when the executor can run them; `DISTINCT ON` filters stay local | `src/sql/mod.rs`, `src/sql/executor.rs` |
| Remote plans | `EXPLAIN` and `EXPLAIN ANALYZE` show the remote engine's own plan | `src/sql/remote_plan.rs`, `src/plan_node.rs` |
| Schema cast | List, struct and interval casts; statistics, sorts and limits pass through | `src/schema_cast/` |
| Fallback provider | A federated table can scan, insert, update and delete through its own `TableProvider` | `src/table_provider.rs` |
| Tests | SQLite and DuckDB end-to-end tests, and TPC-H through datafusion-table-providers | `e2e-test/`, `integration-test/` |

## Added for DataFusion 56

| Change | What breaks without it | Test |
|---|---|---|
| `ASOF JOIN` runs in DataFusion | The query fails on an engine without that syntax | `sqlite_asof_join_runs_locally` |
| `MATERIALIZED` CTEs run in DataFusion | The query fails: the unparser refuses them | `sqlite_materialized_cte_runs_locally` |
| A table function over a relation runs in DataFusion | The query fails: the unparser refuses it | `sqlite_table_function_over_a_relation_runs_locally` |
| `WHERE FALSE` stays a filter, and a plan with a relation of no rows is declined | `WHERE FALSE` returns a row, because the unparser writes it as a `SELECT` with no `FROM` | `sqlite_where_false_returns_no_rows`, `a_plan_with_a_relation_of_no_rows_is_declined` |
| The subqueries of a refused plan federate on their own | A `MATERIALIZED` CTE in a scalar subquery fails with "cannot scan" | `sqlite_refused_scalar_subquery_still_federates_its_scans` |
| A filter stays above an `ASOF JOIN` before federation | A correlated `EXISTS` over the right side fails | `sqlite_exists_over_the_right_side_of_an_asof_join` |

## Not taken from upstream

Dynamic filter pushdown into the remote SQL and `FederationOptions` (upstream #189, #201), and the
rewrite of unqualified alias names (upstream #196).

## Not built on this line

`integration-test` is outside the workspace: it needs the `duckdb` feature of
datafusion-table-providers, which has no Arrow 60 build. The manual
"Integration Tests" workflow cannot run until it does.
