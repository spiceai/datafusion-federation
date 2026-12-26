use std::sync::Arc;

use datafusion::{
    common::TableReference,
    common::{
        tree_node::{Transformed, TreeNode},
        Column, DFSchema, HashMap, RecursionUnnestOption, UnnestOptions,
    },
    error::DataFusionError,
    logical_expr::{
        self, build_join_schema, expr_rewriter::NamePreserver, Aggregate, Distinct, DistinctOn,
        Expr, Join, LogicalPlan, LogicalPlanBuilder, Projection, SubqueryAlias, Union, Window,
    },
};

use crate::get_table_source;

use crate::sql::{table_reference::MultiPartTableReference, SQLTableSource};

type Result<T> = std::result::Result<T, datafusion::error::DataFusionError>;

/// Rewrite LogicalPlan's table scans and expressions to use the federated table name.
#[derive(Debug)]
pub struct RewriteTableScanAnalyzer;

impl RewriteTableScanAnalyzer {
    pub fn rewrite(
        plan: LogicalPlan,
        known_rewrites: &HashMap<TableReference, MultiPartTableReference>,
    ) -> Result<LogicalPlan> {
        Self::rewrite_with_outer_scopes(plan, known_rewrites, &[])
    }

    #[recursive::recursive]
    fn rewrite_with_outer_scopes(
        plan: LogicalPlan,
        known_rewrites: &HashMap<TableReference, MultiPartTableReference>,
        outer_scopes: &[Arc<ColumnBindings>],
    ) -> Result<LogicalPlan> {
        // Subquery rewrites can change the name of their enclosing expression.
        // Capture public SELECT names before traversing either kind of child.
        let name_preserver = NamePreserver::new_for_projection();
        let save_names = |expressions: &[Expr]| {
            expressions
                .iter()
                .map(|expr| {
                    (!matches!(expr, Expr::Column(_) | Expr::Alias(_)))
                        .then(|| name_preserver.save(expr))
                })
                .collect::<Vec<_>>()
        };
        let (saved_projection_names, saved_distinct_on_names) = match &plan {
            LogicalPlan::Projection(projection) => (save_names(&projection.expr), Vec::new()),
            LogicalPlan::Distinct(Distinct::On(distinct)) => {
                (Vec::new(), save_names(&distinct.select_expr))
            }
            _ => (Vec::new(), Vec::new()),
        };
        // Rewrite scan qualifiers before rebuilding their consumers.
        let rewrite_table_scans = |plan: LogicalPlan| -> Result<Transformed<LogicalPlan>> {
            match plan {
                LogicalPlan::TableScan(mut table_scan) => {
                    let Some(federated_source) = get_table_source(&table_scan.source)? else {
                        // Not a federated source
                        return Ok(Transformed::no(LogicalPlan::TableScan(table_scan)));
                    };

                    let Some(sql_table_source) = (federated_source.as_ref() as &dyn std::any::Any)
                        .downcast_ref::<SQLTableSource>()
                    else {
                        // Not a SQLTableSource (is this possible?)
                        return Ok(Transformed::no(LogicalPlan::TableScan(table_scan)));
                    };

                    let MultiPartTableReference::TableReference(remote_table_name) =
                        sql_table_source.table_reference()
                    else {
                        // If the remote table name is a MultiPartTableReference we will not rewrite it here, but rewrite it after the final unparsing on the AST directly.
                        return Ok(Transformed::no(LogicalPlan::TableScan(table_scan)));
                    };

                    // Rewrite the schema of this node to have the remote table as the qualifier.
                    let new_schema = Arc::unwrap_or_clone(table_scan.projected_schema)
                        .replace_qualifier(remote_table_name.clone());
                    table_scan.projected_schema = Arc::new(new_schema);
                    table_scan.table_name = remote_table_name.clone();

                    Ok(Transformed::yes(LogicalPlan::TableScan(table_scan)))
                }
                _ => Ok(Transformed::no(plan)),
            }
        };

        // In f_up, rewrite the column names in the expressions.
        let rewrite_column_names_in_expressions = |plan: LogicalPlan,
                                                   bindings: &ColumnBindings|
         -> Result<Transformed<LogicalPlan>> {
            let plan = match plan {
                LogicalPlan::Unnest(unnest) => rewrite_unnest_plan(unnest, known_rewrites)?,
                _ => plan,
            };

            let input_schemas = plan
                .inputs()
                .into_iter()
                .map(|input| Arc::clone(input.schema()))
                .collect::<Vec<_>>();
            let mut saved_names = saved_projection_names.into_iter();
            let plan = plan.map_expressions(|expr| {
                let saved_name = saved_names.next().flatten();
                let rewritten = expr.transform_up(|expr| {
                    #[expect(deprecated)]
                    match expr {
                        Expr::Column(col) => {
                            // Resolve provenance before considering the rewritten
                            // schema: a remote name can match another local input.
                            let rewritten = if let Some(rewritten) =
                                rewritten_column_binding(&col, bindings)?
                            {
                                if rewritten == col {
                                    Transformed::no(col)
                                } else {
                                    Transformed::yes(rewritten)
                                }
                            } else if input_schemas.iter().any(|schema| schema.has_column(&col)) {
                                Transformed::no(col)
                            } else {
                                rewrite_column(col, known_rewrites)?
                            };
                            Ok(rewritten.update_data(Expr::Column))
                        }
                        Expr::OuterReferenceColumn(field, col) => {
                            rewrite_outer_reference(col, outer_scopes).map(|t| {
                                t.update_data(|col| Expr::OuterReferenceColumn(field, col))
                            })
                        }
                        Expr::Alias(mut alias) => {
                            let relation = alias.relation.as_ref().and_then(|relation| {
                                known_rewrites
                                    .get(relation)
                                    .and_then(|rewrite| match rewrite {
                                        MultiPartTableReference::TableReference(rewrite) => {
                                            Some(rewrite.clone())
                                        }
                                        _ => None,
                                    })
                            });

                            let Some(relation) = relation else {
                                return Ok(Transformed::no(Expr::Alias(alias)));
                            };
                            alias.relation = Some(relation);
                            Ok(Transformed::yes(Expr::Alias(alias)))
                        }
                        Expr::Wildcard { qualifier, options } => {
                            if let Some(rewrite) = qualifier
                                .as_ref()
                                .and_then(|q| known_rewrites.get(q))
                                .and_then(|rewrite| match rewrite {
                                    MultiPartTableReference::TableReference(rewrite) => {
                                        Some(rewrite)
                                    }
                                    _ => None,
                                })
                            {
                                Ok(Transformed::yes(Expr::Wildcard {
                                    qualifier: Some(rewrite.clone()),
                                    options,
                                }))
                            } else {
                                Ok(Transformed::no(Expr::Wildcard { qualifier, options }))
                            }
                        }
                        _ => Ok(Transformed::no(expr)),
                    }
                })?;
                Ok(match saved_name {
                    Some(name) => Transformed::yes(name.restore(rewritten.data)),
                    _ => rewritten,
                })
            })?;

            // Recalculate the schemas now that all of the inner expressions have been rewritten.
            plan.map_data(|plan| match plan {
                LogicalPlan::Aggregate(aggr) => Ok(LogicalPlan::Aggregate(Aggregate::try_new(
                    aggr.input,
                    aggr.group_expr,
                    aggr.aggr_expr,
                )?)),
                LogicalPlan::Window(window) => Ok(LogicalPlan::Window(Window::try_new(
                    window.window_expr,
                    window.input,
                )?)),
                LogicalPlan::Projection(projection) => Ok(LogicalPlan::Projection(
                    Projection::try_new(projection.expr, projection.input)?,
                )),
                LogicalPlan::Distinct(Distinct::On(distinct)) => {
                    // Only SELECT outputs have public names; ON and ORDER BY
                    // must retain matching expression identities.
                    let mut saved_names = saved_distinct_on_names.into_iter();
                    let select_expr = distinct
                        .select_expr
                        .into_iter()
                        .map(|expr| match saved_names.next().flatten() {
                            Some(name) => name.restore(expr),
                            None => expr,
                        })
                        .collect();
                    Ok(LogicalPlan::Distinct(Distinct::On(DistinctOn::try_new(
                        distinct.on_expr,
                        select_expr,
                        distinct.sort_expr,
                        distinct.input,
                    )?)))
                }
                LogicalPlan::Join(join) => {
                    let join_schema = build_join_schema(
                        join.left.schema(),
                        join.right.schema(),
                        &join.join_type,
                    )?;

                    Ok(LogicalPlan::Join(Join {
                        left: join.left,
                        right: join.right,
                        on: join.on,
                        filter: join.filter,
                        join_type: join.join_type,
                        join_constraint: join.join_constraint,
                        schema: Arc::new(join_schema),
                        null_equality: join.null_equality,
                        null_aware: join.null_aware,
                        null_aware_value_keys: join.null_aware_value_keys,
                    }))
                }
                LogicalPlan::SubqueryAlias(subquery_alias) => Ok(LogicalPlan::SubqueryAlias(
                    SubqueryAlias::try_new(subquery_alias.input, subquery_alias.alias)?,
                )),
                LogicalPlan::Union(union) => Ok(LogicalPlan::Union(
                    Union::try_new_with_loose_types(union.inputs)?,
                )),
                plan => Ok(plan),
            })
        };

        let original_inputs = plan
            .inputs()
            .iter()
            .map(|input| Arc::clone(input.schema()))
            .collect::<Vec<_>>();
        let original_scan_schema = match &plan {
            LogicalPlan::TableScan(scan) => Some(DFSchema::try_from_qualified_schema(
                scan.table_name.clone(),
                scan.source.schema().as_ref(),
            )?),
            _ => None,
        };
        let plan = rewrite_table_scans(plan)?.data;
        let plan = plan
            .map_children(|child| {
                Self::rewrite_with_outer_scopes(child, known_rewrites, outer_scopes)
                    .map(Transformed::yes)
            })?
            .data;
        let mut scope = ColumnBindings::default();
        for (original, rewritten) in original_inputs.iter().zip(plan.inputs()) {
            append_column_bindings(&mut scope, original, rewritten.schema())?;
        }
        // Scan filters may correlate against source columns omitted by projection.
        if let (Some(original), LogicalPlan::TableScan(scan)) = (original_scan_schema, &plan) {
            let rewritten = DFSchema::try_from_qualified_schema(
                scan.table_name.clone(),
                scan.source.schema().as_ref(),
            )?;
            append_column_bindings(&mut scope, &original, &rewritten)?;
        }
        let scope = Arc::new(scope);
        let mut subquery_scopes = outer_scopes.to_vec();
        subquery_scopes.push(Arc::clone(&scope));
        let plan = plan
            .map_subqueries(|subquery| {
                Self::rewrite_with_outer_scopes(subquery, known_rewrites, &subquery_scopes)
                    .map(Transformed::yes)
            })?
            .data;
        // All expression-subquery forms use this wrapper, including ANY/ALL.
        let plan = match plan {
            LogicalPlan::Subquery(mut subquery) => {
                subquery.outer_ref_columns =
                    rewrite_outer_reference_columns(subquery.outer_ref_columns, outer_scopes)?;
                LogicalPlan::Subquery(subquery)
            }
            other => other,
        };
        rewrite_column_names_in_expressions(plan, &scope).map(|t| t.data)
    }
}

/// Original and rewritten columns exposed by one enclosing input scope.
#[derive(Default)]
struct ColumnBindings {
    by_name: HashMap<String, Vec<(Column, Column)>>,
}

fn append_column_bindings(
    bindings: &mut ColumnBindings,
    original: &DFSchema,
    rewritten: &DFSchema,
) -> Result<()> {
    if original.fields().len() != rewritten.fields().len() {
        return Err(DataFusionError::Plan(
            "A table rewrite changed the width of a correlated input".to_string(),
        ));
    }
    for ((old_qualifier, old_field), (new_qualifier, new_field)) in
        original.iter().zip(rewritten.iter())
    {
        bindings
            .by_name
            .entry(old_field.name().clone())
            .or_default()
            .push((
                Column::new(old_qualifier.cloned(), old_field.name()),
                Column::new(new_qualifier.cloned(), new_field.name()),
            ));
    }
    Ok(())
}

/// Correlations bind to the nearest enclosing input, including pinned computed
/// outputs and lexical aliases. References outside this fragment retain their binding.
fn rewrite_outer_reference(
    column: Column,
    outer_scopes: &[Arc<ColumnBindings>],
) -> Result<Transformed<Column>> {
    for scope in outer_scopes.iter().rev() {
        if let Some(rewritten) = rewritten_column_binding(&column, scope)? {
            return Ok(if rewritten == column {
                Transformed::no(column)
            } else {
                Transformed::yes(rewritten)
            });
        }
    }
    Ok(Transformed::no(column))
}

fn rewritten_column_binding(column: &Column, scope: &ColumnBindings) -> Result<Option<Column>> {
    let Some(candidates) = scope.by_name.get(&column.name) else {
        return Ok(None);
    };
    // Prefer exact definitions within this scope without allowing a less
    // qualified alias to capture a schema- or catalog-qualified reference.
    let has_exact = candidates.iter().any(|(original, _)| original == column);
    let mut matches = candidates.iter().filter(|(original, _)| {
        if has_exact {
            return original == column;
        }
        column.relation.as_ref().is_none_or(|reference| {
            original.relation.as_ref().is_some_and(|defined| {
                reference.table() == defined.table()
                    && reference
                        .schema()
                        .is_none_or(|schema| defined.schema() == Some(schema))
                    && reference
                        .catalog()
                        .is_none_or(|catalog| defined.catalog() == Some(catalog))
            })
        })
    });
    let Some((_, rewritten)) = matches.next() else {
        return Ok(None);
    };
    if matches.next().is_some() {
        return Err(DataFusionError::Plan(format!(
            "Ambiguous column binding during table rewrite: {column}"
        )));
    }
    Ok(Some(rewritten.clone()))
}

fn rewrite_outer_reference_columns(
    outer_ref_columns: Vec<Expr>,
    outer_scopes: &[Arc<ColumnBindings>],
) -> Result<Vec<Expr>> {
    let outer_ref_columns = outer_ref_columns
        .into_iter()
        .map(|e| {
            let Expr::OuterReferenceColumn(dt, col) = e else {
                return Ok(e);
            };

            let rewritten_col = rewrite_outer_reference(col, outer_scopes)?.data;

            Ok(Expr::OuterReferenceColumn(dt, rewritten_col))
        })
        .collect::<Result<Vec<_>>>()?;

    Ok(outer_ref_columns)
}

fn rewrite_column(
    mut col: Column,
    known_rewrites: &HashMap<TableReference, MultiPartTableReference>,
) -> Result<Transformed<Column>> {
    if let Some(rewrite) = col
        .relation
        .as_ref()
        .and_then(|r| known_rewrites.get(r))
        .and_then(|rewrite| match rewrite {
            MultiPartTableReference::TableReference(rewrite) => Some(rewrite),
            _ => None,
        })
    {
        Ok(Transformed::yes(Column::new(
            Some(rewrite.clone()),
            &col.name,
        )))
    } else {
        // This prevent over-eager rewrite and only pass the column into below rewritten
        // rule like MAX(...)
        if col.relation.is_some() {
            return Ok(Transformed::no(col));
        }

        // Check if any of the rewrites match any substring in col.name, and replace that part of the string if so.
        // This will handles cases like "MAX(foo.df_table.a)" -> "MAX(remote_table.a)"
        if let Some(new_name) = rewrite_column_name(&col.name, known_rewrites) {
            Ok(Transformed::yes(Column::new(col.relation.take(), new_name)))
        } else {
            Ok(Transformed::no(col))
        }
    }
}

/// Rewrite an unnest plan to use the original federated table name.
/// In a standard unnest plan, column names are typically referenced in projection columns by wrapping them
/// in aliases such as "UNNEST(table_name.column_name)". `rewrite_table_scans_in_expr` does not handle alias
/// rewriting so we manually collect the rewritten unnest column names/aliases and update the projection
/// plan to ensure that the aliases reflect the new names.
fn rewrite_unnest_plan(
    unnest: logical_expr::Unnest,
    known_rewrites: &HashMap<TableReference, MultiPartTableReference>,
) -> Result<LogicalPlan> {
    let input = unnest.input;

    let mut known_unnest_rewrites: HashMap<String, String> = HashMap::new();

    // `exec_columns` represent columns to run UNNEST on: rewrite them and collect new names
    let unnest_columns = unnest
        .exec_columns
        .into_iter()
        .map(|c: Column| {
            let original_column_name = c.name.clone();
            let column = rewrite_column(c, known_rewrites)?.data;
            known_unnest_rewrites.insert(original_column_name, column.name.clone());
            Ok(column)
        })
        .collect::<Result<Vec<Column>>>()?;

    let LogicalPlan::Projection(projection) = Arc::unwrap_or_clone(input) else {
        return Err(DataFusionError::Plan(
            "The input to the unnest plan should be a projection plan".to_string(),
        ));
    };

    // rewrite aliases in inner projection; columns were rewritten via `rewrite_column`
    let new_expressions = projection
        .expr
        .into_iter()
        .map(|expr| match expr {
            Expr::Alias(mut alias) => {
                if let Some(name) = known_unnest_rewrites.get(&alias.name) {
                    alias.name.clone_from(name);
                }
                Ok(Expr::Alias(alias))
            }
            _ => Ok(expr),
        })
        .collect::<Result<Vec<_>>>()?;

    let updated_unnest_inner_projection =
        Projection::try_new(new_expressions, Arc::clone(&projection.input))?;

    let unnest_options = rewrite_unnest_options(unnest.options, known_rewrites);

    // reconstruct the unnest plan with updated projection and rewritten column names
    let new_plan =
        LogicalPlanBuilder::new(LogicalPlan::Projection(updated_unnest_inner_projection))
            .unnest_columns_with_options(unnest_columns, unnest_options)?
            .build()?;

    Ok(new_plan)
}

/// Rewrites columns names in the unnest options to use the original federated table name:
/// "unnest_placeholder(foo.df_table.a,depth=1)"" -> "unnest_placeholder(remote_table.a,depth=1)""
fn rewrite_unnest_options(
    mut options: UnnestOptions,
    known_rewrites: &HashMap<TableReference, MultiPartTableReference>,
) -> UnnestOptions {
    options
        .recursions
        .iter_mut()
        .for_each(|x: &mut RecursionUnnestOption| {
            if let Some(new_name) = rewrite_column_name(&x.input_column.name, known_rewrites) {
                x.input_column.name = new_name;
            }

            if let Some(new_name) = rewrite_column_name(&x.output_column.name, known_rewrites) {
                x.output_column.name = new_name;
            }
        });
    options
}

fn rewrite_column_name(
    col_name: &str,
    known_rewrites: &HashMap<TableReference, MultiPartTableReference>,
) -> Option<String> {
    let (new_col_name, was_rewritten) = known_rewrites
        .iter()
        .filter_map(|(table_ref, rewrite)| match rewrite {
            MultiPartTableReference::TableReference(rewrite) => Some((table_ref, rewrite)),
            _ => None,
        })
        .fold(
            (col_name.to_string(), false),
            |(col_name, was_rewritten), (table_ref, rewrite)| {
                let rewrite_string = rewrite.to_string();
                match rewrite_column_name_in_expr(
                    &col_name,
                    &table_ref.to_string(),
                    &rewrite_string,
                    0,
                ) {
                    Some(new_name) => (new_name, true),
                    None => (col_name, was_rewritten),
                }
            },
        );

    if was_rewritten {
        Some(new_col_name)
    } else {
        None
    }
}

// The function replaces occurrences of table_ref_str in col_name with the new name defined by rewrite.
// The name to rewrite should NOT be a substring of another name.
// Supports multiple occurrences of table_ref_str in col_name.
pub fn rewrite_column_name_in_expr(
    col_name: &str,
    table_ref_str: &str,
    rewrite: &str,
    start_pos: usize,
) -> Option<String> {
    if start_pos >= col_name.len() {
        return None;
    }

    // Find the first occurrence of table_ref_str starting from start_pos
    let idx = col_name[start_pos..].find(table_ref_str)?;

    // Calculate the absolute index of the occurrence in string as the index above is relative to start_pos
    let idx = start_pos + idx;

    if idx > 0 {
        // Check if the previous character is alphabetic, numeric, underscore or period, in which case we
        // should not rewrite as it is a part of another name.
        if let Some(prev_char) = col_name.chars().nth(idx - 1) {
            if prev_char.is_alphabetic()
                || prev_char.is_numeric()
                || prev_char == '_'
                || prev_char == '.'
            {
                return rewrite_column_name_in_expr(
                    col_name,
                    table_ref_str,
                    rewrite,
                    idx + table_ref_str.len(),
                );
            }
        }
    }

    // Check if the next character is alphabetic, numeric or underscore, in which case we
    // should not rewrite as it is a part of another name.
    if let Some(next_char) = col_name.chars().nth(idx + table_ref_str.len()) {
        if next_char.is_alphabetic() || next_char.is_numeric() || next_char == '_' {
            return rewrite_column_name_in_expr(
                col_name,
                table_ref_str,
                rewrite,
                idx + table_ref_str.len(),
            );
        }
    }

    // Found full match, replace table_ref_str occurrence with rewrite
    let rewritten_name = format!(
        "{}{}{}",
        &col_name[..idx],
        rewrite,
        &col_name[idx + table_ref_str.len()..]
    );
    // Check if the rewritten name contains more occurrence of table_ref_str, and rewrite them as well
    // This is done by providing the updated start_pos for search
    match rewrite_column_name_in_expr(&rewritten_name, table_ref_str, rewrite, idx + rewrite.len())
    {
        Some(new_name) => Some(new_name), // more occurrences found
        None => Some(rewritten_name),     // no more occurrences/changes
    }
}

#[cfg(test)]
mod tests {
    use crate::sql::analyzer::collect_known_rewrites;
    use crate::sql::table::SQLTable;
    use crate::sql::table_reference::MultiPartTableReference;
    use crate::sql::{RemoteTableRef, SQLExecutor, SQLFederationProvider, SQLTableSource};
    use crate::FederatedTableProviderAdaptor;
    use async_trait::async_trait;
    use datafusion::arrow::datatypes::{Schema, SchemaRef};
    use datafusion::execution::SendableRecordBatchStream;
    use datafusion::logical_expr::expr::Alias;
    use datafusion::physical_plan::PhysicalExpr;
    use datafusion::sql::unparser::dialect::Dialect;
    use datafusion::sql::unparser::plan_to_sql;
    use datafusion::{
        arrow::datatypes::{DataType, Field},
        catalog::{MemorySchemaProvider, SchemaProvider},
        common::Column,
        datasource::{DefaultTableSource, TableProvider},
        execution::context::SessionContext,
        logical_expr::LogicalPlanBuilder,
        prelude::Expr,
    };

    use super::*;

    struct TestExecutor;

    #[async_trait]
    impl SQLExecutor for TestExecutor {
        fn name(&self) -> &str {
            "TestExecutor"
        }

        fn compute_context(&self) -> Option<String> {
            None
        }

        fn dialect(&self) -> Arc<dyn Dialect> {
            unimplemented!()
        }

        fn execute(
            &self,
            _query: &str,
            _schema: SchemaRef,
            _filters: &[Arc<dyn PhysicalExpr>],
        ) -> Result<SendableRecordBatchStream> {
            unimplemented!()
        }

        async fn table_names(&self) -> Result<Vec<String>> {
            unimplemented!()
        }

        async fn get_table_schema(&self, _table_name: &str) -> Result<SchemaRef> {
            unimplemented!()
        }
    }

    #[derive(Debug)]
    struct TestTable {
        name: RemoteTableRef,
        schema: SchemaRef,
    }

    impl TestTable {
        fn new(name: String, schema: SchemaRef) -> Self {
            TestTable {
                name: name.try_into().unwrap(),
                schema,
            }
        }
    }

    impl SQLTable for TestTable {
        fn table_reference(&self) -> MultiPartTableReference {
            MultiPartTableReference::from(&self.name)
        }

        fn schema(&self) -> datafusion::arrow::datatypes::SchemaRef {
            self.schema.clone()
        }

        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
    }

    fn get_test_table_provider_named(remote_name: &str) -> Arc<dyn TableProvider> {
        let schema = Arc::new(Schema::new(vec![
            Field::new("a", DataType::Int64, false),
            Field::new("b", DataType::Utf8, false),
            Field::new("c", DataType::Date32, false),
        ]));
        let table = Arc::new(TestTable::new(remote_name.to_string(), schema));
        let provider = Arc::new(SQLFederationProvider::new(Arc::new(TestExecutor)));
        let table_source = Arc::new(SQLTableSource { provider, table });
        Arc::new(FederatedTableProviderAdaptor::new(table_source))
    }

    fn get_test_table_provider() -> Arc<dyn TableProvider> {
        get_test_table_provider_named("remote_table")
    }

    fn get_test_table_source() -> Arc<DefaultTableSource> {
        Arc::new(DefaultTableSource::new(get_test_table_provider()))
    }

    fn get_test_df_context() -> SessionContext {
        let ctx = SessionContext::new();
        let catalog = ctx
            .catalog("datafusion")
            .expect("default catalog is datafusion");
        let foo_schema = Arc::new(MemorySchemaProvider::new()) as Arc<dyn SchemaProvider>;
        catalog
            .register_schema("foo", Arc::clone(&foo_schema))
            .expect("to register schema");
        foo_schema
            .register_table("df_table".to_string(), get_test_table_provider())
            .expect("to register table");

        let public_schema = catalog
            .schema("public")
            .expect("public schema should exist");
        public_schema
            .register_table("app_table".to_string(), get_test_table_provider())
            .expect("to register table");

        ctx
    }

    #[test]
    fn test_rewrite_table_scans_basic() -> Result<()> {
        let plan = LogicalPlanBuilder::scan("foo.df_table", get_test_table_source(), None)?
            .project(vec![
                Expr::Column(Column::from_qualified_name("foo.df_table.a")),
                Expr::Column(Column::from_qualified_name("foo.df_table.b")),
                Expr::Column(Column::from_qualified_name("foo.df_table.c")),
            ])?
            .build()?;

        let known_rewrites = collect_known_rewrites(&plan)?;
        let rewritten_plan = RewriteTableScanAnalyzer::rewrite(plan, &known_rewrites)?;

        println!("rewritten_plan: \n{:#?}", rewritten_plan);
        let unparsed_sql = plan_to_sql(&rewritten_plan)?;

        println!("unparsed_sql: \n{unparsed_sql}");

        assert_eq!(
            format!("{unparsed_sql}"),
            r#"SELECT remote_table.a, remote_table.b, remote_table.c FROM remote_table"#
        );

        Ok(())
    }

    fn init_tracing() {
        let subscriber = tracing_subscriber::FmtSubscriber::builder()
            .with_env_filter("debug")
            .with_ansi(true)
            .finish();
        let _ = tracing::subscriber::set_global_default(subscriber);
    }

    #[tokio::test]
    async fn test_rewrite_table_scans_agg() -> Result<()> {
        init_tracing();
        let ctx = get_test_df_context();

        let agg_tests = vec![
            (
                "SELECT MAX(a) FROM foo.df_table",
                r#"SELECT max(remote_table.a) FROM remote_table"#,
            ),
            (
                "SELECT foo.df_table.a FROM foo.df_table",
                r#"SELECT remote_table.a FROM remote_table"#,
            ),
            (
                "SELECT MIN(a) FROM foo.df_table",
                r#"SELECT min(remote_table.a) FROM remote_table"#,
            ),
            (
                "SELECT AVG(a) FROM foo.df_table",
                r#"SELECT avg(remote_table.a) FROM remote_table"#,
            ),
            (
                "SELECT SUM(a) FROM foo.df_table",
                r#"SELECT sum(remote_table.a) FROM remote_table"#,
            ),
            (
                "SELECT COUNT(a) FROM foo.df_table",
                r#"SELECT count(remote_table.a) FROM remote_table"#,
            ),
            (
                "SELECT COUNT(a) as cnt FROM foo.df_table",
                r#"SELECT count(remote_table.a) AS cnt FROM remote_table"#,
            ),
            (
                "SELECT COUNT(a) as cnt FROM foo.df_table",
                r#"SELECT count(remote_table.a) AS cnt FROM remote_table"#,
            ),
            (
                "SELECT app_table from (SELECT a as app_table FROM app_table) b",
                r#"SELECT b.app_table FROM (SELECT remote_table.a AS app_table FROM remote_table) AS b"#,
            ),
            (
                "SELECT MAX(app_table) from (SELECT a as app_table FROM app_table) b",
                r#"SELECT max(b.app_table) FROM (SELECT remote_table.a AS app_table FROM remote_table) AS b"#,
            ),
            // multiple occurrences of the same table in single aggregation expression
            (
                "SELECT COUNT(CASE WHEN a > 0 THEN a ELSE 0 END) FROM app_table",
                r#"SELECT count(CASE WHEN (remote_table.a > 0) THEN remote_table.a ELSE 0 END) FROM remote_table"#,
            ),
            // different tables in single aggregation expression
            (
                "SELECT COUNT(CASE WHEN appt.a > 0 THEN appt.a ELSE dft.a END) FROM app_table as appt, foo.df_table as dft",
                "SELECT count(CASE WHEN (appt.a > 0) THEN appt.a ELSE dft.a END) FROM remote_table AS appt CROSS JOIN remote_table AS dft"
            ),
        ];

        for test in agg_tests {
            test_sql(&ctx, test.0, test.1).await?;
        }

        Ok(())
    }

    #[tokio::test]
    async fn test_rewrite_table_scans_alias() -> Result<()> {
        init_tracing();
        let ctx = get_test_df_context();

        let tests = vec![
            (
                "SELECT COUNT(app_table_a) FROM (SELECT a as app_table_a FROM app_table)",
                r#"SELECT count(app_table_a) FROM (SELECT remote_table.a AS app_table_a FROM remote_table)"#,
            ),
            (
                "SELECT app_table_a FROM (SELECT a as app_table_a FROM app_table)",
                r#"SELECT app_table_a FROM (SELECT remote_table.a AS app_table_a FROM remote_table)"#,
            ),
            (
                "SELECT aapp_table FROM (SELECT a as aapp_table FROM app_table)",
                r#"SELECT aapp_table FROM (SELECT remote_table.a AS aapp_table FROM remote_table)"#,
            ),
        ];

        for test in tests {
            test_sql(&ctx, test.0, test.1).await?;
        }

        Ok(())
    }

    #[tokio::test]
    async fn test_rewrite_table_scans_preserve_existing_alias() -> Result<()> {
        init_tracing();
        let ctx = get_test_df_context();

        let tests = vec![
            (
                "SELECT b.a AS app_table_a FROM app_table AS b",
                r#"SELECT b.a AS app_table_a FROM remote_table AS b"#,
            ),
            (
                "SELECT app_table_a FROM (SELECT a as app_table_a FROM app_table AS b)",
                r#"SELECT app_table_a FROM (SELECT b.a AS app_table_a FROM remote_table AS b)"#,
            ),
            (
                "SELECT COUNT(b.a) FROM app_table AS b",
                r#"SELECT count(b.a) FROM remote_table AS b"#,
            ),
        ];

        for test in tests {
            test_sql(&ctx, test.0, test.1).await?;
        }

        Ok(())
    }

    #[tokio::test]
    async fn test_rewrite_table_scans_preserves_computed_projection_names() -> Result<()> {
        let ctx = get_test_df_context();
        ctx.register_table("remote_table", get_test_table_provider())?;
        for sql in [
            "SELECT a + 1, b FROM app_table",
            "SELECT count(*) AS n FROM (SELECT a + 1 FROM app_table INTERSECT SELECT a + 1 FROM app_table WHERE a > 0) q",
            "SELECT count(*) AS n FROM (SELECT a + 1 FROM app_table EXCEPT SELECT a + 1 FROM app_table WHERE a > 0) q",
        ] {
            let plan = ctx.sql(sql).await?.into_optimized_plan()?;
            let names = plan.schema().fields().iter().map(|field| field.name().clone()).collect::<Vec<_>>();
            let known_rewrites = collect_known_rewrites(&plan)?;
            let rewritten = RewriteTableScanAnalyzer::rewrite(plan, &known_rewrites)?;
            assert_eq!(rewritten.schema().fields().iter().map(|field| field.name().clone()).collect::<Vec<_>>(), names, "{}", rewritten.display_indent());
            let output = plan_to_sql(&rewritten)?.to_string();
            ctx.sql(&output).await?;
        }
        Ok(())
    }

    /// References to optimizer-pinned names must resolve after a scan rewrite,
    /// including when type coercion changes the expression under the alias.
    #[tokio::test]
    async fn test_rewrite_table_scans_moves_a_pinned_name_with_its_table() -> Result<()> {
        init_tracing();
        let ctx = get_test_df_context();

        // The optimizer pins the name here because it folds the comparison's
        // literal to a `Date32`, which would otherwise rename the aggregate.
        let plan = ctx
            .sql("SELECT SUM(CASE WHEN CAST(c AS DATE) >= DATE '2026-08-31' THEN a ELSE 0 END) AS t FROM app_table")
            .await?
            .into_optimized_plan()?;

        let known_rewrites = collect_known_rewrites(&plan)?;
        let rewritten_plan = RewriteTableScanAnalyzer::rewrite(plan, &known_rewrites)?;
        let unparsed_sql = plan_to_sql(&rewritten_plan)?.to_string();

        assert!(
            !unparsed_sql.contains("app_table"),
            "the local table name survived the rewrite: {unparsed_sql}"
        );
        assert!(
            unparsed_sql.contains("remote_table"),
            "the remote table name is missing: {unparsed_sql}"
        );

        Ok(())
    }

    /// Alias names are part of the query's output contract, including names
    /// containing a local table name or matching an expression's display name.
    #[tokio::test]
    async fn test_rewrite_table_scans_leaves_a_user_alias_alone() -> Result<()> {
        init_tracing();
        let ctx = get_test_df_context();

        for (query, expected) in [
            (
                r#"SELECT a + 1 AS "app_table.a" FROM app_table"#,
                r#"SELECT (remote_table.a + 1) AS "app_table.a" FROM remote_table"#,
            ),
            (
                r#"SELECT SUM(a) AS "sum(app_table.a)" FROM app_table"#,
                r#"SELECT sum(remote_table.a) AS "sum(app_table.a)" FROM remote_table"#,
            ),
            (
                r#"SELECT a AS "app_table.a" FROM app_table"#,
                r#"SELECT remote_table.a AS "app_table.a" FROM remote_table"#,
            ),
            (
                // Unquoted on the way out because the name needs no quoting; the
                // point is that it is still `app_table` and not `remote_table`.
                r#"SELECT a AS "app_table" FROM app_table"#,
                r#"SELECT remote_table.a AS app_table FROM remote_table"#,
            ),
        ] {
            let plan = ctx.sql(query).await?.logical_plan().clone();
            let known_rewrites = collect_known_rewrites(&plan)?;
            let rewritten = RewriteTableScanAnalyzer::rewrite(plan, &known_rewrites)?;
            let sql = plan_to_sql(&rewritten)?.to_string();
            assert_eq!(
                sql, expected,
                "a user's alias must survive the scan rewrite: {query}"
            );
        }

        Ok(())
    }

    #[test]
    fn test_rewrite_table_scans_preserves_alias_metadata() -> Result<()> {
        use datafusion::logical_expr::{col, expr::FieldMetadata, lit};

        let metadata = FieldMetadata::from(HashMap::from([(
            "ARROW:extension:name".to_string(),
            "example.alias".to_string(),
        )]));
        let alias = Alias::new(col("app_table.a") + lit(1_i64), Some("app_table"), "value")
            .with_metadata(Some(metadata));
        let plan = LogicalPlanBuilder::scan("app_table", get_test_table_source(), None)?
            .project(vec![Expr::Alias(alias)])?
            .build()?;
        let expected = plan.schema().field(0).metadata().clone();
        let rewrites = collect_known_rewrites(&plan)?;
        let rewritten = RewriteTableScanAnalyzer::rewrite(plan, &rewrites)?;
        assert_eq!(rewritten.schema().field(0).metadata(), &expected);
        assert_eq!(rewritten.schema().field(0).name(), "value");
        Ok(())
    }

    #[test]
    fn test_rewrite_unnest_preserves_alias_metadata() -> Result<()> {
        use datafusion::functions_nested::expr_fn::make_array;
        use datafusion::logical_expr::{col, expr::FieldMetadata};

        let metadata = FieldMetadata::from(HashMap::from([(
            "ARROW:extension:name".to_string(),
            "example.alias".to_string(),
        )]));
        let alias = Alias::new(col("app_table.b"), None::<TableReference>, "label")
            .with_metadata(Some(metadata));
        let plan = LogicalPlanBuilder::scan("app_table", get_test_table_source(), None)?
            .project(vec![
                make_array(vec![col("app_table.a")]).alias("items"),
                Expr::Alias(alias),
            ])?
            .unnest_column("items")?
            .build()?;
        let expected = plan.schema().field(1).metadata().clone();
        assert!(!expected.is_empty());
        let rewrites = collect_known_rewrites(&plan)?;
        let rewritten = RewriteTableScanAnalyzer::rewrite(plan, &rewrites)?;
        assert_eq!(rewritten.schema().field(1).metadata(), &expected);
        assert_eq!(rewritten.schema().field(1).name(), "label");
        Ok(())
    }

    async fn test_sql(ctx: &SessionContext, sql_query: &str, expected_sql: &str) -> Result<()> {
        let data_frame = ctx.sql(sql_query).await?;

        println!("before optimization: \n{:#?}", data_frame.logical_plan());

        let plan = data_frame.logical_plan().clone();
        let known_rewrites = collect_known_rewrites(&plan)?;
        let rewritten_plan = RewriteTableScanAnalyzer::rewrite(plan, &known_rewrites)?;

        println!("rewritten_plan: \n{:#?}", rewritten_plan);

        let unparsed_sql = plan_to_sql(&rewritten_plan)?;

        println!("unparsed_sql: \n{unparsed_sql}");

        assert_eq!(
            format!("{unparsed_sql}"),
            expected_sql,
            "SQL under test: {}",
            sql_query
        );

        Ok(())
    }

    #[tokio::test]
    async fn test_rewrite_table_scans_limit_offset() -> Result<()> {
        init_tracing();
        let ctx = get_test_df_context();

        let tests = vec![
            // Basic LIMIT
            (
                "SELECT a FROM foo.df_table LIMIT 5",
                r#"SELECT remote_table.a FROM remote_table LIMIT 5"#,
            ),
            // Basic OFFSET
            (
                "SELECT a FROM foo.df_table OFFSET 5",
                r#"SELECT remote_table.a FROM remote_table OFFSET 5"#,
            ),
            // OFFSET after LIMIT
            (
                "SELECT a FROM foo.df_table LIMIT 10 OFFSET 5",
                r#"SELECT remote_table.a FROM remote_table LIMIT 10 OFFSET 5"#,
            ),
            // LIMIT after OFFSET
            (
                "SELECT a FROM foo.df_table OFFSET 5 LIMIT 10",
                r#"SELECT remote_table.a FROM remote_table LIMIT 10 OFFSET 5"#,
            ),
            // Zero OFFSET
            (
                "SELECT a FROM foo.df_table OFFSET 0",
                r#"SELECT remote_table.a FROM remote_table OFFSET 0"#,
            ),
            // Zero LIMIT
            (
                "SELECT a FROM foo.df_table LIMIT 0",
                r#"SELECT remote_table.a FROM remote_table LIMIT 0"#,
            ),
            // Zero LIMIT and OFFSET
            (
                "SELECT a FROM foo.df_table LIMIT 0 OFFSET 0",
                r#"SELECT remote_table.a FROM remote_table LIMIT 0 OFFSET 0"#,
            ),
        ];

        for test in tests {
            test_sql(&ctx, test.0, test.1).await?;
        }

        Ok(())
    }

    fn get_multipart_test_table_provider() -> Arc<dyn TableProvider> {
        let schema = Arc::new(Schema::new(vec![
            Field::new("a", DataType::Int64, false),
            Field::new("b", DataType::Utf8, false),
            Field::new("c", DataType::Date32, false),
        ]));
        let table = Arc::new(TestTable::new("default.remote_table".to_string(), schema));
        let provider = Arc::new(SQLFederationProvider::new(Arc::new(TestExecutor)));
        let table_source = Arc::new(SQLTableSource { provider, table });
        Arc::new(FederatedTableProviderAdaptor::new(table_source))
    }

    fn get_multipart_test_df_context() -> SessionContext {
        let ctx = SessionContext::new();
        let catalog = ctx
            .catalog("datafusion")
            .expect("default catalog is datafusion");
        let foo_schema = Arc::new(MemorySchemaProvider::new()) as Arc<dyn SchemaProvider>;
        catalog
            .register_schema("foo", Arc::clone(&foo_schema))
            .expect("to register schema");
        foo_schema
            .register_table("df_table".to_string(), get_multipart_test_table_provider())
            .expect("to register table");

        let public_schema = catalog
            .schema("public")
            .expect("public schema should exist");
        public_schema
            .register_table("app_table".to_string(), get_multipart_test_table_provider())
            .expect("to register table");

        ctx
    }

    #[tokio::test]
    async fn test_rewrite_multipart_table() -> Result<()> {
        init_tracing();
        let ctx = get_multipart_test_df_context();

        let tests = vec![
            (
                "SELECT MAX(a) FROM foo.df_table",
                r#"SELECT max(remote_table.a) FROM "default".remote_table"#,
            ),
            (
                "SELECT foo.df_table.a FROM foo.df_table",
                r#"SELECT remote_table.a FROM "default".remote_table"#,
            ),
            (
                "SELECT MIN(a) FROM foo.df_table",
                r#"SELECT min(remote_table.a) FROM "default".remote_table"#,
            ),
            (
                "SELECT AVG(a) FROM foo.df_table",
                r#"SELECT avg(remote_table.a) FROM "default".remote_table"#,
            ),
            (
                "SELECT COUNT(a) as cnt FROM foo.df_table",
                r#"SELECT count(remote_table.a) AS cnt FROM "default".remote_table"#,
            ),
            (
                "SELECT app_table from (SELECT a as app_table FROM app_table) b",
                r#"SELECT b.app_table FROM (SELECT remote_table.a AS app_table FROM "default".remote_table) AS b"#,
            ),
            (
                "SELECT MAX(app_table) from (SELECT a as app_table FROM app_table) b",
                r#"SELECT max(b.app_table) FROM (SELECT remote_table.a AS app_table FROM "default".remote_table) AS b"#,
            ),
            (
                "SELECT COUNT(app_table_a) FROM (SELECT a as app_table_a FROM app_table)",
                r#"SELECT count(app_table_a) FROM (SELECT remote_table.a AS app_table_a FROM "default".remote_table)"#,
            ),
            (
                "SELECT app_table_a FROM (SELECT a as app_table_a FROM app_table)",
                r#"SELECT app_table_a FROM (SELECT remote_table.a AS app_table_a FROM "default".remote_table)"#,
            ),
            (
                "SELECT aapp_table FROM (SELECT a as aapp_table FROM app_table)",
                r#"SELECT aapp_table FROM (SELECT remote_table.a AS aapp_table FROM "default".remote_table)"#,
            ),
        ];

        for test in tests {
            test_sql(&ctx, test.0, test.1).await?;
        }

        Ok(())
    }

    #[tokio::test]
    async fn test_scalar_subquery_projection_names_survive_rewrite() -> Result<()> {
        let ctx = get_test_df_context();
        for sql in [
            "SELECT (SELECT max(a) FROM app_table)",
            "SELECT * FROM (SELECT (SELECT max(a) FROM app_table)) q",
            r#"SELECT q."max(app_table.a)" FROM (SELECT (SELECT max(a) FROM app_table)) q"#,
        ] {
            let plan = ctx.sql(sql).await?.logical_plan().clone();
            let original = Arc::clone(plan.schema());
            let known = collect_known_rewrites(&plan)?;
            let rewritten = RewriteTableScanAnalyzer::rewrite(plan, &known)?;
            println!("{sql} => {}", plan_to_sql(&rewritten)?);
            assert_eq!(original.fields(), rewritten.schema().fields());
        }
        Ok(())
    }

    #[tokio::test]
    async fn test_qualified_outer_reference_ignores_bare_alias() -> Result<()> {
        let ctx = SessionContext::new();
        let catalog = ctx.catalog("datafusion").expect("default catalog");
        let schema = Arc::new(MemorySchemaProvider::new());
        catalog.register_schema("schema_a", schema.clone())?;
        schema.register_table(
            "foo".to_string(),
            get_test_table_provider_named("remote_outer"),
        )?;
        ctx.register_table("bar", get_test_table_provider_named("remote_inner"))?;
        let sql = "SELECT (SELECT (SELECT schema_a.foo.a) FROM (SELECT a FROM bar) foo) AS v FROM schema_a.foo";
        let plan = ctx.sql(sql).await?.logical_plan().clone();
        // Bind the logical reference explicitly so this regression exercises
        // table rewriting independently of SQL identifier normalization.
        let plan = plan
            .transform_up_with_subqueries(|mut node| {
                if let LogicalPlan::Subquery(subquery) = &mut node {
                    for reference in &mut subquery.outer_ref_columns {
                        if let Expr::OuterReferenceColumn(_, column) = reference {
                            column.relation = Some(TableReference::partial("schema_a", "foo"));
                        }
                    }
                }
                node.map_expressions(|expr| {
                    expr.transform_up(|expr| match expr {
                        Expr::OuterReferenceColumn(field, column) if column.name == "a" => {
                            Ok(Transformed::yes(Expr::OuterReferenceColumn(
                                field,
                                Column::new(Some(TableReference::partial("schema_a", "foo")), "a"),
                            )))
                        }
                        other => Ok(Transformed::no(other)),
                    })
                })
            })?
            .data;
        let known = collect_known_rewrites(&plan)?;
        let rewritten = RewriteTableScanAnalyzer::rewrite(plan, &known)?;
        let output = plan_to_sql(&rewritten)?.to_string();
        println!("Explicitly bound {sql} => {output}");
        assert!(output.contains("SELECT remote_outer.a"), "{output}");
        Ok(())
    }

    #[test]
    fn test_binding_precedence_and_ambiguity() -> Result<()> {
        // Match DFSchema's lookup of an already-bound projected alias.
        let unqualified = Column::new_unqualified("a");
        let mut schema = DFSchema::new_with_metadata(
            vec![(None, Arc::new(Field::new("a", DataType::Int64, false)))],
            datafusion::arrow::datatypes::Metadata::default(),
        )?;
        schema.merge(&DFSchema::try_from_qualified_schema(
            "foo",
            &Schema::new(vec![Field::new("a", DataType::Int64, true)]),
        )?);
        assert!(!schema
            .qualified_field_from_column(&unqualified)?
            .1
            .is_nullable());
        let mut alias_scope = ColumnBindings::default();
        append_column_bindings(&mut alias_scope, &schema, &schema)?;
        assert_eq!(
            rewritten_column_binding(&unqualified, &alias_scope)?,
            Some(unqualified)
        );
        let bare = Column::new(Some(TableReference::bare("foo")), "a");
        let qualified = Column::new(Some(TableReference::partial("schema_a", "foo")), "a");
        let remote = Column::new(Some(TableReference::bare("remote_outer")), "a");
        let mut scope = ColumnBindings::default();
        scope.by_name.insert(
            "a".to_string(),
            vec![
                (bare.clone(), bare.clone()),
                (qualified.clone(), remote.clone()),
            ],
        );
        assert_eq!(
            rewritten_column_binding(&qualified, &scope)?,
            Some(remote.clone())
        );
        assert_eq!(rewritten_column_binding(&bare, &scope)?, Some(bare.clone()));
        let mut nearer = ColumnBindings::default();
        nearer
            .by_name
            .insert("a".to_string(), vec![(qualified.clone(), remote.clone())]);
        assert_eq!(
            rewrite_outer_reference(bare, &[Arc::new(scope), Arc::new(nearer)])?.data,
            remote
        );
        let mut duplicate = ColumnBindings::default();
        duplicate.by_name.insert(
            "a".to_string(),
            vec![
                (qualified.clone(), remote.clone()),
                (qualified.clone(), remote),
            ],
        );
        let error = rewritten_column_binding(&qualified, &duplicate)
            .expect_err("ambiguous exact definitions");
        assert!(error.to_string().contains("Ambiguous column binding"));
        Ok(())
    }

    #[tokio::test]
    async fn test_wide_projection_rewrite() -> Result<()> {
        let ctx = SessionContext::new();
        let schema = Arc::new(Schema::new(
            (0..3000)
                .map(|i| Field::new(format!("c{i}"), DataType::Int64, false))
                .collect::<Vec<_>>(),
        ));
        let table = Arc::new(TestTable::new("remote_wide".to_string(), schema));
        let provider = Arc::new(SQLFederationProvider::new(Arc::new(TestExecutor)));
        let source = Arc::new(SQLTableSource { provider, table });
        ctx.register_table("wide", Arc::new(FederatedTableProviderAdaptor::new(source)))?;
        let plan = ctx.sql("SELECT * FROM wide").await?.logical_plan().clone();
        let known = collect_known_rewrites(&plan)?;
        let rewritten = RewriteTableScanAnalyzer::rewrite(plan, &known)?;
        assert_eq!(rewritten.schema().fields().len(), 3000);
        for index in 0..3000 {
            let (qualifier, field) = rewritten.schema().qualified_field(index);
            assert_eq!(qualifier, Some(&TableReference::bare("remote_wide")));
            assert_eq!(field.name(), &format!("c{index}"));
        }
        Ok(())
    }

    #[test]
    fn test_deep_rewrite_on_small_stack() -> Result<()> {
        use datafusion::logical_expr::{lit, EmptyRelation};
        let mut plan = LogicalPlan::EmptyRelation(EmptyRelation {
            produce_one_row: true,
            schema: Arc::new(DFSchema::empty()),
        });
        for _ in 0..1500 {
            plan = LogicalPlan::Projection(Projection::try_new(
                vec![lit(1_i64).alias("v")],
                Arc::new(plan),
            )?);
        }
        let rewritten = std::thread::Builder::new()
            .stack_size(256 * 1024)
            .spawn(move || RewriteTableScanAnalyzer::rewrite(plan, &HashMap::new()))
            .expect("start bounded-stack rewrite")
            .join()
            .expect("rewrite thread")?;
        let mut current = &rewritten;
        let mut depth = 0;
        while let LogicalPlan::Projection(projection) = current {
            depth += 1;
            current = projection.input.as_ref();
        }
        assert_eq!(depth, 1500);
        Ok(())
    }

    #[tokio::test]
    async fn test_correlated_computed_outputs_keep_their_names() -> Result<()> {
        let ctx = get_test_df_context();
        ctx.register_table("remote_table", get_test_table_provider())?;
        for sql in [
            r#"SELECT (SELECT "app_table.a + Int64(1)") AS v FROM (SELECT a + 1 FROM app_table)"#,
            r#"SELECT EXISTS (SELECT 1 WHERE "app_table.a + Int64(1)" > 0) AS v FROM (SELECT a + 1 FROM app_table)"#,
            r#"SELECT 42 IN (SELECT "app_table.a + Int64(1)") AS v FROM (SELECT a + 1 FROM app_table)"#,
            r#"SELECT 42 < ANY (SELECT "app_table.a + Int64(1)") AS v FROM (SELECT a + 1 FROM app_table)"#,
        ] {
            let plan = ctx.sql(sql).await?.logical_plan().clone();
            let known = collect_known_rewrites(&plan)?;
            let rewritten = RewriteTableScanAnalyzer::rewrite(plan, &known)?;
            let output = plan_to_sql(&rewritten)?.to_string();
            println!("{sql} => {output}");
            ctx.sql(&output).await?;
            let mut metadata_references = 0;
            rewritten.apply_with_subqueries(|node| {
                node.apply_expressions(|expr| {
                    expr.apply(|expr| {
                        let subquery = match expr {
                            Expr::ScalarSubquery(subquery) => Some(subquery),
                            Expr::Exists(exists) => Some(&exists.subquery),
                            Expr::InSubquery(in_subquery) => Some(&in_subquery.subquery),
                            Expr::SetComparison(comparison) => Some(&comparison.subquery),
                            _ => None,
                        };
                        if let Some(subquery) = subquery {
                            for reference in &subquery.outer_ref_columns {
                                let Expr::OuterReferenceColumn(_, column) = reference else {
                                    panic!("expected an outer reference: {reference}");
                                };
                                metadata_references += 1;
                                assert_eq!(column.name, "app_table.a + Int64(1)", "{output}");
                            }
                        }
                        if let Expr::OuterReferenceColumn(_, column) = expr {
                            assert_eq!(column.name, "app_table.a + Int64(1)", "{output}");
                        }
                        Ok(datafusion::common::tree_node::TreeNodeRecursion::Continue)
                    })
                })
            })?;
            assert!(metadata_references > 0, "{output}");
        }
        Ok(())
    }

    #[tokio::test]
    async fn test_correlated_bindings_follow_enclosing_scopes() -> Result<()> {
        let ctx = get_test_df_context();
        ctx.register_table("remote_table", get_test_table_provider())?;
        ctx.register_table("other_table", get_test_table_provider_named("remote_other"))?;
        ctx.register_table(
            "remote_other",
            get_test_table_provider_named("remote_other"),
        )?;
        for sql in [
            r#"SELECT (SELECT app_table.a) AS v FROM app_table"#,
            r#"SELECT (SELECT app_table.v) AS v FROM (SELECT a + 1 AS v FROM app_table) app_table"#,
            r#"SELECT (SELECT (SELECT "app_table.a + Int64(1)")) AS v FROM (SELECT a + 1 FROM app_table)"#,
            r#"SELECT (SELECT "app_table.a + Int64(1)") AS v, (SELECT "app_table.a + Int64(1)" + 1) AS w FROM (SELECT a + 1 FROM app_table)"#,
            r#"SELECT (SELECT (SELECT app_table.v) FROM (SELECT a + 10 AS v FROM other_table) app_table) AS v FROM (SELECT a + 1 AS v FROM app_table) app_table"#,
            r#"SELECT (SELECT app_table.a + other_table.a FROM other_table LIMIT 1) AS v FROM app_table"#,
        ] {
            let plan = ctx.sql(sql).await?.logical_plan().clone();
            let known = collect_known_rewrites(&plan)?;
            let rewritten = RewriteTableScanAnalyzer::rewrite(plan, &known)?;
            let output = plan_to_sql(&rewritten)?.to_string();
            println!("{sql} => {output}");
            ctx.sql(&output).await?;
        }
        Ok(())
    }

    #[tokio::test]
    async fn test_remote_name_collision_preserves_column_provenance() -> Result<()> {
        let ctx = SessionContext::new();
        ctx.register_table("foo", get_test_table_provider_named("remote_left"))?;
        ctx.register_table("bar", get_test_table_provider_named("foo"))?;
        let sql = "SELECT foo.a AS left_a, bar.a AS right_a FROM foo JOIN bar ON foo.a = bar.a";
        let plan = ctx.sql(sql).await?.logical_plan().clone();
        let known = collect_known_rewrites(&plan)?;
        let rewritten = RewriteTableScanAnalyzer::rewrite(plan, &known)?;
        let output = plan_to_sql(&rewritten)?.to_string();
        println!("{sql} => {output}");
        assert!(output.contains("remote_left.a = foo.a"), "{output}");
        assert!(output.contains("remote_left.a AS left_a"), "{output}");
        Ok(())
    }

    #[tokio::test]
    async fn test_rewrite_correlated_subquery_outer_reference() -> Result<()> {
        init_tracing();

        // Use distinct remote names for the outer and inner tables (unlike
        // get_test_df_context, where both map to "remote_table") so the
        // expected SQL can't coincidentally pass by both qualifiers
        // collapsing to the same identifier - it must show the outer
        // reference rewritten to its own remote name, distinct from the
        // subquery's own table.
        let ctx = SessionContext::new();
        let catalog = ctx
            .catalog("datafusion")
            .expect("default catalog is datafusion");
        let foo_schema = Arc::new(MemorySchemaProvider::new()) as Arc<dyn SchemaProvider>;
        catalog
            .register_schema("foo", Arc::clone(&foo_schema))
            .expect("to register schema");
        foo_schema
            .register_table(
                "df_table".to_string(),
                get_test_table_provider_named("remote_outer"),
            )
            .expect("to register table");

        let public_schema = catalog
            .schema("public")
            .expect("public schema should exist");
        public_schema
            .register_table(
                "app_table".to_string(),
                get_test_table_provider_named("remote_inner"),
            )
            .expect("to register table");

        let tests = vec![(
            "SELECT a FROM foo.df_table WHERE a = (SELECT MIN(app_table.a) FROM app_table WHERE app_table.b = df_table.b)",
            r#"SELECT remote_outer.a FROM remote_outer WHERE (remote_outer.a = (SELECT min(remote_inner.a) FROM remote_inner WHERE (remote_inner.b = remote_outer.b)))"#,
        )];

        for test in tests {
            test_sql(&ctx, test.0, test.1).await?;
        }

        Ok(())
    }
}
