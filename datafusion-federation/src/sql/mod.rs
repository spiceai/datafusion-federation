mod analyzer;
pub mod ast_analyzer;
mod executor;
pub mod optimizer;
mod remote_plan;
mod schema;
mod table;
mod table_reference;

use std::{collections::HashSet, fmt, sync::Arc, vec};

use analyzer::{collect_known_rewrites, RewriteTableScanAnalyzer};
use ast_analyzer::RewriteMultiTableReference;
use async_trait::async_trait;
use datafusion::{
    arrow::{
        array::{RecordBatch, RecordBatchOptions},
        datatypes::{DataType, Field, Schema, SchemaRef},
    },
    common::DFSchema,
    common::{
        tree_node::{TreeNode, TreeNodeRecursion},
        Statistics,
    },
    config::ConfigOptions,
    error::{DataFusionError, Result},
    execution::{context::SessionState, TaskContext},
    logical_expr::{
        lit,
        logical_plan::{FetchType, SkipType},
        Distinct, Expr, Extension, LogicalPlan, LogicalPlanBuilder, Sort, SortExpr,
    },
    optimizer::{
        optimize_unions::OptimizeUnions, Analyzer, AnalyzerRule, Optimizer, OptimizerRule,
    },
    physical_expr::{
        expressions::Column as PhysicalColumn, EquivalenceProperties, PhysicalSortExpr,
    },
    physical_plan::{
        apply_expression_roots,
        execution_plan::{Boundedness, EmissionType},
        filter_pushdown::{
            ChildPushdownResult, FilterPushdownPhase, FilterPushdownPropagation, PushedDown,
        },
        metrics::MetricsSet,
        sort_pushdown::SortOrderPushdownResult,
        stream::RecordBatchStreamAdapter,
        DisplayAs, DisplayFormatType, ExecutionPlan, Partitioning, PhysicalExpr, PlanProperties,
        SendableRecordBatchStream,
    },
    sql::{
        sqlparser::ast::{LimitClause, Statement},
        unparser::Unparser,
    },
};
use futures::StreamExt;
use optimizer::{OptimizeProjectionsFederation, PushDownFilterFederation};

pub use ast_analyzer::{AstAnalyzer, AstAnalyzerRule};
pub use executor::{
    LogicalOptimizer, SQLExecutor, SQLExecutorRef, SQLFilterPushDown, SqlQueryRewriter,
};
pub use remote_plan::{AttachRemotePlans, RemotePlanExec, RemotePlanNode};
pub use schema::{MultiSchemaProvider, SQLSchemaProvider};
pub use table::{RemoteTable, SQLTable, SQLTableSource};
pub use table_reference::{MultiPartTableReference, RemoteTableRef};

use crate::{
    get_table_source, schema_cast, FederatedPlanNode, FederatedQueryType,
    FederationAnalyzerForLogicalPlan, FederationAnalyzerRule, FederationPlanner,
    FederationProvider,
};

/// Returns a federation analyzer rule that is optimized for SQL federation.
pub fn federation_analyzer_rule() -> FederationAnalyzerRule {
    FederationAnalyzerRule::new().with_optimizer(Optimizer::with_rules(vec![
        Arc::new(OptimizeUnions::new()),
        Arc::new(PushDownFilterFederation::new()),
        Arc::new(OptimizeProjectionsFederation::new()),
    ]))
}

// SQLFederationProvider provides federation to SQL DMBSs.
#[derive(Debug)]
pub struct SQLFederationProvider {
    analyzer: Arc<Analyzer>,
    pub(crate) executor: Arc<dyn SQLExecutor>,
}

impl SQLFederationProvider {
    pub fn new(executor: Arc<dyn SQLExecutor>) -> Self {
        Self {
            analyzer: Arc::new(Analyzer::with_rules(vec![Arc::new(
                SQLFederationAnalyzerRule::new(Arc::clone(&executor)),
            )])),
            executor,
        }
    }

    pub fn executor(&self) -> &Arc<dyn SQLExecutor> {
        &self.executor
    }

    fn can_unparse_recursive_ctes(&self, plan: &LogicalPlan) -> Result<bool> {
        let mut recursive_queries = HashSet::new();
        let mut work_tables = HashSet::new();
        let mut needs_distinct = false;
        plan.apply_with_subqueries(|node| {
            match node {
                LogicalPlan::RecursiveQuery(query) => {
                    recursive_queries.insert(query.name.clone());
                    needs_distinct |= query.is_distinct;
                }
                LogicalPlan::TableScan(scan)
                    if crate::analyzer::is_cte_work_table(&scan.source)? =>
                {
                    work_tables.insert(scan.table_name.table().to_string());
                }
                _ => {}
            }
            Ok(datafusion::common::tree_node::TreeNodeRecursion::Continue)
        })?;
        // A recursive term cannot execute remotely without its CTE definition.
        // During local fallback, only its real remote scans may federate.
        if !work_tables.is_subset(&recursive_queries) {
            return Ok(false);
        }
        if recursive_queries.is_empty() {
            return Ok(true);
        }
        // Probe the recursive syntax alone. Table and expression rewrites belong
        // to final SQL generation and must not run as a capability check.
        let term = LogicalPlanBuilder::empty(true)
            .project([lit(1).alias("n")])?
            .build()?;
        let probe = LogicalPlanBuilder::from(term.clone())
            .to_recursive_query(
                "federation_recursive_probe".to_string(),
                term,
                needs_distinct,
            )?
            .build()?;
        Ok(Unparser::new(self.executor.dialect().as_ref())
            .plan_to_sql(&probe)
            .is_ok())
    }
}

/// Whether `plan` holds a node that has to run in `DataFusion`: the unparser refuses a
/// `MATERIALIZED` CTE and a table function applied to a relation, and writes an
/// `ASOF JOIN` in a syntax most SQL engines do not read. It writes a relation with no
/// rows, which optimizer rules make of `WHERE FALSE`, as a `SELECT` with no `FROM`,
/// which returns one row.
fn runs_only_in_datafusion(plan: &LogicalPlan) -> Result<bool> {
    let mut found = false;
    plan.apply_with_subqueries(|node| {
        found = match node {
            LogicalPlan::AsOfJoin(_) | LogicalPlan::MaterializedCte(_) => true,
            LogicalPlan::EmptyRelation(relation) => !relation.produce_one_row,
            // By name, because only the DataFusion fork has the node's type.
            LogicalPlan::Extension(extension) => extension.node.name() == "TableFunctionApply",
            _ => false,
        };
        Ok(if found {
            TreeNodeRecursion::Stop
        } else {
            TreeNodeRecursion::Continue
        })
    })?;
    Ok(found)
}

// A filter above DISTINCT ON applies after row selection. Keep it local rather
// than emitting it as WHERE or referencing a qualifier hidden by a derived table.
#[recursive::recursive]
fn can_unparse_distinct_on_filters(plan: &LogicalPlan, unsafe_filter_above: bool) -> Result<bool> {
    if unsafe_filter_above && matches!(plan, LogicalPlan::Distinct(Distinct::On(_))) {
        return Ok(false);
    }
    let unsafe_filter_above = unsafe_filter_above || matches!(plan, LogicalPlan::Filter(_));
    for input in plan.inputs() {
        if !can_unparse_distinct_on_filters(input, unsafe_filter_above)? {
            return Ok(false);
        }
    }
    let mut safe = true;
    plan.apply_subqueries(|subquery| {
        safe &= can_unparse_distinct_on_filters(subquery, false)?;
        Ok(if safe {
            TreeNodeRecursion::Continue
        } else {
            TreeNodeRecursion::Stop
        })
    })?;
    Ok(safe)
}

impl FederationProvider for SQLFederationProvider {
    fn name(&self) -> &str {
        "sql_federation_provider"
    }

    fn compute_context(&self) -> Option<String> {
        self.executor.compute_context()
    }

    fn pre_federation_optimizer_rules(&self) -> Vec<Arc<dyn OptimizerRule + Send + Sync>> {
        self.executor.pre_federation_optimizer_rules()
    }

    fn analyzer(&self, plan: &LogicalPlan) -> Option<FederationAnalyzerForLogicalPlan> {
        if self.executor.can_execute_plan(plan)
            && !runs_only_in_datafusion(plan).unwrap_or(true)
            && self.can_unparse_recursive_ctes(plan).unwrap_or(false)
            && can_unparse_distinct_on_filters(plan, false).unwrap_or(false)
        {
            Some(Arc::clone(&self.analyzer).into())
        } else {
            Some(FederationAnalyzerForLogicalPlan::Unable)
        }
    }
}

#[derive(Debug)]
struct SQLFederationAnalyzerRule {
    planner: Arc<SQLFederationPlanner>,
}

impl SQLFederationAnalyzerRule {
    pub fn new(executor: Arc<dyn SQLExecutor>) -> Self {
        Self {
            planner: Arc::new(SQLFederationPlanner::new(Arc::clone(&executor))),
        }
    }
}

impl AnalyzerRule for SQLFederationAnalyzerRule {
    /// Try to rewrite `plan` to an optimized form.
    fn analyze(&self, plan: LogicalPlan, _config: &ConfigOptions) -> Result<LogicalPlan> {
        let (plan, query_type) = match plan {
            LogicalPlan::Explain(explain) => (
                explain.plan.as_ref().clone(),
                Some(FederatedQueryType::Explain),
            ),
            LogicalPlan::Analyze(analyze) => (
                analyze.input.as_ref().clone(),
                Some(FederatedQueryType::Analyze),
            ),
            plan => (plan, None),
        };

        if let LogicalPlan::Extension(Extension { ref node }) = plan {
            if node.name() == "Federated" {
                // Avoid attempting double federation
                return Ok(plan);
            }
        }

        let mut plan = LogicalPlan::Extension(Extension {
            node: Arc::new(FederatedPlanNode::new_with_query_type(
                plan.clone(),
                self.planner.clone(),
                query_type,
            )),
        });
        if let Some(mut rewriter) = self.planner.executor.logical_optimizer() {
            plan = rewriter(plan)?;
        }

        Ok(plan)
    }

    /// A human readable name for this analyzer rule
    fn name(&self) -> &str {
        "federate_sql"
    }
}

#[derive(Debug)]
pub struct SQLFederationPlanner {
    pub(crate) executor: Arc<dyn SQLExecutor>,
}

impl SQLFederationPlanner {
    pub fn new(executor: Arc<dyn SQLExecutor>) -> Self {
        Self { executor }
    }

    pub fn executor(&self) -> &Arc<dyn SQLExecutor> {
        &self.executor
    }
}

#[async_trait]
impl FederationPlanner for SQLFederationPlanner {
    async fn plan_federation(
        &self,
        node: &FederatedPlanNode,
        _session_state: &SessionState,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let schema = Arc::new(node.plan().schema().as_arrow().clone());
        let plan = node.plan().clone();
        let statistics = self.executor.statistics(&plan).await?;
        let virtual_plan = VirtualExecutionPlan::new(
            plan,
            Arc::clone(&self.executor),
            statistics,
            node.query_type(),
        );

        // When the query is being explained, fetch the remote engine's own plan now —
        // this is the only place an async call can be made. It is held pending, not
        // attached, until [`AttachRemotePlans`] runs after physical optimization.
        let virtual_plan = match node.query_type() {
            Some(query_type) => {
                let sql = virtual_plan.final_sql()?;
                match self.executor.explain_plan(&sql, query_type).await? {
                    Some(remote_plan) => virtual_plan.with_remote_plan(remote_plan),
                    None => virtual_plan,
                }
            }
            None => virtual_plan,
        };

        let schema_cast_exec = schema_cast::SchemaCastScanExec::new(Arc::new(virtual_plan), schema);
        Ok(Arc::new(schema_cast_exec))
    }
}

#[derive(Debug, Clone)]
pub struct VirtualExecutionPlan {
    plan: LogicalPlan,
    executor: Arc<dyn SQLExecutor>,
    props: Arc<PlanProperties>,
    statistics: Statistics,
    query_type: Option<FederatedQueryType>,
    filters: Vec<Arc<dyn PhysicalExpr>>,
    /// The `LIMIT` taken into `plan` through `with_fetch`, if any. It is not
    /// reported as [`ExecutionPlan::fetch`]: see `with_fetch`.
    fetch: Option<usize>,
    /// The remote engine's plan, once [`AttachRemotePlans`] has materialized it.
    remote_plan: Option<Arc<dyn ExecutionPlan>>,
    /// The remote engine's plan as fetched during planning. Held aside rather than
    /// exposed through `children()` so this node stays a leaf while DataFusion
    /// optimizes: rules such as `EnsureCooperative` and `EnforceDistribution` treat
    /// leaves differently, and grafting early changes the plan that runs.
    pending_remote_plan: Option<RemotePlanNode>,
}

/// Whether the `ORDER BY` and `LIMIT` at the top of `plan` fit one `SELECT`:
/// none, a sort, a limit, or a limit over a sort. The unparser writes any other
/// stack of the two into a single query, where the innermost `ORDER BY` or
/// `LIMIT` overwrites the ones above it, so the SQL would sort or cut the rows
/// differently from the plan.
fn renders_as_one_select(plan: &LogicalPlan) -> bool {
    let mut clauses = vec![];
    let mut node = plan;
    loop {
        node = match node {
            LogicalPlan::Sort(sort) => {
                clauses.push("sort");
                &sort.input
            }
            LogicalPlan::Limit(limit) => {
                clauses.push("limit");
                &limit.input
            }
            _ => break,
        };
    }
    matches!(
        clauses.as_slice(),
        [] | ["sort"] | ["limit"] | ["limit", "sort"]
    )
}

impl VirtualExecutionPlan {
    pub fn new(
        plan: LogicalPlan,
        executor: Arc<dyn SQLExecutor>,
        statistics: Statistics,
        query_type: Option<FederatedQueryType>,
    ) -> Self {
        let schema: Schema = <DFSchema as AsRef<Schema>>::as_ref(plan.schema().as_ref()).clone();
        let props = PlanProperties::new(
            EquivalenceProperties::new(Arc::new(schema)),
            Partitioning::UnknownPartitioning(1),
            EmissionType::Incremental,
            Boundedness::Bounded,
        );
        Self {
            plan,
            executor,
            props: Arc::new(props),
            statistics,
            query_type,
            filters: Vec::new(),
            fetch: None,
            remote_plan: None,
            pending_remote_plan: None,
        }
    }

    /// Records the remote engine's plan, to be attached as this node's child once
    /// physical optimization is done. See [`AttachRemotePlans`].
    #[must_use]
    pub fn with_remote_plan(mut self, remote_plan: RemotePlanNode) -> Self {
        self.pending_remote_plan = Some(remote_plan);
        self
    }

    /// Turns a pending remote plan into this node's child. `None` when there is
    /// nothing to attach, so callers can leave the plan untouched.
    fn materialize_remote_plan(&self) -> Option<Self> {
        let pending = self.pending_remote_plan.clone()?;
        Some(Self {
            remote_plan: Some(RemotePlanExec::new(pending)),
            pending_remote_plan: None,
            ..self.clone()
        })
    }

    pub fn plan(&self) -> &LogicalPlan {
        &self.plan
    }

    pub fn executor(&self) -> &Arc<dyn SQLExecutor> {
        &self.executor
    }

    pub fn statistics(&self) -> &Statistics {
        &self.statistics
    }

    /// The directive this query was federated under, if it was explained.
    pub fn query_type(&self) -> Option<FederatedQueryType> {
        self.query_type
    }

    /// The remote engine's plan, present only when the query is being explained and
    /// the executor implements [`SQLExecutor::explain_plan`].
    pub fn remote_plan(&self) -> Option<&Arc<dyn ExecutionPlan>> {
        self.remote_plan.as_ref()
    }

    /// Whether `plan` unparses to SQL whose top-level `LIMIT` and `OFFSET` are
    /// exactly `fetch` and `skip`. The unparser folds a fetch already in the plan,
    /// such as a sort's, into the same clause, so the SQL can carry a tighter
    /// count than the `Limit` above it.
    fn sql_limits(&self, plan: &LogicalPlan, skip: usize, fetch: usize) -> bool {
        let Ok(Statement::Query(query)) =
            Unparser::new(self.executor.dialect().as_ref()).plan_to_sql(plan)
        else {
            return false;
        };
        let (limit, offset) = match &query.limit_clause {
            Some(LimitClause::LimitOffset {
                limit: Some(limit),
                offset,
                limit_by,
            }) if limit_by.is_empty() => (limit, offset.as_ref().map(|offset| &offset.value)),
            Some(LimitClause::OffsetCommaLimit { offset, limit }) => (limit, Some(offset)),
            _ => return false,
        };
        let skip_matches = match offset {
            Some(offset) => offset.to_string() == skip.to_string(),
            None => skip == 0,
        };
        limit.to_string() == fetch.to_string() && skip_matches
    }

    fn schema(&self) -> SchemaRef {
        let df_schema = self.plan.schema().as_ref();
        Arc::new(<DFSchema as AsRef<Schema>>::as_ref(df_schema).clone())
    }

    /// The SQL sent to the remote engine.
    ///
    /// `EXPLAIN`/`EXPLAIN ANALYZE` never change this. The directive would make the
    /// remote return its own plan text — a different schema than
    /// [`schema_cast::SchemaCastScanExec`] expects, and for SQLite not even valid
    /// syntax. The remote plan is obtained separately, via
    /// [`SQLExecutor::explain_plan`], and attached as this node's child.
    fn final_sql(&self) -> Result<String> {
        if !can_unparse_distinct_on_filters(&self.plan, false)? {
            return Err(DataFusionError::NotImplemented(
                "A filter above DISTINCT ON must execute after row selection".to_string(),
            ));
        }
        let known_rewrites = collect_known_rewrites(&self.plan)?;
        let plan = RewriteTableScanAnalyzer::rewrite(self.plan.clone(), &known_rewrites)?;
        let (logical_optimizers, ast_analyzers, sql_query_rewriters) = gather_analyzers(&plan)?;
        let plan = apply_logical_optimizers(plan, logical_optimizers)?;
        let ast = self.plan_to_statement(&plan)?;
        let ast = self.rewrite_with_executor_ast_analyzer(ast)?;
        let mut ast = apply_ast_analyzers(ast, ast_analyzers)?;
        RewriteMultiTableReference::rewrite(&mut ast, known_rewrites);
        apply_sql_query_rewriters(ast.to_string(), sql_query_rewriters)
    }

    fn rewrite_with_executor_ast_analyzer(
        &self,
        ast: Statement,
    ) -> Result<Statement, datafusion::error::DataFusionError> {
        if let Some(mut analyzer) = self.executor.ast_analyzer() {
            Ok(analyzer.analyze(ast)?)
        } else {
            Ok(ast)
        }
    }

    fn plan_to_statement(&self, plan: &LogicalPlan) -> Result<Statement> {
        Unparser::new(self.executor.dialect().as_ref()).plan_to_sql(plan)
    }
}

fn gather_analyzers(
    plan: &LogicalPlan,
) -> Result<(
    Vec<LogicalOptimizer>,
    Vec<AstAnalyzer>,
    Vec<SqlQueryRewriter>,
)> {
    let mut logical_optimizers = vec![];
    let mut ast_analyzers = vec![];
    let mut sql_query_rewriters = vec![];

    plan.apply(|node| {
        if let LogicalPlan::TableScan(table) = node {
            // A scan with no federated source of its own contributes no
            // analyzers. That is reachable: a recursive CTE's recursive term
            // refers to the CTE by name, which plans as a `TableScan` over a
            // `CteWorkTable`, and the work table now travels *inside* the
            // federated plan rather than forcing the boundary below it. It
            // resolves in whichever engine runs the enclosing `RecursiveQuery`,
            // so there is nothing to gather from it.
            let Some(provider) = get_table_source(&table.source)? else {
                return Ok(datafusion::common::tree_node::TreeNodeRecursion::Continue);
            };
            if let Some(source) =
                (provider.as_ref() as &dyn std::any::Any).downcast_ref::<SQLTableSource>()
            {
                if let Some(analyzer) = source.table.logical_optimizer() {
                    logical_optimizers.push(analyzer);
                }
                if let Some(analyzer) = source.table.ast_analyzer() {
                    ast_analyzers.push(analyzer);
                }
                if let Some(rewriter) = source.table.sql_query_rewriter() {
                    sql_query_rewriters.push(rewriter);
                }
            }
        }
        Ok(datafusion::common::tree_node::TreeNodeRecursion::Continue)
    })?;

    Ok((logical_optimizers, ast_analyzers, sql_query_rewriters))
}

fn apply_logical_optimizers(
    mut plan: LogicalPlan,
    analyzers: Vec<LogicalOptimizer>,
) -> Result<LogicalPlan> {
    for mut analyzer in analyzers {
        let old_schema = plan.schema().clone();
        plan = analyzer(plan)?;
        let new_schema = plan.schema();
        if &old_schema != new_schema {
            return Err(DataFusionError::Execution(format!(
                "Schema altered during logical analysis, expected: {old_schema}, found: {new_schema}",
            )));
        }
    }
    Ok(plan)
}

fn apply_ast_analyzers(mut statement: Statement, analyzers: Vec<AstAnalyzer>) -> Result<Statement> {
    for mut analyzer in analyzers {
        statement = analyzer.analyze(statement)?;
    }
    Ok(statement)
}

fn apply_sql_query_rewriters(
    mut query: String,
    rewriters: Vec<SqlQueryRewriter>,
) -> Result<String> {
    for mut rewriter in rewriters {
        query = rewriter(query)?;
    }
    Ok(query)
}

impl DisplayAs for VirtualExecutionPlan {
    fn fmt_as(&self, t: DisplayFormatType, f: &mut fmt::Formatter) -> std::fmt::Result {
        // `EXPLAIN FORMAT TREE` lays each node out in a narrow box and splits the
        // text on newlines, so the single-line form below word-wraps into unreadable
        // fragments. Emit one `key=value` per line instead, and only the SQL that is
        // actually sent — the intermediate rewrites belong in the indent format.
        if matches!(t, DisplayFormatType::TreeRender) {
            writeln!(f, "name={}", self.executor.name())?;
            if let Some(ctx) = self.executor.compute_context() {
                writeln!(f, "compute_context={ctx}")?;
            }
            if let Ok(sql) = self.final_sql() {
                writeln!(f, "sql={sql}")?;
            }
            return Ok(());
        }

        write!(f, "VirtualExecutionPlan")?;
        write!(f, " name={}", self.executor.name())?;
        if let Some(ctx) = self.executor.compute_context() {
            write!(f, " compute_context={ctx}")?;
        };
        let known_rewrites = match collect_known_rewrites(&self.plan) {
            Ok(rewrites) => rewrites,
            Err(_) => return Ok(()),
        };
        let mut plan = match RewriteTableScanAnalyzer::rewrite(self.plan.clone(), &known_rewrites) {
            Ok(plan) => plan,
            Err(_) => self.plan.clone(),
        };
        if let Ok(statement) = self.plan_to_statement(&plan) {
            write!(f, " base_sql={statement}")?;
        }

        let (logical_optimizers, ast_analyzers, _sql_query_rewriters) =
            match gather_analyzers(&plan) {
                Ok(analyzers) => analyzers,
                Err(_) => return Ok(()),
            };

        let old_plan = plan.clone();

        plan = match apply_logical_optimizers(plan, logical_optimizers) {
            Ok(plan) => plan,
            _ => return Ok(()),
        };

        let statement = match self.plan_to_statement(&plan) {
            Ok(statement) => statement,
            _ => return Ok(()),
        };

        if plan != old_plan {
            write!(f, " rewritten_logical_sql={statement}")?;
        }

        let old_statement = statement.clone();
        let statement = match self.rewrite_with_executor_ast_analyzer(statement) {
            Ok(statement) => statement,
            _ => return Ok(()),
        };
        if old_statement != statement {
            write!(f, " rewritten_executor_sql={statement}")?;
        }

        let old_statement = statement.clone();
        let statement = match apply_ast_analyzers(statement, ast_analyzers) {
            Ok(statement) => statement,
            _ => return Ok(()),
        };
        if old_statement != statement {
            write!(f, " rewritten_ast_analyzer={statement}")?;
        }

        let final_sql = match self.final_sql() {
            Ok(sql) => sql,
            _ => return Ok(()),
        };
        if old_statement.to_string() != final_sql {
            write!(f, " rewritten_sql={final_sql}")?;
        }

        Ok(())
    }
}

impl ExecutionPlan for VirtualExecutionPlan {
    fn name(&self) -> &str {
        "sql_federation_exec"
    }

    fn schema(&self) -> SchemaRef {
        self.schema()
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        // Only ever the remote engine's plan, and only while explaining. It is
        // display-only, and `with_new_children` below keeps it out of reach of
        // physical optimizer rules.
        self.remote_plan.iter().collect()
    }

    /// Visits the filters pushed down into this node; the executor applies them
    /// inside `execute`.
    fn apply_expressions(
        &self,
        f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
    ) -> Result<TreeNodeRecursion> {
        apply_expression_roots(&self.filters, f)
    }

    fn with_new_children(
        self: Arc<Self>,
        _: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        Ok(self)
    }

    fn execute(
        &self,
        _partition: usize,
        _context: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        let sql = self.final_sql()?;
        let schema = self.schema();
        if !schema.fields().is_empty() || self.executor.dialect().supports_empty_select_list() {
            return self.executor.execute(&sql, schema, &self.filters);
        }

        // A plan with no output column, such as a scan that only feeds `count(*)`,
        // unparses as `SELECT 1` for a dialect without an empty select list, so
        // the remote engine answers with that one placeholder column. Ask the
        // executor for the column the SQL returns, then keep only the row count
        // the plan's empty schema describes.
        let placeholder = Arc::new(Schema::new(vec![Field::new("1", DataType::Int64, true)]));
        let rows = self.executor.execute(&sql, placeholder, &self.filters)?;
        let output_schema = Arc::clone(&schema);
        let rows = rows.map(move |batch| {
            let batch = batch?;
            if batch.num_columns() != 1 {
                return Err(DataFusionError::Execution(format!(
                    "Remote query for an empty projection returned {} columns, expected the 1 placeholder column of `{sql}`",
                    batch.num_columns()
                )));
            }
            let options = RecordBatchOptions::new().with_row_count(Some(batch.num_rows()));
            Ok(RecordBatch::try_new_with_options(
                Arc::clone(&output_schema),
                vec![],
                &options,
            )?)
        });
        Ok(Box::pin(RecordBatchStreamAdapter::new(schema, rows)))
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.props
    }

    fn partition_statistics(&self, _partition: Option<usize>) -> Result<Arc<Statistics>> {
        Ok(Arc::new(self.statistics.clone()))
    }

    /// Accepts a sort pushed down from above when the executor orders rows as
    /// `DataFusion` would ([`SQLExecutor::supports_sort_pushdown`]): the sort is
    /// added to the federated plan, so the remote SQL carries the `ORDER BY`, and
    /// the ordering is declared so `DataFusion` drops its own sort. Only sorts on
    /// this node's output columns are accepted, only where one `SELECT` can
    /// express them (not across a `LIMIT`, and not over another `ORDER BY`), and
    /// only when the executor can run the sorted plan, as it would decide for the
    /// same sort in the logical plan.
    fn try_pushdown_sort(
        &self,
        order: &[PhysicalSortExpr],
    ) -> Result<SortOrderPushdownResult<Arc<dyn ExecutionPlan>>> {
        if order.is_empty() || !self.executor.supports_sort_pushdown() {
            return Ok(SortOrderPushdownResult::Unsupported);
        }
        let schema = self.plan.schema();
        let mut keys = Vec::with_capacity(order.len());
        for sort in order {
            let Some(column) = sort.expr.downcast_ref::<PhysicalColumn>() else {
                return Ok(SortOrderPushdownResult::Unsupported);
            };
            if column.index() >= schema.fields().len() {
                return Ok(SortOrderPushdownResult::Unsupported);
            }
            let (qualifier, field) = schema.qualified_field(column.index());
            if field.name() != column.name() {
                return Ok(SortOrderPushdownResult::Unsupported);
            }
            keys.push(SortExpr::new(
                Expr::Column(datafusion::common::Column::new(
                    qualifier.cloned(),
                    field.name(),
                )),
                !sort.options.descending,
                sort.options.nulls_first,
            ));
        }

        let plan = LogicalPlan::Sort(Sort {
            expr: keys,
            input: Arc::new(self.plan.clone()),
            fetch: None,
        });
        if !renders_as_one_select(&plan) || !self.executor.can_execute_plan(&plan) {
            return Ok(SortOrderPushdownResult::Unsupported);
        }
        let props = PlanProperties::clone(&self.props).with_eq_properties(
            EquivalenceProperties::new_with_orderings(self.schema(), vec![order.to_vec()]),
        );
        // A remote plan fetched for EXPLAIN describes the SQL before the sort was
        // added, so it is dropped rather than shown beside SQL it did not run.
        Ok(SortOrderPushdownResult::Exact {
            inner: Arc::new(Self {
                plan,
                props: Arc::new(props),
                remote_plan: None,
                pending_remote_plan: None,
                ..self.clone()
            }),
        })
    }

    /// Takes a limit pushed down from above into the federated plan, so the
    /// remote SQL carries the `LIMIT` and the remote returns only those rows.
    ///
    /// Declined, leaving the limit to `DataFusion`, when the remote could not run
    /// it as written: a count past the signed 64-bit `LIMIT` SQL engines take, a
    /// plan the executor would not federate or its dialect cannot render, a
    /// limit over an `ORDER BY` and `LIMIT` stack one `SELECT` cannot express, a
    /// limit the SQL would not carry, or filters already handed to the executor,
    /// which may apply them after the `LIMIT` rather than before it.
    ///
    /// The limit taken is not reported as [`ExecutionPlan::fetch`].
    /// `LimitPushdown` treats a reported fetch as satisfying a tighter limit
    /// above and then drops that limit if this node declines it, so a node that
    /// may decline cannot report one.
    fn with_fetch(&self, limit: Option<usize>) -> Option<Arc<dyn ExecutionPlan>> {
        let limit = limit?;
        if self.fetch.is_some_and(|fetch| fetch <= limit) {
            return Some(Arc::new(self.clone()));
        }
        if !self.filters.is_empty() || i64::try_from(limit).is_err() {
            return None;
        }
        // A limit already at the top of the plan, whether this node added it or
        // the federated query carried it, absorbs the new one and keeps its
        // offset: nested limits unparse as the innermost one, so a second
        // `Limit` would leave the SQL with the looser count.
        let (input, skip, limit) = match &self.plan {
            LogicalPlan::Limit(top) => {
                let (Ok(SkipType::Literal(skip)), Ok(FetchType::Literal(fetch))) =
                    (top.get_skip_type(), top.get_fetch_type())
                else {
                    return None;
                };
                let limit = fetch.map_or(limit, |fetch| fetch.min(limit));
                (top.input.as_ref().clone(), skip, limit)
            }
            plan => (plan.clone(), 0, limit),
        };
        let plan = LogicalPlanBuilder::from(input)
            .limit(skip, Some(limit))
            .and_then(LogicalPlanBuilder::build)
            .ok()?;
        if !renders_as_one_select(&plan)
            || !self.executor.can_execute_plan(&plan)
            || !self.sql_limits(&plan, skip, limit)
        {
            return None;
        }
        let statistics = self.statistics.clone().with_fetch(Some(limit), 0, 1).ok()?;
        // A remote plan fetched for EXPLAIN describes the SQL before the limit
        // was added, so it is dropped rather than shown beside SQL it did not run.
        Some(Arc::new(Self {
            plan,
            statistics,
            fetch: Some(limit),
            remote_plan: None,
            pending_remote_plan: None,
            ..self.clone()
        }))
    }

    fn metrics(&self) -> Option<MetricsSet> {
        self.executor.metrics()
    }

    fn handle_child_pushdown_result(
        &self,
        _phase: FilterPushdownPhase,
        child_pushdown_result: ChildPushdownResult,
        _config: &ConfigOptions,
    ) -> Result<FilterPushdownPropagation<Arc<dyn ExecutionPlan>>> {
        // Ask the executor whether it will apply each filter inside execute().
        // Filters the executor claims to handle are accepted (PushedDown::Yes), allowing
        // the parent FilterExec to be removed — the executor is then responsible for
        // applying them (e.g. by injecting them into the SQL at execution time).
        // Filters the executor does not handle are declined (PushedDown::No), keeping
        // the FilterExec in place for local evaluation.
        //
        // Note: filters that were part of the federation plan are already baked into
        // final_sql() and never appear here — this path only sees filters that were
        // NOT absorbed during logical federation planning.
        //
        // Once the plan carries a `LIMIT`, every filter stays above this node: the
        // plan applies it to the limited rows, and an executor that injected it
        // into the SQL would apply it before the `LIMIT` instead.
        // A post-filter must also stay after DISTINCT ON's row selection.
        if self.fetch.is_some() || !can_unparse_distinct_on_filters(&self.plan, true)? {
            return Ok(FilterPushdownPropagation {
                filters: vec![PushedDown::No; child_pushdown_result.parent_filters.len()],
                updated_node: None,
            });
        }
        let filter_refs: Vec<&dyn PhysicalExpr> = child_pushdown_result
            .parent_filters
            .iter()
            .map(|f| f.filter.as_ref())
            .collect();
        let executor_support = self.executor.supports_filters_pushdown(&filter_refs);

        // Exact   → pass to execute(), remove FilterExec (PushedDown::Yes)
        // Inexact → pass to execute() as a hint, keep FilterExec (PushedDown::No)
        // Unsupported → do not pass, keep FilterExec (PushedDown::No)
        let pushdown_results: Vec<PushedDown> = executor_support
            .iter()
            .map(|s| match s {
                SQLFilterPushDown::Exact => PushedDown::Yes,
                SQLFilterPushDown::Inexact | SQLFilterPushDown::Unsupported => PushedDown::No,
            })
            .collect();

        let accepted: Vec<Arc<dyn PhysicalExpr>> = child_pushdown_result
            .parent_filters
            .iter()
            .zip(&executor_support)
            .filter(|(_, s)| matches!(s, SQLFilterPushDown::Exact | SQLFilterPushDown::Inexact))
            .map(|(f, _)| Arc::clone(&f.filter))
            .collect();

        if accepted.is_empty() {
            return Ok(FilterPushdownPropagation {
                filters: pushdown_results,
                updated_node: None,
            });
        }

        let mut node = self.clone();
        node.filters = accepted;
        Ok(FilterPushdownPropagation {
            filters: pushdown_results,
            updated_node: Some(Arc::new(node)),
        })
    }
}

#[allow(clippy::type_complexity)]
#[cfg(test)]
mod tests {
    use std::any::Any;
    use std::collections::HashSet;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::Arc;

    use crate::sql::{
        RemoteTableRef, SQLExecutor, SQLFederationProvider, SQLTable, SQLTableSource,
    };
    use crate::FederatedTableProviderAdaptor;
    use async_trait::async_trait;
    use datafusion::arrow::array::Array;
    use datafusion::arrow::datatypes::{Schema, SchemaRef};
    use datafusion::common::tree_node::TreeNodeRecursion;
    use datafusion::execution::SendableRecordBatchStream;
    use datafusion::execution::SessionStateBuilder;
    use datafusion::logical_expr::expr::Alias;
    use datafusion::logical_expr::{LogicalPlanBuilder, Projection, TableSource};
    use datafusion::optimizer::eliminate_filter::EliminateFilter;
    use datafusion::optimizer::OptimizerRule;
    use datafusion::prelude::{lit, Expr};
    use datafusion::sql::unparser::dialect::Dialect;
    use datafusion::sql::unparser::{self};
    use datafusion::{
        arrow::datatypes::{DataType, Field},
        datasource::TableProvider,
        execution::config::SessionConfig,
        execution::context::SessionContext,
    };

    use super::table::RemoteTable;
    use super::*;
    use crate::FederatedQueryPlanner;

    #[derive(Clone)]
    struct TestExecutor {
        compute_context: String,

        // Return true if this subtree of a logicalplan cannot be federated
        cannot_federate: Option<Arc<dyn Fn(&LogicalPlan) -> bool + Send + Sync>>,
    }

    impl std::fmt::Debug for TestExecutor {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.debug_struct("TestExecutor")
                .field("compute_context", &self.compute_context)
                .field("cannot_federate_fn", &self.cannot_federate.is_some())
                .finish_non_exhaustive()
        }
    }

    #[async_trait]
    impl SQLExecutor for TestExecutor {
        fn name(&self) -> &str {
            "TestExecutor"
        }

        fn compute_context(&self) -> Option<String> {
            Some(self.compute_context.clone())
        }

        fn can_execute_plan(&self, logical_plan: &LogicalPlan) -> bool {
            let Some(ref fnc) = self.cannot_federate else {
                return true;
            };
            !logical_plan.exists(|p| Ok(fnc(p))).unwrap_or(false)
        }

        fn pre_federation_optimizer_rules(&self) -> Vec<Arc<dyn OptimizerRule + Send + Sync>> {
            if self.compute_context == "pre_federation_optimizer" {
                vec![Arc::new(EliminateFilter::new())]
            } else {
                vec![]
            }
        }

        fn dialect(&self) -> Arc<dyn Dialect> {
            Arc::new(unparser::dialect::DefaultDialect {})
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

    fn get_test_table_provider(name: String, executor: TestExecutor) -> Arc<dyn TableProvider> {
        let schema = Arc::new(Schema::new(vec![
            Field::new("a", DataType::Int64, false),
            Field::new("b", DataType::Utf8, false),
            Field::new("c", DataType::Date32, false),
        ]));
        let table_ref = RemoteTableRef::try_from(name).unwrap();
        let table = Arc::new(RemoteTable::new(table_ref, schema));
        let provider = Arc::new(SQLFederationProvider::new(Arc::new(executor)));
        let table_source = Arc::new(SQLTableSource { provider, table });
        Arc::new(FederatedTableProviderAdaptor::new(table_source))
    }

    fn get_test_table_provider_with_table(
        table: Arc<dyn SQLTable>,
        executor: TestExecutor,
    ) -> Arc<dyn TableProvider> {
        let provider = Arc::new(SQLFederationProvider::new(Arc::new(executor)));
        let table_source = Arc::new(SQLTableSource::new_with_table(provider, table));
        Arc::new(FederatedTableProviderAdaptor::new(table_source))
    }

    #[derive(Debug)]
    struct SqlRewriteTable {
        table: RemoteTable,
        rewrite_calls: Arc<AtomicUsize>,
        suffix: String,
    }

    impl SqlRewriteTable {
        fn new(
            table_ref: RemoteTableRef,
            schema: SchemaRef,
            rewrite_calls: Arc<AtomicUsize>,
            suffix: impl Into<String>,
        ) -> Self {
            Self {
                table: RemoteTable::new(table_ref, schema),
                rewrite_calls,
                suffix: suffix.into(),
            }
        }
    }

    impl SQLTable for SqlRewriteTable {
        fn as_any(&self) -> &dyn Any {
            self
        }

        fn table_reference(&self) -> MultiPartTableReference {
            self.table.table_reference().clone()
        }

        fn schema(&self) -> SchemaRef {
            Arc::clone(self.table.schema())
        }

        fn sql_query_rewriter(&self) -> Option<SqlQueryRewriter> {
            let rewrite_calls = Arc::clone(&self.rewrite_calls);
            let suffix = self.suffix.clone();
            Some(Box::new(move |sql| {
                rewrite_calls.fetch_add(1, Ordering::SeqCst);
                Ok(format!("{sql} {suffix}"))
            }))
        }
    }

    #[tokio::test]
    async fn basic_sql_federation_test() -> Result<(), DataFusionError> {
        let test_executor_a = TestExecutor {
            compute_context: "a".into(),
            cannot_federate: None,
        };

        let test_executor_b = TestExecutor {
            compute_context: "b".into(),
            cannot_federate: None,
        };

        let table_a1_ref = "table_a1".to_string();
        let table_a1 = get_test_table_provider(table_a1_ref.clone(), test_executor_a.clone());

        let table_a2_ref = "table_a2".to_string();
        let table_a2 = get_test_table_provider(table_a2_ref.clone(), test_executor_a);

        let table_b1_ref = "table_b1(1)".to_string();
        let table_b1_df_ref = "table_local_b1".to_string();

        let table_b1 = get_test_table_provider(table_b1_ref.clone(), test_executor_b);

        // Create a new SessionState with the optimizer rule we created above
        let state = crate::default_session_state();
        let ctx = SessionContext::new_with_state(state);

        ctx.register_table(table_a1_ref.clone(), table_a1).unwrap();
        ctx.register_table(table_a2_ref.clone(), table_a2).unwrap();
        ctx.register_table(table_b1_df_ref.clone(), table_b1)
            .unwrap();

        let query = r#"
            SELECT * FROM table_a1
            UNION ALL
            SELECT * FROM table_a2
            UNION ALL
            SELECT * FROM table_local_b1;
        "#;

        let df = ctx.sql(query).await?;

        let logical_plan = df.into_optimized_plan()?;

        let mut table_a1_federated = false;
        let mut table_a2_federated = false;
        let mut table_b1_federated = false;

        let _ = logical_plan.apply(|node| {
            if let LogicalPlan::Extension(node) = node {
                if let Some(node) = node.node.as_any().downcast_ref::<FederatedPlanNode>() {
                    let _ = node.plan().apply(|node| {
                        if let LogicalPlan::TableScan(table) = node {
                            if table.table_name.table() == table_a1_ref {
                                table_a1_federated = true;
                            }
                            if table.table_name.table() == table_a2_ref {
                                table_a2_federated = true;
                            }
                            // assuming table name is rewritten via analyzer
                            if table.table_name.table() == table_b1_df_ref {
                                table_b1_federated = true;
                            }
                        }
                        Ok(TreeNodeRecursion::Continue)
                    });
                }
            }
            Ok(TreeNodeRecursion::Continue)
        });

        assert!(table_a1_federated);
        assert!(table_a2_federated);
        assert!(table_b1_federated);

        let physical_plan = ctx.state().create_physical_plan(&logical_plan).await?;

        let mut final_queries = vec![];

        let _ = physical_plan.apply(|node| {
            if node.name() == "sql_federation_exec" {
                let node = node.downcast_ref::<VirtualExecutionPlan>().unwrap();

                final_queries.push(node.final_sql()?);
            }
            Ok(TreeNodeRecursion::Continue)
        });

        let expected = vec![
            "SELECT table_a1.a, table_a1.b, table_a1.c FROM table_a1",
            "SELECT table_a2.a, table_a2.b, table_a2.c FROM table_a2",
            "SELECT table_b1.a, table_b1.b, table_b1.c FROM table_b1(1) table_b1",
        ];

        assert_eq!(
            HashSet::<&str>::from_iter(final_queries.iter().map(|x| x.as_str())),
            HashSet::from_iter(expected)
        );

        Ok(())
    }

    #[tokio::test]
    async fn provider_optimizer_runs_before_capability_check() -> Result<(), DataFusionError> {
        let capability_saw_unoptimized_filter = Arc::new(AtomicBool::new(false));
        let capability_observation = Arc::clone(&capability_saw_unoptimized_filter);
        let executor = TestExecutor {
            compute_context: "pre_federation_optimizer".into(),
            cannot_federate: Some(Arc::new(move |plan| {
                if matches!(plan, LogicalPlan::Filter(_)) {
                    capability_observation.store(true, Ordering::SeqCst);
                    return true;
                }
                false
            })),
        };
        let table_name = "provider_optimizer_table";
        let table = get_test_table_provider(table_name.to_string(), executor);
        let plan = LogicalPlanBuilder::scan(
            table_name,
            datafusion::datasource::provider_as_source(table),
            None,
        )?
        .filter(lit(true))?
        .build()?;
        assert!(
            plan.exists(|plan| Ok(matches!(plan, LogicalPlan::Filter(_))))?,
            "the test plan must reach the analyzer with a filter for the provider optimizer to remove"
        );
        let analyzed = federation_analyzer_rule().analyze(plan, &ConfigOptions::default())?;

        assert!(
            !capability_saw_unoptimized_filter.load(Ordering::SeqCst),
            "no provider capability check may run before the provider optimizer removes the filter"
        );

        let LogicalPlan::Extension(Extension { node }) = analyzed else {
            panic!("expected the provider optimizer to make the full plan federatable");
        };
        let federated = node
            .as_any()
            .downcast_ref::<FederatedPlanNode>()
            .expect("expected a FederatedPlanNode");
        assert!(
            !federated
                .plan()
                .exists(|plan| Ok(matches!(plan, LogicalPlan::Filter(_))))?,
            "the plan checked for capability and wrapped for federation must be optimized"
        );

        Ok(())
    }

    #[tokio::test]
    async fn basic_sql_federation_analyzer_rule_test() -> Result<(), DataFusionError> {
        let alias_non_federate: Arc<dyn Fn(&LogicalPlan) -> bool + Send + Sync> =
            Arc::new(|plan| match plan {
                LogicalPlan::Projection(Projection { expr, .. }) => expr.iter().any(|e| match e {
                    Expr::Alias(Alias { name, .. }) => name == "non_federate",
                    _ => false,
                }),
                _ => false,
            });

        let test_executor_a = TestExecutor {
            compute_context: "a".into(),
            cannot_federate: Some(Arc::clone(&alias_non_federate)),
        };

        let test_executor_b = TestExecutor {
            compute_context: "b".into(),
            cannot_federate: None,
        };

        let table_a1_ref = "table_a1".to_string();
        let table_a1 = get_test_table_provider(table_a1_ref.clone(), test_executor_a.clone());

        let table_b1_ref = "table_b1".to_string();
        let table_b1 = get_test_table_provider(table_b1_ref.clone(), test_executor_b.clone());

        let table_b2_ref = "table_b2".to_string();
        let table_b2 = get_test_table_provider(table_b2_ref.clone(), test_executor_b);

        // Create a new SessionState with the optimizer rule we created above
        let state = crate::default_session_state();
        let ctx = SessionContext::new_with_state(state);
        ctx.add_analyzer_rule(Arc::new(FederationAnalyzerRule::default()));

        ctx.register_table(table_a1_ref.clone(), table_a1).unwrap();
        ctx.register_table(table_b1_ref.clone(), table_b1).unwrap();
        ctx.register_table(table_b2_ref.clone(), table_b2).unwrap();

        // Basic unsupported federation of `AS 'non_federate'`. Note filter non_federate > 0 can be
        // pushed down since it will be optimised into `Filter: table_a1.a > Int64(0)`.
        insta::assert_snapshot!(ctx
            .sql(
                r#"SELECT a as non_federate, b, c FROM (SELECT a, b, c FROM table_a1) WHERE a > 0"#,
            )
            .await?
            .into_optimized_plan()?
            .display_indent(), @r"
        Projection: table_a1.a AS non_federate, table_a1.b, table_a1.c
          Federated
         Projection: table_a1.a, table_a1.b, table_a1.c
          Filter: table_a1.a > Int64(0)
            TableScan: table_a1
        ");

        // Basic join of two different context tables.
        insta::assert_snapshot!(ctx
            .sql(
                r#"SELECT b.a, b.b, a.b, a.c FROM table_a1 a JOIN table_b1 b ON a.a=b.a"#,
            )
            .await?
            .into_optimized_plan()?
            .display_indent(), @r"
        Projection: b.a, b.b, a.b, a.c
          Inner Join: a.a = b.a
            Federated
         Projection: a.a, a.b, a.c
          SubqueryAlias: a
            TableScan: table_a1
            Projection: b.a, b.b
              Federated
         Projection: b.a, b.b, b.c
          SubqueryAlias: b
            TableScan: table_b1
        "
        );

        // Basic join of two same-context tables.
        insta::assert_snapshot!(ctx
            .sql(
                r#"SELECT b.a, b.b, a.b, a.c FROM table_b1 a JOIN table_b2 b ON a.a=b.a"#,
            )
            .await?
            .into_optimized_plan()?
            .display_indent(), @r"
        Federated
         Projection: b.a, b.b, a.b, a.c
          Inner Join:  Filter: a.a = b.a
            SubqueryAlias: a
              TableScan: table_b1
            SubqueryAlias: b
              TableScan: table_b2
        "
        );

        // JOIN ON different contexts, one child has non-federateable [`LogicalPlan`].
        insta::assert_snapshot!(ctx
            .sql(
                r#"SELECT a.*, j.non_federate FROM (SELECT b.a AS a, b.b as 'non_federate', a.b as b, a.c as c FROM table_b1 a JOIN table_b2 b ON a.a=b.a) j JOIN table_a1 a ON j.a = a.a"#,
            )
            .await?
            .into_optimized_plan()?
            .display_indent(), @r"
        Projection: a.a, a.b, a.c, j.non_federate
          Inner Join: j.a = a.a
            Projection: j.a, j.non_federate
              Federated
         Projection: j.a, j.non_federate, j.b, j.c
          SubqueryAlias: j
            Projection: b.a, b.b AS non_federate, a.b, a.c
              Inner Join:  Filter: a.a = b.a
                SubqueryAlias: a
                  TableScan: table_b1
                SubqueryAlias: b
                  TableScan: table_b2
            Federated
         Projection: a.a, a.b, a.c
          SubqueryAlias: a
            TableScan: table_a1
        "
        );

        Ok(())
    }

    #[tokio::test]
    async fn multi_reference_sql_federation_test() -> Result<(), DataFusionError> {
        let test_executor_a = TestExecutor {
            compute_context: "test".into(),
            cannot_federate: None,
        };

        let lowercase_table_ref = "default.table".to_string();
        let lowercase_local_table_ref = "dftable".to_string();
        let lowercase_table =
            get_test_table_provider(lowercase_table_ref.clone(), test_executor_a.clone());

        let capitalized_table_ref = "default.Table(1)".to_string();
        let capitalized_local_table_ref = "dfview".to_string();
        let capitalized_table =
            get_test_table_provider(capitalized_table_ref.clone(), test_executor_a);

        // Create a new SessionState with the optimizer rule we created above
        let state = crate::default_session_state();
        let ctx = SessionContext::new_with_state(state);

        ctx.register_table(lowercase_local_table_ref.clone(), lowercase_table)
            .unwrap();
        ctx.register_table(capitalized_local_table_ref.clone(), capitalized_table)
            .unwrap();

        let query = r#"
                SELECT * FROM dftable
                UNION ALL
                SELECT * FROM dfview;
            "#;

        let df = ctx.sql(query).await?;

        let logical_plan = df.into_optimized_plan()?;

        let mut lowercase_table = false;
        let mut capitalized_table = false;

        let _ = logical_plan.apply(|node| {
            if let LogicalPlan::Extension(node) = node {
                if let Some(node) = node.node.as_any().downcast_ref::<FederatedPlanNode>() {
                    let _ = node.plan().apply(|node| {
                        if let LogicalPlan::TableScan(table) = node {
                            if table.table_name.table() == lowercase_local_table_ref {
                                lowercase_table = true;
                            }
                            if table.table_name.table() == capitalized_local_table_ref {
                                capitalized_table = true;
                            }
                        }
                        Ok(TreeNodeRecursion::Continue)
                    });
                }
            }
            Ok(TreeNodeRecursion::Continue)
        });

        assert!(lowercase_table);
        assert!(capitalized_table);

        let physical_plan = ctx.state().create_physical_plan(&logical_plan).await?;

        let mut final_queries = vec![];

        let _ = physical_plan.apply(|node| {
            if node.name() == "sql_federation_exec" {
                let node = node.downcast_ref::<VirtualExecutionPlan>().unwrap();

                final_queries.push(node.final_sql()?);
            }
            Ok(TreeNodeRecursion::Continue)
        });

        let expected = vec![
            r#"SELECT "table".a, "table".b, "table".c FROM "default"."table" UNION ALL SELECT "Table".a, "Table".b, "Table".c FROM "default"."Table"(1) Table"#,
        ];

        assert_eq!(
            HashSet::<&str>::from_iter(final_queries.iter().map(|x| x.as_str())),
            HashSet::from_iter(expected)
        );

        Ok(())
    }

    #[tokio::test]
    async fn explain_federation_test() -> Result<(), DataFusionError> {
        let executor = TestExecutor {
            compute_context: "test".into(),
            cannot_federate: None,
        };

        let local_table_ref = "table_local_explain".to_string();
        let remote_table_ref = "table_b1(1)".to_string();
        let table = get_test_table_provider(remote_table_ref, executor);

        let state = crate::default_session_state();
        let ctx = SessionContext::new_with_state(state);
        ctx.register_table(local_table_ref, table).unwrap();

        let plan = ctx
            .sql("EXPLAIN SELECT * FROM table_local_explain")
            .await?
            .into_optimized_plan()?;

        let LogicalPlan::Explain(ref explain) = plan else {
            panic!("Expected Explain at root, got: {}", plan.display_indent());
        };

        let mut found_federated = false;
        explain.plan.apply(|node| {
            if let LogicalPlan::Extension(extension) = node {
                if extension
                    .node
                    .as_any()
                    .downcast_ref::<FederatedPlanNode>()
                    .is_some()
                {
                    found_federated = true;
                    return Ok(TreeNodeRecursion::Stop);
                }
            }
            Ok(TreeNodeRecursion::Continue)
        })?;

        assert!(
            found_federated,
            "Expected a Federated node inside the Explain plan"
        );

        let annotated_plan = crate::FederatedQueryPlanner::annotate_query_directives(&plan)?
            .expect("Explain root should be annotated");
        let LogicalPlan::Explain(ref annotated_explain) = annotated_plan else {
            panic!(
                "Expected annotated Explain at root, got: {}",
                annotated_plan.display_indent()
            );
        };

        let physical_plan = ctx
            .state()
            .create_physical_plan(annotated_explain.plan.as_ref())
            .await?;
        let mut final_queries = vec![];
        physical_plan.apply(|node| {
            if node.name() == "sql_federation_exec" {
                let node = node.downcast_ref::<VirtualExecutionPlan>().unwrap();
                final_queries.push(node.final_sql()?);
            }
            Ok(TreeNodeRecursion::Continue)
        })?;

        // The query itself is sent unchanged; the directive is not injected into it.
        // The remote plan comes from `SQLExecutor::explain_plan` instead, which this
        // mock executor does not implement.
        assert_eq!(
            final_queries,
            vec!["SELECT table_b1.a, table_b1.b, table_b1.c FROM table_b1(1) table_b1".to_string()]
        );

        let batches = ctx
            .sql("EXPLAIN SELECT * FROM table_local_explain")
            .await?
            .collect()
            .await?;

        let explain_output: Vec<String> = batches
            .iter()
            .flat_map(|batch| {
                let col = batch
                    .column(1)
                    .as_any()
                    .downcast_ref::<datafusion::arrow::array::StringArray>()
                    .unwrap();
                (0..col.len()).map(move |index| col.value(index).to_string())
            })
            .collect();

        let combined = explain_output.join("\n");
        assert!(
            combined.contains(
                "rewritten_sql=SELECT table_b1.a, table_b1.b, table_b1.c FROM table_b1(1) table_b1"
            ),
            "Expected the un-prefixed remote SQL in output, got:\n{combined}",
        );
        assert!(
            !combined.contains("EXPLAIN SELECT"),
            "The directive must not be injected into the federated query, got:\n{combined}",
        );

        Ok(())
    }

    /// EXPLAIN ANALYZE keeps AnalyzeExec at the DataFusion level, and the federated
    /// query is sent unchanged so it returns rows for AnalyzeExec to measure. The
    /// remote engine's own plan is fetched separately, via
    /// [`SQLExecutor::explain_plan`], which this mock executor does not implement.
    #[tokio::test]
    async fn explain_analyze_federation_test() -> Result<(), DataFusionError> {
        let executor = TestExecutor {
            compute_context: "a".into(),
            cannot_federate: None,
        };

        let table_ref = "test_table".to_string();
        let table = get_test_table_provider(table_ref.clone(), executor);

        let state = crate::default_session_state();
        let ctx = SessionContext::new_with_state(state);
        ctx.register_table(table_ref, table).unwrap();

        // EXPLAIN ANALYZE wraps the query in LogicalPlan::Analyze.
        // The federation analyzer must NOT wrap the Analyze node itself.
        let plan = ctx
            .sql("EXPLAIN ANALYZE SELECT * FROM test_table")
            .await?
            .into_optimized_plan()?;

        // The top-level node must be Analyze, not Federated.
        assert!(
            matches!(plan, LogicalPlan::Analyze(_)),
            "Expected Analyze at root, got: {}",
            plan.display_indent()
        );

        // The inner plan should contain a Federated extension node.
        let mut found_federated = false;
        plan.apply(|node| {
            if let LogicalPlan::Extension(ext) = node {
                if ext.node.name() == "Federated" {
                    found_federated = true;
                    return Ok(TreeNodeRecursion::Stop);
                }
            }
            Ok(TreeNodeRecursion::Continue)
        })?;
        assert!(
            found_federated,
            "Expected a Federated node inside the Analyze plan"
        );

        // Physical planning should succeed (this is where it used to fail).
        let physical_plan = ctx.state().create_physical_plan(&plan).await?;
        assert_eq!(physical_plan.name(), "AnalyzeExec");

        let mut final_queries = vec![];
        physical_plan.apply(|node| {
            if node.name() == "sql_federation_exec" {
                let node = node.downcast_ref::<VirtualExecutionPlan>().unwrap();
                final_queries.push(node.final_sql()?);
            }
            Ok(TreeNodeRecursion::Continue)
        })?;

        assert_eq!(
            final_queries,
            vec!["SELECT test_table.a, test_table.b, test_table.c FROM test_table".to_string()]
        );

        Ok(())
    }

    #[tokio::test]
    async fn sql_query_rewriter_hook_invoked_and_rewrites_sql() -> Result<(), DataFusionError> {
        let executor = TestExecutor {
            compute_context: "rewrite".into(),
            cannot_federate: None,
        };
        let rewrite_calls = Arc::new(AtomicUsize::new(0));
        let table_ref = "table_with_rewriter".to_string();
        let table = Arc::new(SqlRewriteTable::new(
            table_ref.clone().try_into().unwrap(),
            Arc::new(Schema::new(vec![
                Field::new("a", DataType::Int64, false),
                Field::new("b", DataType::Utf8, false),
                Field::new("c", DataType::Date32, false),
            ])),
            Arc::clone(&rewrite_calls),
            "/* rewritten by sql_query_rewriter */",
        ));
        let table_provider = get_test_table_provider_with_table(table, executor);

        let state = crate::default_session_state();
        let ctx = SessionContext::new_with_state(state);
        ctx.register_table(table_ref.clone(), table_provider)
            .unwrap();

        let query = format!("SELECT * FROM {table_ref}");
        let df = ctx.sql(&query).await?;
        let logical_plan = df.into_optimized_plan()?;
        let physical_plan = ctx.state().create_physical_plan(&logical_plan).await?;

        let mut final_queries = vec![];
        physical_plan.apply(|node| {
            if node.name() == "sql_federation_exec" {
                let node = node.downcast_ref::<VirtualExecutionPlan>().unwrap();
                final_queries.push(node.final_sql()?);
            }
            Ok(TreeNodeRecursion::Continue)
        })?;

        let [final_query] = final_queries.as_slice() else {
            panic!("expected a single federated SQL query");
        };

        assert!(final_query.ends_with("/* rewritten by sql_query_rewriter */"));
        assert_eq!(rewrite_calls.load(Ordering::SeqCst), 1);

        Ok(())
    }

    // --- EXISTS / NOT EXISTS federation tests ---

    fn make_table_with_schema(
        name: &str,
        schema: SchemaRef,
        executor: &TestExecutor,
    ) -> Arc<dyn TableProvider> {
        let table_ref = RemoteTableRef::try_from(name.to_string()).unwrap();
        let table = Arc::new(RemoteTable::new(table_ref, schema));
        let provider = Arc::new(SQLFederationProvider::new(Arc::new(executor.clone())));
        let table_source = Arc::new(SQLTableSource { provider, table });
        Arc::new(FederatedTableProviderAdaptor::new(table_source))
    }

    fn orders_schema() -> SchemaRef {
        Arc::new(Schema::new(vec![
            Field::new("o_orderkey", DataType::Int64, false),
            Field::new("o_custkey", DataType::Int64, false),
            Field::new("o_orderstatus", DataType::Utf8, false),
            Field::new("o_orderdate", DataType::Date32, true),
        ]))
    }

    fn lineitem_schema() -> SchemaRef {
        Arc::new(Schema::new(vec![
            Field::new("l_orderkey", DataType::Int64, false),
            Field::new("l_suppkey", DataType::Int64, false),
            Field::new("l_commitdate", DataType::Date32, true),
            Field::new("l_receiptdate", DataType::Date32, true),
        ]))
    }

    fn supplier_schema() -> SchemaRef {
        Arc::new(Schema::new(vec![
            Field::new("s_suppkey", DataType::Int64, false),
            Field::new("s_name", DataType::Utf8, false),
            Field::new("s_nationkey", DataType::Int64, false),
        ]))
    }

    /// Creates a session state with a fixed `target_partitions` count so that
    /// snapshot tests produce deterministic physical plans regardless of the
    /// number of CPU cores on the host.
    fn deterministic_session_state() -> SessionState {
        let rules = crate::default_analyzer_rules();
        SessionStateBuilder::new()
            .with_config(SessionConfig::default().with_target_partitions(4))
            .with_analyzer_rules(rules)
            .with_query_planner(Arc::new(FederatedQueryPlanner::new()))
            .with_default_features()
            .build()
    }

    /// Runs `EXPLAIN <query>`, collects the output, and returns a formatted
    /// string containing both logical and physical plans.
    async fn explain_query(ctx: &SessionContext, query: &str) -> String {
        let explain_sql = format!("EXPLAIN {query}");
        let batches = ctx
            .sql(&explain_sql)
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();
        let formatted = datafusion::arrow::util::pretty::pretty_format_batches(&batches).unwrap();
        formatted.to_string()
    }

    /// The statements a plan reaches the remote engine as, one per
    /// `VirtualExecutionPlan`.
    async fn pushed_statements(
        ctx: &SessionContext,
        query: &str,
    ) -> Result<Vec<String>, DataFusionError> {
        let physical_plan = ctx.sql(query).await?.create_physical_plan().await?;
        let mut statements = Vec::new();
        physical_plan.apply(|node| {
            if node.name() == "sql_federation_exec" {
                let virtual_plan = node
                    .downcast_ref::<VirtualExecutionPlan>()
                    .expect("sql_federation_exec is a VirtualExecutionPlan");
                statements.push(virtual_plan.final_sql()?);
            }
            Ok(TreeNodeRecursion::Continue)
        })?;
        Ok(statements)
    }

    /// A correlated subquery whose *outer* relation scans nothing must still federate
    /// as one statement.
    ///
    /// The provider map is keyed off the relations that scan something, so the
    /// `UNION ALL` of literal selects this correlates against is absent from it by
    /// construction. Reading that absence as a second engine refuses the whole
    /// candidate — the verdict propagates through every enclosing node, so nothing is
    /// federated at any level and a statement whose only tables are one engine's
    /// degrades to one scan per table reference, each of them re-executed for every
    /// place the plan mentions it.
    ///
    /// The control below is the same statement correlated against a scanning
    /// relation, which federates whole either way. The pair is what distinguishes
    /// this fix from "correlated subqueries do not federate".
    #[tokio::test]
    async fn a_correlation_against_a_scanless_relation_federates_as_one_statement(
    ) -> Result<(), DataFusionError> {
        let executor = TestExecutor {
            compute_context: "ctx".into(),
            cannot_federate: None,
        };
        let ctx = SessionContext::new_with_state(crate::default_session_state());
        ctx.register_table(
            "lineitem",
            make_table_with_schema("lineitem", lineitem_schema(), &executor),
        )?;

        let statements = pushed_statements(
            &ctx,
            "WITH keys AS (SELECT 1 AS k UNION ALL SELECT 2 AS k) \
             SELECT keys.k, \
                    (SELECT count(*) FROM lineitem WHERE l_orderkey = keys.k) AS n \
             FROM keys",
        )
        .await?;

        assert_eq!(
            statements.len(),
            1,
            "the correlation is bound by a relation the statement itself emits, so the \
             whole plan has to reach the engine as one statement; got {}: {statements:#?}",
            statements.len()
        );
        // Non-vacuity: one statement that pushed only the correlated inner query
        // would also be one statement, and would still be executed once per outer
        // row with `keys.k` unbound. The outer scanless relation has to be *in* the
        // statement, and the correlation bound against it.
        let pushed = statements[0].to_lowercase();
        assert!(
            pushed.contains("union all") && pushed.contains("keys"),
            "the statement has to carry the outer scanless relation, or the \
             correlation is unbound and the inner query runs per outer row: {}",
            statements[0]
        );
        assert!(
            pushed.contains("count(") && pushed.contains("l_orderkey"),
            "the statement has to carry the correlated aggregate, not just a bare \
             scan: {}",
            statements[0]
        );

        Ok(())
    }

    /// Control for the test above: correlating against a relation that *scans* is
    /// unaffected, so a regression there is told apart from a regression in the
    /// scanless case.
    #[tokio::test]
    async fn a_correlation_against_a_scanning_relation_still_federates_as_one_statement(
    ) -> Result<(), DataFusionError> {
        let executor = TestExecutor {
            compute_context: "ctx".into(),
            cannot_federate: None,
        };
        let ctx = SessionContext::new_with_state(crate::default_session_state());
        ctx.register_table(
            "orders",
            make_table_with_schema("orders", orders_schema(), &executor),
        )?;
        ctx.register_table(
            "lineitem",
            make_table_with_schema("lineitem", lineitem_schema(), &executor),
        )?;

        let statements = pushed_statements(
            &ctx,
            "SELECT o_orderkey, \
                    (SELECT count(*) FROM lineitem WHERE l_orderkey = o_orderkey) AS n \
             FROM orders",
        )
        .await?;

        assert_eq!(
            statements.len(),
            1,
            "got {}: {statements:#?}",
            statements.len()
        );

        Ok(())
    }

    /// Same-provider EXISTS: both tables from the same compute context.
    /// The entire plan should be federated as a single unit so the backend
    /// can decorrelate EXISTS into a semi-join.
    #[tokio::test]
    async fn same_provider_exists_federated_as_single_unit() {
        let executor_a = TestExecutor {
            compute_context: "ctx_a".into(),
            cannot_federate: None,
        };

        let state = crate::default_session_state();
        let ctx = SessionContext::new_with_state(state);

        ctx.register_table(
            "orders",
            make_table_with_schema("orders", orders_schema(), &executor_a),
        )
        .unwrap();
        ctx.register_table(
            "lineitem",
            make_table_with_schema("lineitem", lineitem_schema(), &executor_a),
        )
        .unwrap();

        insta::assert_snapshot!(
            "same_provider_exists",
            explain_query(
                &ctx,
                "SELECT o_orderkey FROM orders WHERE EXISTS \
                 (SELECT 1 FROM lineitem WHERE l_orderkey = o_orderkey)",
            )
            .await
        );
    }

    /// Same-provider NOT EXISTS: mirrors TPC-H Q21 structure.
    /// Must be federated as one unit so the backend can decorrelate to anti-join.
    #[tokio::test]
    async fn same_provider_not_exists_federated_as_single_unit() {
        let executor_a = TestExecutor {
            compute_context: "ctx_a".into(),
            cannot_federate: None,
        };

        let state = crate::default_session_state();
        let ctx = SessionContext::new_with_state(state);

        ctx.register_table(
            "supplier",
            make_table_with_schema("supplier", supplier_schema(), &executor_a),
        )
        .unwrap();
        ctx.register_table(
            "lineitem",
            make_table_with_schema("lineitem", lineitem_schema(), &executor_a),
        )
        .unwrap();

        insta::assert_snapshot!(
            "same_provider_not_exists",
            explain_query(
                &ctx,
                "SELECT s_name FROM supplier WHERE NOT EXISTS \
                 (SELECT 1 FROM lineitem WHERE l_suppkey = s_suppkey \
                  AND l_receiptdate > l_commitdate)",
            )
            .await
        );
    }

    /// Cross-provider EXISTS: outer table on provider A, subquery table on provider B.
    /// Each side must be independently federated (multiple Federated nodes).
    #[tokio::test]
    async fn cross_provider_exists_separately_federated() {
        let executor_a = TestExecutor {
            compute_context: "ctx_a".into(),
            cannot_federate: None,
        };
        let executor_b = TestExecutor {
            compute_context: "ctx_b".into(),
            cannot_federate: None,
        };

        let state = deterministic_session_state();
        let ctx = SessionContext::new_with_state(state);

        ctx.register_table(
            "orders",
            make_table_with_schema("orders", orders_schema(), &executor_a),
        )
        .unwrap();
        ctx.register_table(
            "lineitem",
            make_table_with_schema("lineitem", lineitem_schema(), &executor_b),
        )
        .unwrap();

        insta::assert_snapshot!(
            "cross_provider_exists",
            explain_query(
                &ctx,
                "SELECT o_orderkey FROM orders WHERE EXISTS \
                 (SELECT 1 FROM lineitem WHERE l_orderkey = o_orderkey)",
            )
            .await
        );
    }

    /// Cross-provider NOT EXISTS: outer table on provider A, subquery table on provider B.
    #[tokio::test]
    async fn cross_provider_not_exists_separately_federated() {
        let executor_a = TestExecutor {
            compute_context: "ctx_a".into(),
            cannot_federate: None,
        };
        let executor_b = TestExecutor {
            compute_context: "ctx_b".into(),
            cannot_federate: None,
        };

        let state = deterministic_session_state();
        let ctx = SessionContext::new_with_state(state);

        ctx.register_table(
            "orders",
            make_table_with_schema("orders", orders_schema(), &executor_a),
        )
        .unwrap();
        ctx.register_table(
            "lineitem",
            make_table_with_schema("lineitem", lineitem_schema(), &executor_b),
        )
        .unwrap();

        insta::assert_snapshot!(
            "cross_provider_not_exists",
            explain_query(
                &ctx,
                "SELECT o_orderkey FROM orders WHERE NOT EXISTS \
                 (SELECT 1 FROM lineitem WHERE l_orderkey = o_orderkey)",
            )
            .await
        );
    }

    /// TPC-H Q21 pattern: same-provider JOIN + NOT EXISTS + EXISTS.
    /// All tables on the same provider. The entire plan must be federated
    /// as a single unit so the backend handles decorrelation.
    #[tokio::test]
    async fn same_provider_join_with_not_exists_federated_as_single_unit() {
        let executor_a = TestExecutor {
            compute_context: "ctx_a".into(),
            cannot_federate: None,
        };

        let state = crate::default_session_state();
        let ctx = SessionContext::new_with_state(state);

        ctx.register_table(
            "supplier",
            make_table_with_schema("supplier", supplier_schema(), &executor_a),
        )
        .unwrap();
        ctx.register_table(
            "lineitem",
            make_table_with_schema("lineitem", lineitem_schema(), &executor_a),
        )
        .unwrap();
        ctx.register_table(
            "orders",
            make_table_with_schema("orders", orders_schema(), &executor_a),
        )
        .unwrap();

        insta::assert_snapshot!(
            "same_provider_join_not_exists",
            explain_query(
                &ctx,
                "SELECT s_name \
                 FROM supplier \
                 JOIN lineitem ON s_suppkey = l_suppkey \
                 JOIN orders ON o_orderkey = l_orderkey \
                 WHERE NOT EXISTS ( \
                     SELECT 1 FROM lineitem AS l2 \
                     WHERE l2.l_orderkey = lineitem.l_orderkey \
                     AND l2.l_suppkey <> lineitem.l_suppkey \
                 )",
            )
            .await
        );
    }

    /// Mixed providers: JOIN across providers + EXISTS subquery on a different provider.
    /// supplier(ctx_a) JOIN lineitem(ctx_b) WHERE EXISTS on orders(ctx_a).
    #[tokio::test]
    async fn mixed_provider_join_with_exists() {
        let executor_a = TestExecutor {
            compute_context: "ctx_a".into(),
            cannot_federate: None,
        };
        let executor_b = TestExecutor {
            compute_context: "ctx_b".into(),
            cannot_federate: None,
        };

        let state = deterministic_session_state();
        let ctx = SessionContext::new_with_state(state);

        ctx.register_table(
            "supplier",
            make_table_with_schema("supplier", supplier_schema(), &executor_a),
        )
        .unwrap();
        ctx.register_table(
            "lineitem",
            make_table_with_schema("lineitem", lineitem_schema(), &executor_b),
        )
        .unwrap();
        ctx.register_table(
            "orders",
            make_table_with_schema("orders", orders_schema(), &executor_a),
        )
        .unwrap();

        insta::assert_snapshot!(
            "mixed_provider_join_exists",
            explain_query(
                &ctx,
                "SELECT s_name \
                 FROM supplier \
                 JOIN lineitem ON l_suppkey = s_suppkey \
                 WHERE EXISTS ( \
                     SELECT 1 FROM orders \
                     WHERE o_custkey = s_suppkey \
                 )",
            )
            .await
        );
    }

    /// Same-provider NOT EXISTS with aliased outer table.
    /// The outer query uses `lineitem l1` (alias). The NOT EXISTS subquery
    /// references the alias: `l1.l_orderkey`. All tables are same provider.
    #[tokio::test]
    async fn same_provider_aliased_table_not_exists() {
        let executor_a = TestExecutor {
            compute_context: "ctx_a".into(),
            cannot_federate: None,
        };

        let state = crate::default_session_state();
        let ctx = SessionContext::new_with_state(state);

        ctx.register_table(
            "supplier",
            make_table_with_schema("supplier", supplier_schema(), &executor_a),
        )
        .unwrap();
        ctx.register_table(
            "lineitem",
            make_table_with_schema("lineitem", lineitem_schema(), &executor_a),
        )
        .unwrap();
        ctx.register_table(
            "orders",
            make_table_with_schema("orders", orders_schema(), &executor_a),
        )
        .unwrap();

        // TPC-H Q21 pattern: aliased lineitem l1, NOT EXISTS references l1.*
        insta::assert_snapshot!(
            "same_provider_aliased_not_exists",
            explain_query(
                &ctx,
                "SELECT s_name, count(*) AS numwait \
                 FROM supplier, lineitem l1, orders \
                 WHERE s_suppkey = l1.l_suppkey \
                   AND l1.l_orderkey = o_orderkey \
                   AND l1.l_receiptdate > l1.l_commitdate \
                   AND NOT EXISTS ( \
                       SELECT 1 FROM lineitem l2 \
                       WHERE l2.l_orderkey = l1.l_orderkey \
                         AND l2.l_suppkey <> l1.l_suppkey \
                   ) \
                 GROUP BY s_name \
                 ORDER BY numwait DESC, s_name",
            )
            .await
        );
    }

    /// When `can_execute_plan` returns `false` for a `Filter → TableScan` plan at a
    /// non-root level, the federation analyzer must still federate the `TableScan`
    /// child and leave the `Filter` above it for local execution.
    ///
    /// Before the fix the `(false, Some(_))` match arm caught `Some(Unable)` and
    /// returned early without trying children, so nothing got federated at all.
    #[tokio::test]
    async fn can_execute_plan_non_root_unable_federates_child_table_scan(
    ) -> Result<(), DataFusionError> {
        // Block federation of any plan node that is a Filter — simulates a
        // denied UDF in the WHERE clause.
        let executor = TestExecutor {
            compute_context: "ctx".into(),
            cannot_federate: Some(Arc::new(|plan| matches!(plan, LogicalPlan::Filter(_)))),
        };

        let table = get_test_table_provider("t".into(), executor);
        let ctx = SessionContext::new_with_state(crate::default_session_state());
        ctx.register_table("t", table).unwrap();

        let df = ctx.sql("SELECT * FROM t WHERE a > 5").await?;
        let physical_plan = df.create_physical_plan().await?;

        let mut has_filter_exec = false;
        let mut federation_sqls: Vec<String> = Vec::new();

        physical_plan.apply(|node| {
            if node.name() == "FilterExec" {
                has_filter_exec = true;
            }
            if node.name() == "sql_federation_exec" {
                let vp = node.downcast_ref::<VirtualExecutionPlan>().unwrap();
                federation_sqls.push(vp.final_sql()?);
            }
            Ok(TreeNodeRecursion::Continue)
        })?;

        assert!(
            has_filter_exec,
            "FilterExec must be present for the denied filter"
        );
        assert!(
            !federation_sqls.is_empty(),
            "VirtualExecutionPlan must be present — TableScan should still be federated"
        );
        for sql in &federation_sqls {
            assert!(
                !sql.to_lowercase().contains("where"),
                "Federated SQL must not contain the denied filter predicate; got: {sql}"
            );
        }

        Ok(())
    }

    /// A `DISTINCT ON ... ORDER BY` the executor will not run stays local above
    /// the federated scan, with its sort keys.
    #[tokio::test]
    async fn a_distinct_on_with_an_order_by_kept_local_keeps_its_sort(
    ) -> Result<(), DataFusionError> {
        let executor = TestExecutor {
            compute_context: "ctx".into(),
            cannot_federate: Some(Arc::new(|plan| matches!(plan, LogicalPlan::Distinct(_)))),
        };
        let ctx = SessionContext::new_with_state(crate::default_session_state());
        ctx.register_table("t", get_test_table_provider("t".into(), executor))?;

        let plan = ctx
            .sql("SELECT DISTINCT ON (a) a, b FROM t ORDER BY a, b DESC")
            .await?
            .into_optimized_plan()?;

        // The optimizer turns the `DISTINCT ON` into `first_value` calls, which
        // keep its `ORDER BY`.
        let shown = plan.display_indent().to_string();
        assert!(
            shown.contains("first_value(t.b) ORDER BY [t.a ASC NULLS LAST, t.b DESC NULLS FIRST]"),
            "{shown}"
        );
        Ok(())
    }

    /// A function the executor reports it cannot run must stay in the local plan:
    /// the SQL sent to the source carries only the scan, and the function is
    /// evaluated by DataFusion above it.
    #[tokio::test]
    async fn can_execute_plan_keeps_an_unsupported_function_local() -> Result<(), DataFusionError> {
        let executor = TestExecutor {
            compute_context: "ctx".into(),
            cannot_federate: Some(Arc::new(|plan| {
                plan.expressions().iter().any(|expr| {
                    expr.exists(|e| Ok(matches!(e, Expr::ScalarFunction(f) if f.name() == "upper")))
                        .unwrap_or(false)
                })
            })),
        };

        let ctx = SessionContext::new_with_state(crate::default_session_state());
        ctx.register_table("t", get_test_table_provider("t".into(), executor))?;

        let physical_plan = ctx
            .sql("SELECT upper(b) FROM t")
            .await?
            .create_physical_plan()
            .await?;

        let mut federation_sqls: Vec<String> = Vec::new();
        physical_plan.apply(|node| {
            if let Some(vp) = node.downcast_ref::<VirtualExecutionPlan>() {
                federation_sqls.push(vp.final_sql()?);
            }
            Ok(TreeNodeRecursion::Continue)
        })?;

        assert_eq!(
            federation_sqls.len(),
            1,
            "the scan must still be federated: {federation_sqls:?}"
        );
        for sql in &federation_sqls {
            assert!(
                !sql.to_lowercase().contains("upper"),
                "the unsupported function must not be pushed to the source; got: {sql}"
            );
        }
        let display = datafusion::physical_plan::displayable(physical_plan.as_ref())
            .indent(true)
            .to_string();
        assert!(
            display.contains("ProjectionExec") && display.contains("upper"),
            "the function must be evaluated locally:\n{display}"
        );

        Ok(())
    }

    /// Regression test for spiceai/spiceai#16081: a grouping-set aggregate federated
    /// beneath a node that stays local must not ask the source for DataFusion's
    /// internal grouping id, which no SQL statement can name.
    #[tokio::test]
    async fn a_grouping_set_aggregate_below_a_local_node_does_not_send_its_grouping_id(
    ) -> Result<(), DataFusionError> {
        let executor = TestExecutor {
            compute_context: "ctx".into(),
            cannot_federate: Some(Arc::new(|plan| {
                plan.expressions().iter().any(|expr| {
                    expr.exists(|e| Ok(matches!(e, Expr::ScalarFunction(f) if f.name() == "upper")))
                        .unwrap_or(false)
                })
            })),
        };

        let ctx = SessionContext::new_with_state(crate::default_session_state());
        ctx.register_table("t", get_test_table_provider("t".into(), executor))?;

        // The second query reaches the aggregate through the HAVING filter, which
        // passes the grouping id through from the aggregate below it.
        for (query, expected) in [
            (
                "SELECT upper(b) AS u, grouping(b) AS g, count(a) AS n FROM t GROUP BY ROLLUP(b)",
                "SELECT t.b, grouping(t.b), count(t.a) FROM t GROUP BY ROLLUP (t.b)",
            ),
            (
                "SELECT upper(b) AS u, count(a) AS n FROM t GROUP BY ROLLUP(b) HAVING count(a) > 1",
                "SELECT t.b, count(t.a) FROM t GROUP BY ROLLUP (t.b) HAVING (count(t.a) > 1)",
            ),
        ] {
            let physical_plan = ctx.sql(query).await?.create_physical_plan().await?;

            let mut federation_sqls: Vec<String> = Vec::new();
            physical_plan.apply(|node| {
                if let Some(vp) = node.downcast_ref::<VirtualExecutionPlan>() {
                    federation_sqls.push(vp.final_sql()?);
                }
                Ok(TreeNodeRecursion::Continue)
            })?;

            assert_eq!(
                federation_sqls,
                vec![expected.to_string()],
                "the aggregate is federated and the projection above it stays local: {query}"
            );
            let display = datafusion::physical_plan::displayable(physical_plan.as_ref())
                .indent(true)
                .to_string();
            assert!(
                display.contains("ProjectionExec") && display.contains("upper"),
                "the projection must be evaluated locally for {query}:\n{display}"
            );
        }

        Ok(())
    }

    /// A dialect without recursive-CTE rendering keeps recursion local and
    /// executes only the supported scan remotely.
    #[tokio::test]
    async fn a_recursive_cte_requires_a_dialect_that_can_render_it() -> Result<()> {
        let executor = TestExecutor {
            compute_context: "ctx".into(),
            cannot_federate: None,
        };
        let ctx = SessionContext::new_with_state(crate::default_session_state());
        ctx.register_table("t", get_test_table_provider("t".into(), executor))?;
        let query = "WITH RECURSIVE g AS ( \
                       SELECT 1 AS n UNION ALL SELECT n + 1 AS n FROM g WHERE n < 3 \
                     ) SELECT t.a FROM t JOIN g ON t.a = g.n";
        let frame = ctx.sql(query).await?;
        // Work-table scans must also be safe for the final-SQL analyzer walk.
        gather_analyzers(frame.logical_plan())?;
        let plan = frame.into_optimized_plan()?;
        assert!(
            !matches!(&plan, LogicalPlan::Extension(ext) if ext.node.name() == "Federated"),
            "unsupported recursion must stay local: {}",
            plan.display_indent()
        );
        assert!(plan.exists(|node| Ok(matches!(node, LogicalPlan::RecursiveQuery(_))))?);

        let physical = ctx.sql(query).await?.create_physical_plan().await?;
        let mut statements = vec![];
        physical.apply(|node| {
            if let Some(vp) = node.downcast_ref::<VirtualExecutionPlan>() {
                statements.push(vp.final_sql()?);
            }
            Ok(TreeNodeRecursion::Continue)
        })?;
        assert_eq!(
            statements.len(),
            1,
            "the supported table scan must still federate"
        );
        assert!(!statements[0].contains("RECURSIVE"));
        Ok(())
    }

    #[tokio::test]
    async fn recursive_fallback_keeps_the_work_table_local() -> Result<()> {
        let executor = TestExecutor {
            compute_context: "ctx".into(),
            cannot_federate: None,
        };
        let ctx = SessionContext::new_with_state(crate::default_session_state());
        ctx.register_table("t", get_test_table_provider("t".into(), executor))?;
        let query = "WITH RECURSIVE g AS ( \
                       SELECT 1 AS n UNION ALL \
                       SELECT g.n + 1 AS n FROM g JOIN t ON t.a = g.n WHERE g.n < 3 \
                     ) SELECT n FROM g";
        let physical = ctx.sql(query).await?.create_physical_plan().await?;
        let mut has_work_table = false;
        let mut statements = vec![];
        physical.apply(|node| {
            has_work_table |= node.name() == "WorkTableExec";
            if let Some(vp) = node.downcast_ref::<VirtualExecutionPlan>() {
                statements.push(vp.final_sql()?);
            }
            Ok(TreeNodeRecursion::Continue)
        })?;
        assert_eq!(statements, ["SELECT t.a, t.b, t.c FROM t"]);
        assert!(
            has_work_table,
            "the recursive work table must execute locally"
        );
        Ok(())
    }

    // ── helpers shared by the filter-pushdown tests ──────────────────────────

    fn make_vp_with_executor(executor: TestExecutor) -> VirtualExecutionPlan {
        use datafusion::arrow::datatypes::{DataType, Field, Schema};
        let schema = Arc::new(Schema::new(vec![Field::new("a", DataType::Int64, false)]));
        let plan = datafusion::logical_expr::LogicalPlan::EmptyRelation(
            datafusion::logical_expr::EmptyRelation {
                produce_one_row: false,
                schema: Arc::new(
                    datafusion::common::DFSchema::try_from((*schema).clone()).unwrap(),
                ),
            },
        );
        VirtualExecutionPlan::new(
            plan,
            Arc::new(executor),
            Statistics::new_unknown(&schema),
            None,
        )
    }

    fn make_child_result(n: usize) -> ChildPushdownResult {
        use datafusion::common::ScalarValue;
        use datafusion::physical_expr::expressions::Literal;
        use datafusion::physical_plan::filter_pushdown::ChildFilterPushdownResult;

        let dummy: Arc<dyn PhysicalExpr> = Arc::new(Literal::new(ScalarValue::Boolean(Some(true))));
        let parent_filters = (0..n)
            .map(|_| ChildFilterPushdownResult {
                filter: Arc::clone(&dummy),
                child_results: vec![PushedDown::Yes],
            })
            .collect();
        ChildPushdownResult {
            parent_filters,
            self_filters: vec![],
        }
    }

    fn run_pushdown(
        vp: &VirtualExecutionPlan,
        n: usize,
    ) -> FilterPushdownPropagation<Arc<dyn ExecutionPlan>> {
        use datafusion::config::ConfigOptions;
        use datafusion::physical_plan::filter_pushdown::FilterPushdownPhase;
        vp.handle_child_pushdown_result(
            FilterPushdownPhase::Post,
            make_child_result(n),
            &ConfigOptions::default(),
        )
        .unwrap()
    }

    // ── per-variant tests ─────────────────────────────────────────────────────

    /// Default executor: all filters unsupported → PushedDown::No, no node update.
    #[test]
    fn virtual_execution_plan_declines_filter_pushdown() {
        let vp = make_vp_with_executor(TestExecutor {
            compute_context: "ctx".into(),
            cannot_federate: None,
        });
        let result = run_pushdown(&vp, 2);

        assert!(
            result.updated_node.is_none(),
            "Unsupported: node must not be updated"
        );
        assert!(
            result.filters.iter().all(|f| matches!(f, PushedDown::No)),
            "Unsupported: every filter must be PushedDown::No; got: {:?}",
            result.filters
        );
    }

    /// Executor that accepts all filters as Exact: FilterExec is removed (PushedDown::Yes)
    /// and filters are stored on the updated node for injection into execute().
    #[test]
    fn virtual_execution_plan_exact_filter_pushdown() {
        #[derive(Clone, Debug)]
        struct ExactExecutor(TestExecutor);

        #[async_trait]
        impl SQLExecutor for ExactExecutor {
            fn name(&self) -> &str {
                self.0.name()
            }
            fn compute_context(&self) -> Option<String> {
                self.0.compute_context()
            }
            fn dialect(&self) -> Arc<dyn Dialect> {
                self.0.dialect()
            }
            fn supports_filters_pushdown(
                &self,
                filters: &[&dyn PhysicalExpr],
            ) -> Vec<SQLFilterPushDown> {
                vec![SQLFilterPushDown::Exact; filters.len()]
            }
            fn execute(
                &self,
                q: &str,
                s: SchemaRef,
                f: &[Arc<dyn PhysicalExpr>],
            ) -> Result<SendableRecordBatchStream> {
                self.0.execute(q, s, f)
            }
            async fn table_names(&self) -> Result<Vec<String>> {
                self.0.table_names().await
            }
            async fn get_table_schema(&self, t: &str) -> Result<SchemaRef> {
                self.0.get_table_schema(t).await
            }
        }

        let vp = make_vp_with_executor(TestExecutor {
            compute_context: "ctx".into(),
            cannot_federate: None,
        });
        // Re-wrap with ExactExecutor
        let vp2 = VirtualExecutionPlan {
            executor: Arc::new(ExactExecutor(TestExecutor {
                compute_context: "ctx".into(),
                cannot_federate: None,
            })),
            ..vp
        };
        let result = run_pushdown(&vp2, 2);

        assert!(
            result.updated_node.is_some(),
            "Exact: node must be updated with accepted filters"
        );
        assert!(
            result.filters.iter().all(|f| matches!(f, PushedDown::Yes)),
            "Exact: every filter must be PushedDown::Yes (FilterExec removed); got: {:?}",
            result.filters
        );
        // Filters must be stored on the updated node for execute().
        let updated = result.updated_node.unwrap();
        let updated_vp = updated.downcast_ref::<VirtualExecutionPlan>().unwrap();
        assert_eq!(
            updated_vp.filters.len(),
            2,
            "Exact: both filters must be stored on the node"
        );
    }

    /// Executor that accepts all filters as Inexact: FilterExec is kept (PushedDown::No)
    /// but filters are stored on the updated node so execute() can use them as hints.
    #[test]
    fn virtual_execution_plan_inexact_filter_pushdown() {
        #[derive(Clone, Debug)]
        struct InexactExecutor(TestExecutor);

        #[async_trait]
        impl SQLExecutor for InexactExecutor {
            fn name(&self) -> &str {
                self.0.name()
            }
            fn compute_context(&self) -> Option<String> {
                self.0.compute_context()
            }
            fn dialect(&self) -> Arc<dyn Dialect> {
                self.0.dialect()
            }
            fn supports_filters_pushdown(
                &self,
                filters: &[&dyn PhysicalExpr],
            ) -> Vec<SQLFilterPushDown> {
                vec![SQLFilterPushDown::Inexact; filters.len()]
            }
            fn execute(
                &self,
                q: &str,
                s: SchemaRef,
                f: &[Arc<dyn PhysicalExpr>],
            ) -> Result<SendableRecordBatchStream> {
                self.0.execute(q, s, f)
            }
            async fn table_names(&self) -> Result<Vec<String>> {
                self.0.table_names().await
            }
            async fn get_table_schema(&self, t: &str) -> Result<SchemaRef> {
                self.0.get_table_schema(t).await
            }
        }

        let vp = make_vp_with_executor(TestExecutor {
            compute_context: "ctx".into(),
            cannot_federate: None,
        });
        let vp2 = VirtualExecutionPlan {
            executor: Arc::new(InexactExecutor(TestExecutor {
                compute_context: "ctx".into(),
                cannot_federate: None,
            })),
            ..vp
        };
        let result = run_pushdown(&vp2, 2);

        assert!(
            result.updated_node.is_some(),
            "Inexact: node must be updated so filters reach execute()"
        );
        assert!(
            result.filters.iter().all(|f| matches!(f, PushedDown::No)),
            "Inexact: FilterExec must stay (PushedDown::No); got: {:?}",
            result.filters
        );
        let updated = result.updated_node.unwrap();
        let updated_vp = updated.downcast_ref::<VirtualExecutionPlan>().unwrap();
        assert_eq!(
            updated_vp.filters.len(),
            2,
            "Inexact: both filters must be stored on the node for execute()"
        );
    }

    /// A source that refuses any plan with a `LIKE`, as Spice's `SQLite` does.
    fn executor_refusing_like() -> TestExecutor {
        let refuses_like: Arc<dyn Fn(&LogicalPlan) -> bool + Send + Sync> = Arc::new(|plan| {
            plan.expressions().iter().any(|e| {
                e.exists(|e| Ok(matches!(e, Expr::Like(_))))
                    .unwrap_or(false)
            })
        });
        TestExecutor {
            compute_context: "a".into(),
            cannot_federate: Some(refuses_like),
        }
    }

    /// `SELECT t2.a FROM t1 JOIN t2 ON t1.a = t2.a WHERE t1.b LIKE '%x' AND <predicate>`,
    /// with the `LIKE` already below the join, where filter pushdown leaves it, so only
    /// part of the join federates. Analyzed with no pre-federation pushdown, so the
    /// analyzer sees that shape.
    fn analyze_partly_federated(
        executor: &TestExecutor,
        predicate: impl FnOnce(&dyn Fn(&str) -> Arc<dyn TableSource>) -> Result<Expr>,
    ) -> Result<LogicalPlan> {
        use datafusion::datasource::provider_as_source;
        use datafusion::logical_expr::expr_fn::col;
        use datafusion::logical_expr::JoinType;

        let source =
            |name: &str| provider_as_source(get_test_table_provider(name.into(), executor.clone()));
        let plan = LogicalPlanBuilder::scan("t1", source("t1"), None)?
            .filter(col("t1.b").like(lit("%x")))?
            .join(
                LogicalPlanBuilder::scan("t2", source("t2"), None)?.build()?,
                JoinType::Inner,
                (vec!["t1.a"], vec!["t2.a"]),
                None,
            )?
            .filter(predicate(&source)?)?
            .project(vec![col("t2.a")])?
            .build()?;
        FederationAnalyzerRule::new()
            .with_optimizer(Optimizer::with_rules(vec![]))
            .analyze(plan, &ConfigOptions::default())
    }

    /// Every outer reference inside a federated statement, and every table a
    /// federated statement scans (sorted).
    fn federated_outer_refs_and_tables(plan: &LogicalPlan) -> Result<(Vec<String>, Vec<String>)> {
        let mut outer_refs = vec![];
        let mut tables = vec![];
        plan.apply_with_subqueries(|node| {
            let LogicalPlan::Extension(Extension { node }) = node else {
                return Ok(TreeNodeRecursion::Continue);
            };
            let Some(federated) = node.as_any().downcast_ref::<FederatedPlanNode>() else {
                return Ok(TreeNodeRecursion::Continue);
            };
            federated.plan().apply_with_subqueries(|inner| {
                if let LogicalPlan::TableScan(scan) = inner {
                    tables.push(scan.table_name.table().to_string());
                }
                for expr in inner.expressions() {
                    expr.apply(|e| {
                        if let Expr::OuterReferenceColumn(_, column) = e {
                            outer_refs.push(column.flat_name());
                        }
                        Ok(TreeNodeRecursion::Continue)
                    })?;
                }
                Ok(TreeNodeRecursion::Continue)
            })?;
            Ok(TreeNodeRecursion::Jump)
        })?;
        tables.sort();
        Ok((outer_refs, tables))
    }

    /// A correlated scalar subquery whose enclosing query is only partly federated
    /// is analyzed on its own. Its outer reference names a relation the statement it
    /// would be federated as does not scan, so federating it whole emits that
    /// reference unbound and hides the aggregate `DataFusion` requires above a
    /// correlated scalar subquery: the plan fails with "Correlated scalar subquery
    /// must be aggregated to return at most one row". TPC-H Q2 reaches this shape on
    /// a source that runs every table but refuses the outer query's `LIKE`.
    ///
    /// The correlation has to stay with the enclosing query, which binds it; every
    /// scan, the subquery's included, still federates.
    #[tokio::test]
    async fn a_correlated_subquery_federated_alone_keeps_its_correlation_local(
    ) -> Result<(), DataFusionError> {
        use datafusion::functions_aggregate::expr_fn::min;
        use datafusion::logical_expr::expr_fn::{col, out_ref_col, scalar_subquery};
        use datafusion::logical_expr::InvariantLevel;

        // ... AND t2.a = (SELECT min(t3.a) FROM t3 WHERE t3.b = t1.b)
        let analyzed = analyze_partly_federated(&executor_refusing_like(), |source| {
            let correlated = LogicalPlanBuilder::scan("t3", source("t3"), None)?
                .filter(col("t3.b").eq(out_ref_col(DataType::Utf8, "t1.b")))?
                .aggregate(Vec::<Expr>::new(), vec![min(col("t3.a"))])?
                .build()?;
            Ok(col("t2.a").eq(scalar_subquery(Arc::new(correlated))))
        })?;

        analyzed.check_invariants(InvariantLevel::Executable)?;
        let (outer_refs, tables) = federated_outer_refs_and_tables(&analyzed)?;
        assert_eq!(
            outer_refs,
            Vec::<String>::new(),
            "no federated statement may carry a correlation it does not bind; plan:\n{analyzed}"
        );
        assert_eq!(
            tables,
            vec!["t1", "t2", "t3"],
            "every scan still federates; only the refused LIKE and the correlation stay local; \
             plan:\n{analyzed}"
        );

        Ok(())
    }

    /// The same partial federation with a correlated `IN` and a correlated `EXISTS`.
    /// Neither has the scalar subquery's one-row check to fail on, so federating the
    /// subquery whole planned without complaint: the correlation was hidden inside the
    /// federated statement, where decorrelation cannot see it and the remote engine
    /// cannot bind it.
    #[tokio::test]
    async fn correlated_in_and_exists_subqueries_federated_alone_keep_their_correlation_local(
    ) -> Result<(), DataFusionError> {
        use datafusion::logical_expr::expr_fn::{col, exists, in_subquery, out_ref_col};
        use datafusion::logical_expr::InvariantLevel;

        // ... AND t2.a IN (SELECT t3.a FROM t3 WHERE t3.b = t1.b)
        let in_correlated = |source: &dyn Fn(&str) -> Arc<dyn TableSource>| -> Result<Expr> {
            let correlated = LogicalPlanBuilder::scan("t3", source("t3"), None)?
                .filter(col("t3.b").eq(out_ref_col(DataType::Utf8, "t1.b")))?
                .project(vec![col("t3.a")])?
                .build()?;
            Ok(in_subquery(col("t2.a"), Arc::new(correlated)))
        };
        // ... AND EXISTS (SELECT t3.a FROM t3 WHERE t3.b = t1.b)
        let exists_correlated = |source: &dyn Fn(&str) -> Arc<dyn TableSource>| -> Result<Expr> {
            let correlated = LogicalPlanBuilder::scan("t3", source("t3"), None)?
                .filter(col("t3.b").eq(out_ref_col(DataType::Utf8, "t1.b")))?
                .project(vec![col("t3.a")])?
                .build()?;
            Ok(exists(Arc::new(correlated)))
        };

        let executor = executor_refusing_like();
        for (form, analyzed) in [
            ("IN", analyze_partly_federated(&executor, in_correlated)?),
            (
                "EXISTS",
                analyze_partly_federated(&executor, exists_correlated)?,
            ),
        ] {
            analyzed.check_invariants(InvariantLevel::Executable)?;
            let (outer_refs, tables) = federated_outer_refs_and_tables(&analyzed)?;
            assert_eq!(
                outer_refs,
                Vec::<String>::new(),
                "{form}: no federated statement may carry a correlation it does not bind; \
                 plan:\n{analyzed}"
            );
            assert_eq!(
                tables,
                vec!["t1", "t2", "t3"],
                "{form}: every scan still federates; plan:\n{analyzed}"
            );
        }

        Ok(())
    }

    /// Each federated statement's scanned tables (sorted), in plan order.
    fn federated_statement_tables(plan: &LogicalPlan) -> Result<Vec<Vec<String>>> {
        let mut statements = vec![];
        plan.apply_with_subqueries(|node| {
            let LogicalPlan::Extension(Extension { node }) = node else {
                return Ok(TreeNodeRecursion::Continue);
            };
            let Some(federated) = node.as_any().downcast_ref::<FederatedPlanNode>() else {
                return Ok(TreeNodeRecursion::Continue);
            };
            let mut tables = vec![];
            federated.plan().apply_with_subqueries(|inner| {
                if let LogicalPlan::TableScan(scan) = inner {
                    tables.push(scan.table_name.table().to_string());
                }
                Ok(TreeNodeRecursion::Continue)
            })?;
            tables.sort();
            statements.push(tables);
            Ok(TreeNodeRecursion::Jump)
        })?;
        Ok(statements)
    }

    /// A subquery federated on its own may nest correlated subqueries of its own:
    /// `t2.a IN (SELECT t3.a FROM t3 WHERE EXISTS (SELECT t4.a FROM t4 WHERE
    /// t4.b = t3.b AND EXISTS (SELECT t5.a FROM t5 WHERE t5.b = <innermost>)))`.
    /// With `t4.b` the innermost reference binds to `t4`, which the middle query
    /// defines, so every correlation is bound inside the `IN` subquery and it
    /// federates as one statement. With `t1.b` it binds outside the `IN` subquery,
    /// so that correlation stays local.
    #[tokio::test]
    async fn a_subquery_federated_alone_binds_its_nested_correlations_to_their_own_query_blocks(
    ) -> Result<(), DataFusionError> {
        use datafusion::logical_expr::expr_fn::{col, exists, in_subquery, out_ref_col};
        use datafusion::logical_expr::InvariantLevel;

        let nested = |innermost_reference: &'static str| {
            move |source: &dyn Fn(&str) -> Arc<dyn TableSource>| -> Result<Expr> {
                let innermost = LogicalPlanBuilder::scan("t5", source("t5"), None)?
                    .filter(col("t5.b").eq(out_ref_col(DataType::Utf8, innermost_reference)))?
                    .project(vec![col("t5.a")])?
                    .build()?;
                let middle = LogicalPlanBuilder::scan("t4", source("t4"), None)?
                    .filter(
                        col("t4.b")
                            .eq(out_ref_col(DataType::Utf8, "t3.b"))
                            .and(exists(Arc::new(innermost))),
                    )?
                    .project(vec![col("t4.a")])?
                    .build()?;
                let standalone = LogicalPlanBuilder::scan("t3", source("t3"), None)?
                    .filter(exists(Arc::new(middle)))?
                    .project(vec![col("t3.a")])?
                    .build()?;
                Ok(in_subquery(col("t2.a"), Arc::new(standalone)))
            }
        };

        let executor = executor_refusing_like();
        let bound_inside = analyze_partly_federated(&executor, nested("t4.b"))?;
        bound_inside.check_invariants(InvariantLevel::Executable)?;
        assert_eq!(
            federated_statement_tables(&bound_inside)?,
            vec![vec!["t3", "t4", "t5"], vec!["t1"], vec!["t2"]],
            "the IN subquery must federate as one statement; plan:\n{bound_inside}"
        );

        let bound_outside = analyze_partly_federated(&executor, nested("t1.b"))?;
        bound_outside.check_invariants(InvariantLevel::Executable)?;
        let (outer_refs, _) = federated_outer_refs_and_tables(&bound_outside)?;
        assert_eq!(
            outer_refs,
            Vec::<String>::new(),
            "no federated statement may carry a correlation it does not bind; plan:\n{bound_outside}"
        );
        assert_eq!(
            federated_statement_tables(&bound_outside)?,
            vec![vec!["t5"], vec!["t4"], vec!["t3"], vec!["t1"], vec!["t2"]],
            "every scan still federates, each on its own; plan:\n{bound_outside}"
        );

        Ok(())
    }

    /// A local alias binds a correlated reference only if the reference names it:
    /// in `SELECT … FROM schema_a.foo WHERE b LIKE '%x' AND EXISTS (SELECT foo.a FROM
    /// bar AS foo WHERE foo.b = schema_a.foo.b)` the alias `foo` cannot be named
    /// `schema_a.foo`, so the reference is to the enclosing query and the
    /// subquery's correlation stays local.
    #[tokio::test]
    async fn a_bare_alias_does_not_bind_a_schema_qualified_correlated_reference(
    ) -> Result<(), DataFusionError> {
        use datafusion::datasource::provider_as_source;
        use datafusion::logical_expr::expr_fn::{col, exists, out_ref_col};
        use datafusion::logical_expr::InvariantLevel;

        let executor = executor_refusing_like();
        let source =
            |name: &str| provider_as_source(get_test_table_provider(name.into(), executor.clone()));
        let correlated = LogicalPlanBuilder::scan("bar", source("bar"), None)?
            .alias("foo")?
            .filter(col("foo.b").eq(out_ref_col(DataType::Utf8, "schema_a.foo.b")))?
            .project(vec![col("foo.a")])?
            .build()?;
        let plan = LogicalPlanBuilder::scan("schema_a.foo", source("schema_a.foo"), None)?
            .filter(col("schema_a.foo.b").like(lit("%x")))?
            .filter(exists(Arc::new(correlated)))?
            .project(vec![col("schema_a.foo.a")])?
            .build()?;
        let analyzed = FederationAnalyzerRule::new()
            .with_optimizer(Optimizer::with_rules(vec![]))
            .analyze(plan, &ConfigOptions::default())?;

        analyzed.check_invariants(InvariantLevel::Executable)?;
        let (outer_refs, _) = federated_outer_refs_and_tables(&analyzed)?;
        assert_eq!(
            outer_refs,
            Vec::<String>::new(),
            "no federated statement may carry a correlation it does not bind; plan:\n{analyzed}"
        );

        Ok(())
    }

    /// A bare correlated reference binds the qualified relation it names, and the
    /// provider is looked up under that relation's own name: in `t2.a IN (SELECT
    /// foo.a FROM schema_b.foo WHERE EXISTS (SELECT t5.a FROM t5 WHERE t5.b =
    /// foo.b))` the `IN` subquery federates as one statement.
    #[tokio::test]
    async fn a_bare_correlated_reference_to_a_qualified_relation_federates_as_one_statement(
    ) -> Result<(), DataFusionError> {
        use datafusion::logical_expr::expr_fn::{col, exists, in_subquery, out_ref_col};
        use datafusion::logical_expr::InvariantLevel;

        let predicate = |source: &dyn Fn(&str) -> Arc<dyn TableSource>| -> Result<Expr> {
            let innermost = LogicalPlanBuilder::scan("t5", source("t5"), None)?
                .filter(col("t5.b").eq(out_ref_col(DataType::Utf8, "foo.b")))?
                .project(vec![col("t5.a")])?
                .build()?;
            let standalone =
                LogicalPlanBuilder::scan("schema_b.foo", source("schema_b.foo"), None)?
                    .filter(exists(Arc::new(innermost)))?
                    .project(vec![col("schema_b.foo.a")])?
                    .build()?;
            Ok(in_subquery(col("t2.a"), Arc::new(standalone)))
        };

        let analyzed = analyze_partly_federated(&executor_refusing_like(), predicate)?;
        analyzed.check_invariants(InvariantLevel::Executable)?;
        assert_eq!(
            federated_statement_tables(&analyzed)?,
            vec![vec!["foo", "t5"], vec!["t1"], vec!["t2"]],
            "the IN subquery must federate as one statement; plan:\n{analyzed}"
        );

        Ok(())
    }

    // ── empty projection: the `SELECT 1` placeholder ─────────────────────────

    /// Records the SQL and schema it is asked to execute, and answers with
    /// `columns` `Int64` columns over three rows.
    struct PlaceholderExecutor {
        dialect: Arc<dyn Dialect>,
        columns: usize,
        requests: Arc<std::sync::Mutex<Vec<(String, SchemaRef)>>>,
    }

    impl std::fmt::Debug for PlaceholderExecutor {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.debug_struct("PlaceholderExecutor")
                .field("columns", &self.columns)
                .finish_non_exhaustive()
        }
    }

    #[async_trait]
    impl SQLExecutor for PlaceholderExecutor {
        fn name(&self) -> &str {
            "PlaceholderExecutor"
        }
        fn compute_context(&self) -> Option<String> {
            Some("ctx".into())
        }
        fn dialect(&self) -> Arc<dyn Dialect> {
            Arc::clone(&self.dialect)
        }
        fn execute(
            &self,
            query: &str,
            schema: SchemaRef,
            _filters: &[Arc<dyn PhysicalExpr>],
        ) -> Result<SendableRecordBatchStream> {
            self.requests
                .lock()
                .expect("requests lock")
                .push((query.to_string(), Arc::clone(&schema)));
            let answer = Arc::new(Schema::new(
                (0..self.columns)
                    .map(|i| Field::new(format!("c{i}"), DataType::Int64, false))
                    .collect::<Vec<_>>(),
            ));
            let columns = (0..self.columns)
                .map(|_| {
                    Arc::new(datafusion::arrow::array::Int64Array::from(vec![1, 1, 1]))
                        as datafusion::arrow::array::ArrayRef
                })
                .collect();
            let options =
                datafusion::arrow::array::RecordBatchOptions::new().with_row_count(Some(3));
            let batch = datafusion::arrow::array::RecordBatch::try_new_with_options(
                answer, columns, &options,
            )?;
            Ok(Box::pin(
                datafusion::physical_plan::stream::RecordBatchStreamAdapter::new(
                    schema,
                    futures::stream::iter(vec![Ok(batch)]),
                ),
            ))
        }
        async fn table_names(&self) -> Result<Vec<String>> {
            unimplemented!()
        }
        async fn get_table_schema(&self, _table_name: &str) -> Result<SchemaRef> {
            unimplemented!()
        }
    }

    /// A scan of `t` that needs none of its columns, as for `count(*)`.
    fn empty_projection_plan(
        dialect: Arc<dyn Dialect>,
        columns: usize,
    ) -> (
        VirtualExecutionPlan,
        Arc<std::sync::Mutex<Vec<(String, SchemaRef)>>>,
    ) {
        let provider = get_test_table_provider(
            "t".to_string(),
            TestExecutor {
                compute_context: "ctx".into(),
                cannot_federate: None,
            },
        );
        let source = datafusion::datasource::provider_as_source(provider);
        let plan = LogicalPlanBuilder::scan("t", source, Some(vec![]))
            .expect("scan")
            .build()
            .expect("plan");
        let requests = Arc::new(std::sync::Mutex::new(Vec::new()));
        let executor = PlaceholderExecutor {
            dialect,
            columns,
            requests: Arc::clone(&requests),
        };
        let vp = VirtualExecutionPlan::new(
            plan,
            Arc::new(executor),
            Statistics::new_unknown(&Schema::empty()),
            None,
        );
        (vp, requests)
    }

    /// A dialect without an empty select list unparses the scan as `SELECT 1`.
    /// The executor is asked for that placeholder column, and the plan answers
    /// with the row count and no column, as its empty schema declares.
    #[tokio::test]
    async fn empty_projection_asks_for_the_placeholder_and_keeps_the_rows() {
        let (vp, requests) =
            empty_projection_plan(Arc::new(unparser::dialect::DefaultDialect {}), 1);

        let stream = vp
            .execute(0, Arc::new(TaskContext::default()))
            .expect("execute");
        assert_eq!(stream.schema().fields().len(), 0);
        let batches = datafusion::physical_plan::common::collect(stream)
            .await
            .expect("batches");

        let requests = requests.lock().expect("requests lock");
        assert_eq!(requests.len(), 1);
        assert_eq!(requests[0].0, "SELECT 1 FROM t");
        assert_eq!(requests[0].1.fields().len(), 1);
        assert!(batches.iter().all(|batch| batch.num_columns() == 0));
        assert_eq!(batches.iter().map(|b| b.num_rows()).sum::<usize>(), 3);
    }

    /// A dialect with an empty select list returns no column, so the executor is
    /// asked for the plan's own empty schema.
    #[tokio::test]
    async fn empty_projection_keeps_an_empty_select_list_where_the_dialect_has_one() {
        let (vp, requests) =
            empty_projection_plan(Arc::new(unparser::dialect::PostgreSqlDialect {}), 0);

        let stream = vp
            .execute(0, Arc::new(TaskContext::default()))
            .expect("execute");
        let batches = datafusion::physical_plan::common::collect(stream)
            .await
            .expect("batches");

        let requests = requests.lock().expect("requests lock");
        assert_eq!(requests[0].0, r#"SELECT FROM "t""#);
        assert_eq!(requests[0].1.fields().len(), 0);
        assert_eq!(batches.iter().map(|b| b.num_rows()).sum::<usize>(), 3);
    }

    /// Anything but the one placeholder column is an error, not a row count.
    #[tokio::test]
    async fn empty_projection_rejects_an_answer_that_is_not_the_placeholder() {
        let (vp, _requests) =
            empty_projection_plan(Arc::new(unparser::dialect::DefaultDialect {}), 2);

        let stream = vp
            .execute(0, Arc::new(TaskContext::default()))
            .expect("execute");
        let error = datafusion::physical_plan::common::collect(stream)
            .await
            .expect_err("two columns are not the placeholder");

        assert!(
            error
                .to_string()
                .contains("expected the 1 placeholder column"),
            "{error}"
        );
    }

    /// The unparser would write the relation as a `SELECT` that returns one row.
    #[test]
    fn a_plan_with_a_relation_of_no_rows_is_declined() -> Result<()> {
        let provider = SQLFederationProvider::new(Arc::new(SortingExecutor(true)));
        for (one_row, federates) in [(true, true), (false, false)] {
            let plan = LogicalPlanBuilder::empty(one_row)
                .project([lit(1)])?
                .build()?;
            assert_eq!(
                matches!(
                    provider.analyzer(&plan),
                    Some(FederationAnalyzerForLogicalPlan::With(_))
                ),
                federates
            );
        }
        Ok(())
    }

    // ── sort pushdown into the federated scan ────────────────────────────────

    /// An executor that orders rows as `DataFusion` would, or not.
    #[derive(Debug)]
    struct SortingExecutor(bool);

    #[async_trait]
    impl SQLExecutor for SortingExecutor {
        fn name(&self) -> &str {
            "SortingExecutor"
        }

        fn compute_context(&self) -> Option<String> {
            Some("sorting".to_string())
        }

        fn dialect(&self) -> Arc<dyn Dialect> {
            Arc::new(unparser::dialect::DefaultDialect {})
        }

        fn supports_sort_pushdown(&self) -> bool {
            self.0
        }

        /// Runs no plan sorted by `c`, a column it would order differently, and no
        /// limit of 7.
        fn can_execute_plan(&self, plan: &LogicalPlan) -> bool {
            match plan {
                LogicalPlan::Sort(sort) => !sort.expr.iter().any(|key| {
                    key.expr
                        .column_refs()
                        .iter()
                        .any(|column| column.name == "c")
                }),
                LogicalPlan::Limit(limit) => {
                    !matches!(limit.get_fetch_type(), Ok(FetchType::Literal(Some(7))))
                }
                _ => true,
            }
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

    /// `SELECT t.a, t.b, t.c FROM t`, federated to an executor that orders rows
    /// as `DataFusion` would when `sorts` is true.
    fn scan_vp(sorts: bool) -> VirtualExecutionPlan {
        scan_vp_with(Arc::new(SortingExecutor(sorts)))
    }

    /// `SELECT t.a, t.b, t.c FROM t`, federated to `executor`.
    fn scan_vp_with(executor: Arc<dyn SQLExecutor>) -> VirtualExecutionPlan {
        let provider = get_test_table_provider(
            "t".to_string(),
            TestExecutor {
                compute_context: "ctx".into(),
                cannot_federate: None,
            },
        );
        let source = datafusion::datasource::provider_as_source(provider);
        let plan = LogicalPlanBuilder::scan("t", source, None)
            .expect("scan")
            .build()
            .expect("plan");
        let schema = Arc::new(<DFSchema as AsRef<Schema>>::as_ref(plan.schema().as_ref()).clone());
        VirtualExecutionPlan::new(plan, executor, Statistics::new_unknown(&schema), None)
    }

    fn sort_on(name: &str, index: usize) -> Vec<PhysicalSortExpr> {
        vec![PhysicalSortExpr::new(
            Arc::new(PhysicalColumn::new(name, index)),
            datafusion::arrow::compute::SortOptions {
                descending: true,
                nulls_first: false,
            },
        )]
    }

    fn pushed(
        result: SortOrderPushdownResult<Arc<dyn ExecutionPlan>>,
    ) -> Option<Arc<dyn ExecutionPlan>> {
        match result {
            SortOrderPushdownResult::Exact { inner } => Some(inner),
            SortOrderPushdownResult::Inexact { .. } => panic!("expected Exact or Unsupported"),
            SortOrderPushdownResult::Unsupported => None,
        }
    }

    /// The federated scan takes a sort only from an executor that orders rows
    /// as `DataFusion` would; the SQL then carries the `ORDER BY` and the
    /// ordering is declared, so `DataFusion` can drop its own sort.
    #[test]
    fn virtual_execution_plan_takes_a_sort_only_from_a_sorting_executor() -> Result<()> {
        let order = sort_on("a", 0);

        assert!(pushed(scan_vp(false).try_pushdown_sort(&order)?).is_none());

        let inner = pushed(scan_vp(true).try_pushdown_sort(&order)?).expect("Exact");
        let vp = inner
            .downcast_ref::<VirtualExecutionPlan>()
            .expect("a VirtualExecutionPlan");
        assert_eq!(
            vp.final_sql()?,
            "SELECT * FROM t ORDER BY t.a DESC NULLS LAST"
        );
        assert_eq!(
            inner.properties().output_ordering().map(|o| o.to_vec()),
            Some(order)
        );

        // A column the node does not output under that name is not taken.
        assert!(pushed(scan_vp(true).try_pushdown_sort(&sort_on("b", 0))?).is_none());

        // Nor is a sort the executor would not run in the logical plan.
        assert!(pushed(scan_vp(true).try_pushdown_sort(&sort_on("c", 2))?).is_none());
        Ok(())
    }

    /// The cast passes a sort through on a column it keeps at its type, and
    /// not on one whose type it changes, whose values may order differently.
    #[test]
    fn schema_cast_passes_a_sort_through_only_on_columns_it_keeps_at_their_type() -> Result<()> {
        let unchanged = Arc::new(Schema::new(vec![
            Field::new("a", DataType::Int64, false),
            Field::new("b", DataType::Utf8, false),
            Field::new("c", DataType::Date32, false),
        ]));
        let a_recast = Arc::new(Schema::new(vec![
            Field::new("a", DataType::Utf8, false),
            Field::new("b", DataType::Utf8, false),
            Field::new("c", DataType::Date32, false),
        ]));

        let cast = schema_cast::SchemaCastScanExec::new(Arc::new(scan_vp(true)), unchanged);
        let inner = pushed(cast.try_pushdown_sort(&sort_on("a", 0))?).expect("Exact");
        assert_eq!(inner.name(), "SchemaCastScanExec");
        assert_eq!(
            inner.properties().output_ordering().map(|o| o.to_vec()),
            Some(sort_on("a", 0))
        );

        let cast = schema_cast::SchemaCastScanExec::new(Arc::new(scan_vp(true)), a_recast);
        assert!(pushed(cast.try_pushdown_sort(&sort_on("a", 0))?).is_none());
        assert!(pushed(cast.try_pushdown_sort(&sort_on("b", 1))?).is_some());
        Ok(())
    }

    // ── limit pushdown into the federated scan ───────────────────────────────

    /// The limit a `VirtualExecutionPlan` took through `with_fetch`.
    fn limit_of(plan: &Arc<dyn ExecutionPlan>) -> Option<usize> {
        plan.downcast_ref::<VirtualExecutionPlan>()
            .expect("a VirtualExecutionPlan")
            .fetch
    }

    fn sql_of(plan: &Arc<dyn ExecutionPlan>) -> String {
        plan.downcast_ref::<VirtualExecutionPlan>()
            .expect("a VirtualExecutionPlan")
            .final_sql()
            .expect("final SQL")
    }

    /// An executor that applies every filter pushed down to it.
    #[derive(Debug)]
    struct ExactFilterExecutor;

    #[async_trait]
    impl SQLExecutor for ExactFilterExecutor {
        fn name(&self) -> &str {
            "ExactFilterExecutor"
        }

        fn compute_context(&self) -> Option<String> {
            Some("exact".to_string())
        }

        fn dialect(&self) -> Arc<dyn Dialect> {
            Arc::new(unparser::dialect::DefaultDialect {})
        }

        fn supports_filters_pushdown(
            &self,
            filters: &[&dyn PhysicalExpr],
        ) -> Vec<SQLFilterPushDown> {
            vec![SQLFilterPushDown::Exact; filters.len()]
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

    /// The federated scan takes a limit into its SQL, alone or after a sort it
    /// took, and reports it as its fetch.
    #[test]
    fn virtual_execution_plan_takes_a_limit_into_its_sql() -> Result<()> {
        let limited = scan_vp(false)
            .with_fetch(Some(3))
            .expect("a limit is taken");
        assert_eq!(sql_of(&limited), "SELECT * FROM t LIMIT 3");
        assert_eq!(limit_of(&limited), Some(3));

        let sorted = pushed(scan_vp(true).try_pushdown_sort(&sort_on("a", 0))?).expect("Exact");
        let sorted_and_limited = sorted.with_fetch(Some(3)).expect("a limit after a sort");
        assert_eq!(
            sql_of(&sorted_and_limited),
            "SELECT * FROM t ORDER BY t.a DESC NULLS LAST LIMIT 3"
        );
        Ok(())
    }

    /// The limit stays with `DataFusion` where the remote could not run it as
    /// written.
    #[test]
    fn virtual_execution_plan_declines_a_limit_the_remote_cannot_take() {
        let past_bigint = usize::try_from(i64::MAX).expect("64-bit usize") + 1;
        assert!(
            scan_vp(false).with_fetch(Some(past_bigint)).is_none(),
            "SQL engines take LIMIT as a signed 64-bit integer"
        );
        assert!(
            scan_vp(false).with_fetch(Some(past_bigint - 1)).is_some(),
            "the largest LIMIT SQL takes is still taken"
        );

        let mut filtered = scan_vp(false);
        filtered.filters = vec![Arc::new(
            datafusion::physical_expr::expressions::Literal::new(
                datafusion::common::ScalarValue::Boolean(Some(true)),
            ),
        )];
        assert!(
            filtered.with_fetch(Some(3)).is_none(),
            "the executor may apply its filters after the LIMIT"
        );

        let refusing = scan_vp_with(Arc::new(TestExecutor {
            compute_context: "ctx".into(),
            cannot_federate: Some(Arc::new(|plan: &LogicalPlan| {
                matches!(plan, LogicalPlan::Limit(_))
            })),
        }));
        assert!(
            refusing.with_fetch(Some(3)).is_none(),
            "a plan the executor would not federate"
        );
    }

    /// Once the SQL carries a `LIMIT`, a filter pushed down from above stays
    /// above: the plan applies it to the limited rows, and an executor that put
    /// it into the SQL would apply it before the `LIMIT`.
    #[test]
    fn a_limited_virtual_execution_plan_declines_filters() -> Result<()> {
        let config = ConfigOptions::default();
        let unlimited = scan_vp_with(Arc::new(ExactFilterExecutor));
        let accepted = unlimited.handle_child_pushdown_result(
            FilterPushdownPhase::Post,
            make_child_result(1),
            &config,
        )?;
        assert!(
            matches!(accepted.filters[..], [PushedDown::Yes]) && accepted.updated_node.is_some(),
            "the control: without a LIMIT the executor takes the filter"
        );

        let limited = unlimited.with_fetch(Some(3)).expect("a limit is taken");
        let declined = limited.handle_child_pushdown_result(
            FilterPushdownPhase::Post,
            make_child_result(1),
            &config,
        )?;
        assert!(matches!(declined.filters[..], [PushedDown::No]));
        assert!(declined.updated_node.is_none());
        Ok(())
    }

    #[test]
    fn distinct_on_declines_physical_post_filters() -> Result<()> {
        let original = scan_vp_with(Arc::new(ExactFilterExecutor));
        let column = Expr::Column(datafusion::common::Column::from(
            original.plan.schema().qualified_field(0),
        ));
        let plan = LogicalPlanBuilder::from(original.plan.clone())
            .distinct_on(vec![column.clone()], vec![column], None)?
            .build()?;
        let statistics = Statistics::new_unknown(plan.schema().as_arrow());
        let distinct =
            VirtualExecutionPlan::new(plan, Arc::clone(&original.executor), statistics, None);
        let result = distinct.handle_child_pushdown_result(
            FilterPushdownPhase::Post,
            make_child_result(1),
            &ConfigOptions::default(),
        )?;
        assert!(matches!(result.filters[..], [PushedDown::No]));
        assert!(result.updated_node.is_none());
        Ok(())
    }

    /// The cast keeps every row, so it passes a limit through to the scan.
    #[test]
    fn schema_cast_passes_a_limit_through() {
        let vp = scan_vp(false);
        let schema = vp.schema();
        let cast = schema_cast::SchemaCastScanExec::new(Arc::new(vp), schema);
        assert!(!matches!(
            cast.limit_behavior(),
            datafusion::physical_plan::LimitBehavior::Stops
        ));
        let limited = cast.with_fetch(Some(3)).expect("the limit passes through");
        assert_eq!(limit_of(limited.children()[0]), Some(3));
        assert_eq!(sql_of(limited.children()[0]), "SELECT * FROM t LIMIT 3");
    }

    /// Tightening a limit the scan already holds replaces it rather than
    /// nesting a second `Limit` under the first: the SQL and the limit the scan
    /// holds must agree.
    #[test]
    fn a_tighter_limit_replaces_the_one_the_scan_holds() {
        let limited = scan_vp(false)
            .with_fetch(Some(10))
            .expect("a limit is taken");
        let tighter = limited
            .with_fetch(Some(3))
            .expect("a tighter limit is taken");
        assert_eq!(limit_of(&tighter), Some(3));
        assert_eq!(sql_of(&tighter), "SELECT * FROM t LIMIT 3");

        let looser = tighter
            .with_fetch(Some(5))
            .expect("a looser limit changes nothing");
        assert_eq!(limit_of(&looser), Some(3));
        assert_eq!(sql_of(&looser), "SELECT * FROM t LIMIT 3");
    }

    /// `SELECT * FROM t`, federated to a sorting executor, with the federated
    /// query's own `LIMIT fetch OFFSET skip` at the top of its plan.
    fn pre_limited_vp(skip: usize, fetch: usize) -> VirtualExecutionPlan {
        let provider = get_test_table_provider(
            "t".to_string(),
            TestExecutor {
                compute_context: "ctx".into(),
                cannot_federate: None,
            },
        );
        let source = datafusion::datasource::provider_as_source(provider);
        let plan = LogicalPlanBuilder::scan("t", source, None)
            .and_then(|scan| scan.limit(skip, Some(fetch)))
            .and_then(LogicalPlanBuilder::build)
            .expect("plan");
        let schema = Arc::new(<DFSchema as AsRef<Schema>>::as_ref(plan.schema().as_ref()).clone());
        VirtualExecutionPlan::new(
            plan,
            Arc::new(SortingExecutor(true)),
            Statistics::new_unknown(&schema),
            None,
        )
    }

    /// A limit pushed into a plan that already ends in one, the federated
    /// query's own, merges with it and keeps its offset: a second `Limit` would
    /// unparse as the first one's count.
    #[test]
    fn a_limit_merges_with_the_limit_the_plan_already_ends_in() {
        let merged = pre_limited_vp(0, 10).with_fetch(Some(3)).expect("taken");
        assert_eq!(limit_of(&merged), Some(3));
        assert_eq!(sql_of(&merged), "SELECT * FROM t LIMIT 3");

        let with_offset = pre_limited_vp(5, 10).with_fetch(Some(3)).expect("taken");
        assert_eq!(limit_of(&with_offset), Some(3));
        assert_eq!(sql_of(&with_offset), "SELECT * FROM t LIMIT 3 OFFSET 5");

        let looser = pre_limited_vp(0, 2).with_fetch(Some(3)).expect("taken");
        assert_eq!(limit_of(&looser), Some(2));
        assert_eq!(sql_of(&looser), "SELECT * FROM t LIMIT 2");
    }

    /// One `SELECT` writes `ORDER BY` before `LIMIT`, so a sort above a limit,
    /// or above another sort, would lose its own order in the SQL while the
    /// node declared it. Such a sort is left to `DataFusion`.
    #[test]
    fn a_sort_is_not_pushed_across_a_limit_or_another_sort() -> Result<()> {
        let limited = scan_vp(true).with_fetch(Some(10)).expect("taken");
        assert!(pushed(limited.try_pushdown_sort(&sort_on("a", 0))?).is_none());

        let sorted = pushed(scan_vp(true).try_pushdown_sort(&sort_on("a", 0))?).expect("Exact");
        assert!(pushed(sorted.try_pushdown_sort(&sort_on("b", 1))?).is_none());

        let sorted_then_limited = sorted.with_fetch(Some(10)).expect("taken");
        assert_eq!(
            sql_of(&sorted_then_limited),
            "SELECT * FROM t ORDER BY t.a DESC NULLS LAST LIMIT 10"
        );
        assert!(pushed(sorted_then_limited.try_pushdown_sort(&sort_on("b", 1))?).is_none());
        Ok(())
    }

    /// An outer limit tighter than the scan's own is kept: `LimitPushdown` takes
    /// the scan's reported fetch as satisfying it only when the scan then takes
    /// the tighter fetch.
    #[test]
    fn limit_pushdown_tightens_the_scans_own_limit() -> Result<()> {
        use datafusion::physical_optimizer::limit_pushdown::LimitPushdown;
        use datafusion::physical_optimizer::PhysicalOptimizerRule;
        use datafusion::physical_plan::limit::GlobalLimitExec;

        let sorted = pushed(scan_vp(true).try_pushdown_sort(&sort_on("a", 0))?).expect("Exact");
        for (scan, expected_sql) in [
            (
                scan_vp(false).with_fetch(Some(10)).expect("taken"),
                "SELECT * FROM t LIMIT 3",
            ),
            (
                sorted.with_fetch(Some(10)).expect("taken"),
                "SELECT * FROM t ORDER BY t.a DESC NULLS LAST LIMIT 3",
            ),
        ] {
            let plan: Arc<dyn ExecutionPlan> = Arc::new(GlobalLimitExec::new(scan, 0, Some(3)));
            let optimized = LimitPushdown::new().optimize(plan, &ConfigOptions::default())?;
            let mut node = Arc::clone(&optimized);
            while node.downcast_ref::<VirtualExecutionPlan>().is_none() {
                node = Arc::clone(node.children()[0]);
            }
            assert_eq!(sql_of(&node), expected_sql);
            assert_eq!(limit_of(&node), Some(3));
        }

        // The optimizer's own order: a sort above a scan that already took a
        // limit stays local, so the outer limit is folded into that sort
        // instead of being dropped as satisfied by the scan's `LIMIT 10`.
        use datafusion::physical_optimizer::pushdown_sort::PushdownSort;
        use datafusion::physical_plan::sorts::sort::SortExec;
        let limited = scan_vp(true).with_fetch(Some(10)).expect("taken");
        let sort = Arc::new(SortExec::new(
            datafusion::physical_expr::LexOrdering::new(sort_on("a", 0)).expect("ordering"),
            limited,
        ));
        let plan: Arc<dyn ExecutionPlan> = Arc::new(GlobalLimitExec::new(sort, 0, Some(3)));
        let config = ConfigOptions::default();
        let plan = PushdownSort::new().optimize(plan, &config)?;
        let optimized = LimitPushdown::new().optimize(plan, &config)?;
        let rendered = datafusion::physical_plan::displayable(optimized.as_ref())
            .indent(true)
            .to_string();
        assert!(
            rendered.starts_with("SortExec: TopK(fetch=3)"),
            "the outer limit must survive as the sort's fetch:\n{rendered}"
        );
        assert_eq!(sql_of(optimized.children()[0]), "SELECT * FROM t LIMIT 10");
        Ok(())
    }

    /// `SELECT * FROM t`, federated to a sorting executor, over `plan` built
    /// from a scan of `t`.
    fn vp_over(
        build: impl FnOnce(LogicalPlanBuilder) -> LogicalPlanBuilder,
    ) -> VirtualExecutionPlan {
        let provider = get_test_table_provider(
            "t".to_string(),
            TestExecutor {
                compute_context: "ctx".into(),
                cannot_federate: None,
            },
        );
        let source = datafusion::datasource::provider_as_source(provider);
        let plan = build(LogicalPlanBuilder::scan("t", source, None).expect("scan"))
            .build()
            .expect("plan");
        let schema = Arc::new(<DFSchema as AsRef<Schema>>::as_ref(plan.schema().as_ref()).clone());
        VirtualExecutionPlan::new(
            plan,
            Arc::new(SortingExecutor(true)),
            Statistics::new_unknown(&schema),
            None,
        )
    }

    /// A limit over a plan that already has a fetch keeps the tighter of the two:
    /// a sort's fetch shares its `SELECT`, and a scan's own fetch becomes a derived
    /// table. A limit whose count the SQL would not carry is declined.
    #[test]
    fn a_limit_over_a_fetch_keeps_the_tighter_one() {
        let top_k = vp_over(|scan| {
            let sorted = scan.build().expect("scan");
            LogicalPlanBuilder::from(LogicalPlan::Sort(Sort {
                expr: vec![SortExpr::new(Expr::Column("a".into()), true, false)],
                input: Arc::new(sorted),
                fetch: Some(10),
            }))
        });
        let tighter = top_k.with_fetch(Some(3)).expect("taken");
        assert_eq!(
            sql_of(&tighter),
            "SELECT * FROM t ORDER BY t.a ASC NULLS LAST LIMIT 3"
        );
        assert!(
            top_k.with_fetch(Some(20)).is_none(),
            "the SQL carries LIMIT 10, not 20"
        );

        let provider = get_test_table_provider(
            "t".to_string(),
            TestExecutor {
                compute_context: "ctx".into(),
                cannot_federate: None,
            },
        );
        let fetched_scan = vp_over(|_| {
            LogicalPlanBuilder::scan_with_filters_fetch(
                "t",
                datafusion::datasource::provider_as_source(provider),
                None,
                vec![],
                Some(10),
            )
            .expect("scan")
        });
        let tighter = fetched_scan.with_fetch(Some(3)).expect("taken");
        assert_eq!(
            sql_of(&tighter),
            "SELECT t.a, t.b, t.c FROM (SELECT * FROM t LIMIT 10) AS t LIMIT 3"
        );
    }

    /// An outer limit the scan declines stays above it. The executor refuses the
    /// tighter limit, so the scan keeps its `LIMIT 10`; had it reported a fetch of 10,
    /// `LimitPushdown` would have taken the outer limit as satisfied and dropped it.
    #[test]
    fn a_declined_outer_limit_stays_above_the_scan() -> Result<()> {
        use datafusion::physical_optimizer::limit_pushdown::LimitPushdown;
        use datafusion::physical_optimizer::PhysicalOptimizerRule;
        use datafusion::physical_plan::limit::GlobalLimitExec;

        let limited = scan_vp(false).with_fetch(Some(10)).expect("taken");
        assert_eq!(sql_of(&limited), "SELECT * FROM t LIMIT 10");
        assert!(limited.with_fetch(Some(7)).is_none(), "the control");

        let plan: Arc<dyn ExecutionPlan> = Arc::new(GlobalLimitExec::new(limited, 0, Some(7)));
        let optimized = LimitPushdown::new().optimize(plan, &ConfigOptions::default())?;
        let rendered = datafusion::physical_plan::displayable(optimized.as_ref())
            .indent(true)
            .to_string();
        assert!(
            rendered.starts_with("GlobalLimitExec: skip=0, fetch=7"),
            "the outer limit must stay:\n{rendered}"
        );
        Ok(())
    }
}
