// Licensed to the Apache Software Foundation (ASF) under one
// or more contributor license agreements.  See the NOTICE file
// distributed with this work for additional information
// regarding copyright ownership.  The ASF licenses this file
// to you under the Apache License, Version 2.0 (the
// "License"); you may not use this file except in compliance
// with the License.  You may obtain a copy of the License at
//
//   http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing,
// software distributed under the License is distributed on an
// "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
// KIND, either express or implied.  See the License for the
// specific language governing permissions and limitations
// under the License.

//! Producing and consuming `ReadRel.ExtensionTable` reads for a provider that only a custom
//! producer knows how to encode.

use async_trait::async_trait;
use datafusion::arrow::array::{Int32Array, RecordBatch, StringArray};
use datafusion::arrow::datatypes::{DataType, Field, Schema, SchemaRef};
use datafusion::catalog::{Session, TableProvider};
use datafusion::common::cast::as_string_array;
use datafusion::common::{Result, TableReference};
use datafusion::datasource::{DefaultTableSource, MemTable, provider_as_source};
use datafusion::execution::{FunctionRegistry, SessionState};
use datafusion::logical_expr::{
    Expr, LogicalPlan, LogicalPlanBuilder, TableProviderFilterPushDown, TableScan,
    TableType,
};
use datafusion::physical_plan::ExecutionPlan;
use datafusion::prelude::{DataFrame, SessionContext};
use datafusion_substrait::extensions::Extensions;
use datafusion_substrait::logical_plan::consumer::{
    DefaultSubstraitConsumer, ResolvedExtensionTable, SubstraitConsumer,
    from_substrait_plan, from_substrait_plan_with_consumer,
};
use datafusion_substrait::logical_plan::producer::{
    SubstraitProducer, to_substrait_plan_with_producer,
};
use pbjson_types::Any as ProtoAny;
use std::sync::Arc;
use substrait::proto::extensions::simple_extension_declaration::MappingType;
use substrait::proto::read_rel::{ExtensionTable, ReadType};
use substrait::proto::rel::RelType;
use substrait::proto::{Plan, ReadRel, plan_rel};

/// Identifies the payload the test producer writes and the test consumer decodes.
const CUSTOM_TABLE_TYPE_URL: &str = "test.customtable";

/// A user defined type the hook registers an anchor for.
const CUSTOM_TYPE_NAME: &str = "u!custom_table";

/// Reads `a` and `b` out of `[a, b, c]` and outputs only `b`, so the read's projection mask is
/// a strict subset of the table schema and its filter is on a column that is not output.
const CUSTOM_TABLE_QUERY: &str = "SELECT b FROM custom WHERE a > 1";

/// No `WHERE` clause, so the read carries no filter and whatever a consumer resolves it to reaches
/// the projection step unwrapped.
const CUSTOM_TABLE_UNFILTERED_QUERY: &str = "SELECT b FROM custom";

/// A provider only [`CustomProducer`] knows how to encode. Delegates to an inner `MemTable` so
/// the round-tripped plan can actually execute.
#[derive(Debug)]
struct CustomTable {
    inner: MemTable,
}

impl CustomTable {
    fn try_new(rows: RecordBatch) -> Result<Self> {
        Ok(Self {
            inner: MemTable::try_new(rows.schema(), vec![vec![rows]])?,
        })
    }
}

#[async_trait]
impl TableProvider for CustomTable {
    fn schema(&self) -> SchemaRef {
        self.inner.schema()
    }

    fn table_type(&self) -> TableType {
        self.inner.table_type()
    }

    async fn scan(
        &self,
        state: &dyn Session,
        projection: Option<&Vec<usize>>,
        filters: &[Expr],
        limit: Option<usize>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        self.inner.scan(state, projection, filters, limit).await
    }

    /// Without pushdown support `TableScan.filters` stays empty and the read's `filter` is
    /// never produced at all. `Inexact` rather than `Exact` because the inner `MemTable`
    /// ignores the filters it is handed, so the plan has to keep its own `Filter` node.
    ///
    /// The predicate therefore reaches Substrait twice: as `ReadRel.filter`, and as the
    /// `FilterRel` for the `Filter` node the inexact pushdown left above the scan. The consumer
    /// rebuilds both, so correctness on the way back comes from that restored `Filter`, which is
    /// why delegating to a source that drops its filters is sound here.
    fn supports_filters_pushdown(
        &self,
        filters: &[&Expr],
    ) -> Result<Vec<TableProviderFilterPushDown>> {
        Ok(vec![TableProviderFilterPushDown::Inexact; filters.len()])
    }
}

/// What [`CustomProducer`]'s hook does with a scan.
enum HookBehavior {
    /// Encode the table name into the detail, the way a real producer would.
    EncodeName,
    /// Encode the name and register a type anchor from inside the hook.
    EncodeNameAndRegisterType,
}

struct CustomProducer {
    extensions: Extensions,
    behavior: HookBehavior,
}

impl CustomProducer {
    fn new(behavior: HookBehavior) -> Self {
        Self {
            extensions: Extensions::default(),
            behavior,
        }
    }
}

impl SubstraitProducer for CustomProducer {
    fn register_function(&mut self, signature: String) -> u32 {
        self.extensions.register_function(&signature)
    }

    fn register_type(&mut self, name: String) -> u32 {
        self.extensions.register_type(&name)
    }

    fn get_extensions(self) -> Extensions {
        self.extensions
    }

    fn produce_extension_table(&mut self, scan: &TableScan) -> Result<Option<ProtoAny>> {
        // A producer recognises its own tables by unwrapping the TableSource to the
        // DefaultTableSource holding the provider, then downcasting the provider.
        let is_own_table = scan
            .source
            .downcast_ref::<DefaultTableSource>()
            .is_some_and(|source| source.table_provider.is::<CustomTable>());
        if !is_own_table {
            return Ok(None);
        }
        if matches!(self.behavior, HookBehavior::EncodeNameAndRegisterType) {
            self.register_type(CUSTOM_TYPE_NAME.to_string());
        }
        Ok(Some(ProtoAny {
            type_url: CUSTOM_TABLE_TYPE_URL.to_string(),
            value: scan.table_name.to_string().into_bytes().into(),
        }))
    }
}

/// What [`CustomConsumer`] resolves an `ExtensionTable` read to.
enum Resolution {
    /// The provider itself, which the read narrows by pushing the mask into the scan it builds.
    Provider(Arc<dyn TableProvider>),
    /// A plan the read did not build, which is narrowed by a `Projection` on top instead.
    Plan(LogicalPlan),
}

/// Resolves every `ExtensionTable` read to `resolution`, and nothing else at all.
struct CustomConsumer<'a> {
    inner: DefaultSubstraitConsumer<'a>,
    resolution: Resolution,
}

#[async_trait]
impl SubstraitConsumer for CustomConsumer<'_> {
    /// No named table resolves, so a read that fell through to `NamedTable` fails here instead
    /// of quietly picking up a same-named registered table.
    async fn resolve_table_ref(
        &self,
        _table_ref: &TableReference,
    ) -> Result<Option<Arc<dyn TableProvider>>> {
        Ok(None)
    }

    fn get_extensions(&self) -> &Extensions {
        self.inner.get_extensions()
    }

    fn get_function_registry(&self) -> &impl FunctionRegistry {
        self.inner.get_function_registry()
    }

    async fn consume_extension_table(
        &self,
        table: &ExtensionTable,
    ) -> Result<ResolvedExtensionTable> {
        let detail = table.detail.as_ref().unwrap();
        assert_eq!(detail.type_url, CUSTOM_TABLE_TYPE_URL);

        Ok(match &self.resolution {
            Resolution::Provider(provider) => {
                let table_name = String::from_utf8(detail.value.to_vec()).unwrap();
                ResolvedExtensionTable::from_provider(table_name, Arc::clone(provider))
            }
            Resolution::Plan(plan) => ResolvedExtensionTable::from_plan(plan.clone()),
        })
    }
}

fn custom_schema() -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new("a", DataType::Int32, true),
        Field::new("b", DataType::Utf8, true),
        Field::new("c", DataType::Int32, true),
    ]))
}

fn rows(a: Vec<i32>, b: Vec<&str>, c: Vec<i32>) -> Result<RecordBatch> {
    Ok(RecordBatch::try_new(
        custom_schema(),
        vec![
            Arc::new(Int32Array::from(a)),
            Arc::new(StringArray::from(b)),
            Arc::new(Int32Array::from(c)),
        ],
    )?)
}

/// A context with a [`CustomTable`] registered as `custom`, alongside the provider a consumer
/// resolves the extension table back to.
fn custom_table_ctx() -> Result<(SessionContext, Arc<dyn TableProvider>)> {
    let table: Arc<dyn TableProvider> = Arc::new(CustomTable::try_new(rows(
        vec![1, 2, 3],
        vec!["one", "two", "three"],
        vec![10, 20, 30],
    )?)?);
    let ctx = SessionContext::new();
    ctx.register_table("custom", Arc::clone(&table))?;
    Ok((ctx, table))
}

async fn consume(
    proto: &Plan,
    state: &SessionState,
    resolution: Resolution,
) -> Result<LogicalPlan> {
    let extensions = Extensions::try_from(&proto.extensions)?;
    let consumer = CustomConsumer {
        inner: DefaultSubstraitConsumer::new(&extensions, state),
        resolution,
    };
    from_substrait_plan_with_consumer(&consumer, proto).await
}

/// Walks down the single-input spine of `plan` to its one `ReadRel`.
fn find_read_rel(plan: &Plan) -> &ReadRel {
    let Some(plan_rel::RelType::Root(root)) = plan.relations[0].rel_type.as_ref() else {
        panic!("expected a root PlanRel");
    };
    let mut rel = root.input.as_ref().expect("root must have an input");
    loop {
        match rel.rel_type.as_ref().expect("Rel must set rel_type") {
            RelType::Read(read) => return read,
            RelType::Project(project) => rel = project.input.as_ref().unwrap(),
            RelType::Filter(filter) => rel = filter.input.as_ref().unwrap(),
            other => panic!("unexpected rel above the read: {other:?}"),
        }
    }
}

fn output_column(batches: &[RecordBatch]) -> Vec<String> {
    batches
        .iter()
        .flat_map(|batch| {
            as_string_array(batch.column(0))
                .unwrap()
                .iter()
                .map(|value| value.unwrap().to_string())
                .collect::<Vec<_>>()
        })
        .collect()
}

#[tokio::test]
async fn roundtrip_extension_table() -> Result<()> {
    let (ctx, table) = custom_table_ctx()?;
    let plan = ctx.sql(CUSTOM_TABLE_QUERY).await?.into_optimized_plan()?;

    let proto = to_substrait_plan_with_producer(
        CustomProducer::new(HookBehavior::EncodeName),
        &plan,
    )?;
    let roundtrip = consume(&proto, &ctx.state(), Resolution::Provider(table)).await?;
    let roundtrip = ctx.state().optimize(&roundtrip)?;

    assert_eq!(plan.to_string(), roundtrip.to_string());
    assert_eq!(plan.schema(), roundtrip.schema());

    let batches = DataFrame::new(ctx.state(), roundtrip).collect().await?;
    assert_eq!(output_column(&batches), ["two", "three"]);
    Ok(())
}

#[tokio::test]
async fn roundtrip_extension_table_resolved_to_a_plan() -> Result<()> {
    // The consumer resolves the read to a plan that is itself an already-projected scan, which is
    // the shape an implementor resolving to an optimized DataFrame plan hands back. The read's
    // mask names columns of that plan's schema, while `TableScan::projection` indexes the source
    // schema, so the mask has to be applied above the plan. The query has no WHERE clause on
    // purpose: a filter would leave a `Filter` between the read and the scan, and any shape other
    // than a bare scan is narrowed from above regardless of where the read got it.
    let (ctx, table) = custom_table_ctx()?;
    let plan = ctx
        .sql(CUSTOM_TABLE_UNFILTERED_QUERY)
        .await?
        .into_optimized_plan()?;

    let proto = to_substrait_plan_with_producer(
        CustomProducer::new(HookBehavior::EncodeName),
        &plan,
    )?;

    // Outputs c, a, b from a source ordered a, b, c, so an index into this plan's schema is not an
    // index into its source: `b` sits at 2 here and at 1 in the source.
    let projected = LogicalPlanBuilder::scan(
        "custom",
        provider_as_source(Arc::clone(&table)),
        Some(vec![2, 0, 1]),
    )?
    .build()?;
    let roundtrip = consume(&proto, &ctx.state(), Resolution::Plan(projected)).await?;

    // The plan strings differ from the original, since the resolved scan reads all three columns
    // and the mask becomes a Projection, but the read still produces the query's output.
    assert_eq!(roundtrip.schema().field_names(), ["custom.b"]);
    // Narrowing the scan in place instead would leave its projection and its projected_schema
    // describing different columns, which the physical planner rejects.
    ctx.state().create_physical_plan(&roundtrip).await?;

    let batches = DataFrame::new(ctx.state(), roundtrip).collect().await?;
    assert_eq!(output_column(&batches), ["one", "two", "three"]);
    Ok(())
}

#[tokio::test]
async fn extension_table_read_rel_is_library_owned() -> Result<()> {
    let (ctx, _table) = custom_table_ctx()?;
    let plan = ctx.sql(CUSTOM_TABLE_QUERY).await?.into_optimized_plan()?;

    let proto = to_substrait_plan_with_producer(
        CustomProducer::new(HookBehavior::EncodeName),
        &plan,
    )?;

    let read = find_read_rel(&proto);
    let Some(ReadType::ExtensionTable(extension_table)) = read.read_type.as_ref() else {
        panic!("expected an ExtensionTable read, got {:?}", read.read_type);
    };
    assert_eq!(
        extension_table.detail.as_ref().unwrap().type_url,
        CUSTOM_TABLE_TYPE_URL
    );
    // base_schema is the full unprojected table schema and the mask indexes into it, exactly
    // as for a named table.
    assert_eq!(
        read.base_schema.as_ref().unwrap().names,
        ["a", "b", "c"].map(String::from)
    );
    let mask = read.projection.as_ref().expect("projection must be set");
    let fields: Vec<i32> = mask
        .select
        .as_ref()
        .unwrap()
        .struct_items
        .iter()
        .map(|item| item.field)
        .collect();
    assert_eq!(fields, [0, 1]);
    assert!(read.filter.is_some());
    assert!(read.common.is_none());
    assert!(read.advanced_extension.is_none());
    Ok(())
}

#[tokio::test]
async fn produce_extension_table_none_emits_named_table() -> Result<()> {
    // The hook does not recognise a plain MemTable, so the read falls through to NamedTable
    // and the default round trip keeps working. A scan the hook meant to claim but failed to
    // recognise takes this same path, which is the footgun documented on the hook itself.
    let ctx = SessionContext::new();
    ctx.register_table(
        "plain",
        Arc::new(MemTable::try_new(
            custom_schema(),
            vec![vec![rows(vec![1, 2], vec!["one", "two"], vec![10, 20])?]],
        )?),
    )?;
    let plan = ctx
        .sql("SELECT b FROM plain WHERE a > 1")
        .await?
        .into_optimized_plan()?;

    let proto = to_substrait_plan_with_producer(
        CustomProducer::new(HookBehavior::EncodeName),
        &plan,
    )?;

    let read = find_read_rel(&proto);
    let Some(ReadType::NamedTable(named_table)) = read.read_type.as_ref() else {
        panic!("expected a NamedTable read, got {:?}", read.read_type);
    };
    assert_eq!(named_table.names, ["plain"].map(String::from));

    let roundtrip = from_substrait_plan(&ctx.state(), &proto).await?;
    assert_eq!(
        plan.to_string(),
        ctx.state().optimize(&roundtrip)?.to_string()
    );
    Ok(())
}

#[tokio::test]
async fn extension_table_detail_can_register_anchors() -> Result<()> {
    // The hook takes &mut self so a detail embedding a user defined type can register its
    // anchor, which also pins that the hook runs before the plan's extensions are collected.
    let (ctx, _table) = custom_table_ctx()?;
    let plan = ctx.sql(CUSTOM_TABLE_QUERY).await?.into_optimized_plan()?;

    let proto = to_substrait_plan_with_producer(
        CustomProducer::new(HookBehavior::EncodeNameAndRegisterType),
        &plan,
    )?;

    let types: Vec<&str> = proto
        .extensions
        .iter()
        .filter_map(|declaration| match declaration.mapping_type.as_ref() {
            Some(MappingType::ExtensionType(extension_type)) => {
                Some(extension_type.name.as_str())
            }
            _ => None,
        })
        .collect();
    assert_eq!(types, [CUSTOM_TYPE_NAME]);
    Ok(())
}
