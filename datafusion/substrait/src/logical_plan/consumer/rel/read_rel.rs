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

use crate::logical_plan::consumer::SubstraitConsumer;
use crate::logical_plan::consumer::from_substrait_literal;
use crate::logical_plan::consumer::from_substrait_named_struct;
use crate::logical_plan::consumer::utils::ensure_schema_compatibility;
use datafusion::common::{
    Column, DFSchema, DFSchemaRef, TableReference, not_impl_err, plan_err,
    substrait_datafusion_err, substrait_err,
};
use datafusion::datasource::provider_as_source;
use datafusion::logical_expr::utils::split_conjunction_owned;
use datafusion::logical_expr::{
    EmptyRelation, Expr, LogicalPlan, LogicalPlanBuilder, TableSource, Values,
};
use std::sync::Arc;
use substrait::proto::expression::MaskExpression;
use substrait::proto::read_rel::ReadType;
use substrait::proto::read_rel::local_files::file_or_files::PathType::UriFile;
use substrait::proto::{Expression, ReadRel};
use url::Url;

/// What a `ReadRel`'s read type resolves to, before the read's filter and projection are applied.
pub(crate) enum ResolvedRead {
    Source {
        table_name: TableReference,
        source: Arc<dyn TableSource>,
    },
    Plan(LogicalPlan),
}

/// Where the read's column mask is applied.
enum Narrowing {
    /// Into the scan the read just built, which has no projection of its own yet, so the mask can
    /// become its `TableScan::projection`. That is what round trips back to `ReadRel.projection`.
    IntoScan,
    /// Above a plan the read did not build, as a `Projection`. Such a plan may already be
    /// projected, and `TableScan::projection` indexes the source schema, not the projected one.
    AbovePlan,
}

#[expect(deprecated)]
pub async fn from_read_rel(
    consumer: &impl SubstraitConsumer,
    read: &ReadRel,
) -> datafusion::common::Result<LogicalPlan> {
    async fn read_with_schema(
        consumer: &impl SubstraitConsumer,
        table_ref: TableReference,
        schema: DFSchema,
        projection: &Option<MaskExpression>,
        filter: &Option<Box<Expression>>,
    ) -> datafusion::common::Result<LogicalPlan> {
        let provider = match consumer.resolve_table_ref(&table_ref).await? {
            Some(provider) => provider,
            None => return plan_err!("No table named '{table_ref}'"),
        };

        read_with_resolved(
            consumer,
            ResolvedRead::Source {
                table_name: table_ref,
                source: provider_as_source(provider),
            },
            schema,
            projection,
            filter,
        )
        .await
    }

    async fn read_with_resolved(
        consumer: &impl SubstraitConsumer,
        resolved: ResolvedRead,
        schema: DFSchema,
        projection: &Option<MaskExpression>,
        filter: &Option<Box<Expression>>,
    ) -> datafusion::common::Result<LogicalPlan> {
        // A scan absorbs both the filter and the column mask as `TableScan` fields, which is what
        // round trips back to `ReadRel`; an arbitrary plan can absorb neither, so it gets `Filter`
        // and `Projection` nodes. `ReadRel.filter` is defined against the base schema, so it is
        // applied before the projection and may reference columns the mask drops.
        let (plan, schema, narrowing) = match resolved {
            ResolvedRead::Source { table_name, source } => {
                let schema = schema.replace_qualifier(table_name.clone());

                let filters = if let Some(f) = filter {
                    let filter_expr = consumer.consume_expression(f, &schema).await?;
                    split_conjunction_owned(filter_expr)
                } else {
                    vec![]
                };

                // A source is expected to apply the filters it is handed, and nothing enforces it:
                // they reach `TableProvider::scan_with_args` with no `FilterExec` and no
                // `supports_filters_pushdown` check, so one that drops them returns every row.
                let plan = LogicalPlanBuilder::scan_with_filters(
                    table_name, source, None, filters,
                )?
                .build()?;

                (plan, schema, Narrowing::IntoScan)
            }
            ResolvedRead::Plan(plan) => {
                let plan = match filter {
                    Some(f) => {
                        let filter_expr = consumer.consume_expression(f, &schema).await?;
                        LogicalPlanBuilder::from(plan)
                            .filter(filter_expr)?
                            .build()?
                    }
                    None => plan,
                };

                (plan, schema, Narrowing::AbovePlan)
            }
        };

        // Reconciliation is by unqualified name, so extra columns and a different column order are
        // fine, but a resolved plan carrying duplicate names (a join with an `id` on both sides) is
        // ambiguous and rejected, as is a Substrait `required` field over a nullable column.
        ensure_schema_compatibility(plan.schema(), schema.clone())?;

        let schema = apply_masking(schema, projection)?;

        apply_projection(plan, schema, narrowing)
    }

    let named_struct = read.base_schema.as_ref().ok_or_else(|| {
        substrait_datafusion_err!("No base schema provided for Read Relation")
    })?;

    let substrait_schema = from_substrait_named_struct(consumer, named_struct)?;

    match &read.read_type {
        Some(ReadType::NamedTable(nt)) => {
            let table_reference = match nt.names.len() {
                0 => {
                    return plan_err!("No table name found in NamedTable");
                }
                1 => TableReference::Bare {
                    table: nt.names[0].clone().into(),
                },
                2 => TableReference::Partial {
                    schema: nt.names[0].clone().into(),
                    table: nt.names[1].clone().into(),
                },
                _ => TableReference::Full {
                    catalog: nt.names[0].clone().into(),
                    schema: nt.names[1].clone().into(),
                    table: nt.names[2].clone().into(),
                },
            };

            read_with_schema(
                consumer,
                table_reference,
                substrait_schema,
                &read.projection,
                &read.filter,
            )
            .await
        }
        Some(ReadType::VirtualTable(vt)) => {
            // Check for produce_one_row pattern in both old (values) and new (expressions) formats.
            // A VirtualTable with exactly one row containing only empty/default fields represents
            // an EmptyRelation with produce_one_row=true. This pattern is used for queries without
            // a FROM clause (e.g., "SELECT 1 AS one") where a single phantom row is needed to
            // provide a context for evaluating scalar expressions. This is conceptually similar to
            // the SQL "DUAL" table (see: https://en.wikipedia.org/wiki/DUAL_table) which some
            // databases provide as a single-row source for selecting constant expressions when no
            // real table is present.
            let is_produce_one_row = (vt.values.len() == 1
                && vt.expressions.is_empty()
                && substrait_schema.fields().is_empty()
                && vt.values[0].fields.is_empty())
                || (vt.expressions.len() == 1
                    && vt.values.is_empty()
                    && substrait_schema.fields().is_empty()
                    && vt.expressions[0].fields.is_empty());

            let schema = DFSchemaRef::new(substrait_schema.clone());

            let plan = if vt.values.is_empty() && vt.expressions.is_empty() {
                LogicalPlan::EmptyRelation(EmptyRelation {
                    produce_one_row: false,
                    schema,
                })
            } else if is_produce_one_row {
                LogicalPlan::EmptyRelation(EmptyRelation {
                    produce_one_row: true,
                    schema,
                })
            } else {
                let values = if !vt.expressions.is_empty() {
                    let mut exprs = vec![];
                    for row in &vt.expressions {
                        let mut row_exprs = vec![];
                        for expression in &row.fields {
                            let expr = consumer
                                .consume_expression(expression, &substrait_schema)
                                .await?;
                            row_exprs.push(expr);
                        }
                        // For expressions, validate against top-level schema fields, not nested names
                        if row_exprs.len() != substrait_schema.fields().len() {
                            return substrait_err!(
                                "Field count mismatch: expected {} fields but found {} in virtual table row",
                                substrait_schema.fields().len(),
                                row_exprs.len()
                            );
                        }
                        exprs.push(row_exprs);
                    }
                    exprs
                } else {
                    convert_literal_rows(consumer, vt, named_struct)?
                };

                LogicalPlan::Values(Values { schema, values })
            };

            read_with_resolved(
                consumer,
                ResolvedRead::Plan(plan),
                substrait_schema,
                &read.projection,
                &read.filter,
            )
            .await
        }
        Some(ReadType::LocalFiles(lf)) => {
            fn extract_filename(name: &str) -> Option<String> {
                let corrected_url =
                    if name.starts_with("file://") && !name.starts_with("file:///") {
                        name.replacen("file://", "file:///", 1)
                    } else {
                        name.to_string()
                    };

                Url::parse(&corrected_url).ok().and_then(|url| {
                    let path = url.path();
                    std::path::Path::new(path)
                        .file_name()
                        .map(|filename| filename.to_string_lossy().to_string())
                })
            }

            // we could use the file name to check the original table provider
            // TODO: currently does not support multiple local files
            let filename: Option<String> =
                lf.items.first().and_then(|x| match x.path_type.as_ref() {
                    Some(UriFile(name)) => extract_filename(name),
                    _ => None,
                });

            if lf.items.len() > 1 || filename.is_none() {
                return not_impl_err!("Only single file reads are supported");
            }
            let name = filename.unwrap();
            // directly use unwrap here since we could determine it is a valid one
            let table_reference = TableReference::Bare { table: name.into() };

            read_with_schema(
                consumer,
                table_reference,
                substrait_schema,
                &read.projection,
                &read.filter,
            )
            .await
        }
        Some(ReadType::ExtensionTable(ext)) => {
            let resolved = consumer.consume_extension_table(ext).await?.kind;

            read_with_resolved(
                consumer,
                resolved,
                substrait_schema,
                &read.projection,
                &read.filter,
            )
            .await
        }
        _ => {
            not_impl_err!("Unsupported Readtype: {:?}", read.read_type)
        }
    }
}

/// Converts Substrait literal rows from a VirtualTable into DataFusion expressions.
///
/// This function processes the deprecated `values` field of VirtualTable, converting
/// each literal value into a `Expr::Literal` while tracking and validating the name
/// indices against the provided named struct schema.
fn convert_literal_rows(
    consumer: &impl SubstraitConsumer,
    vt: &substrait::proto::read_rel::VirtualTable,
    named_struct: &substrait::proto::NamedStruct,
) -> datafusion::common::Result<Vec<Vec<Expr>>> {
    #[expect(deprecated)]
    vt.values
        .iter()
        .map(|row| {
            let mut name_idx = 0;
            let lits = row
                .fields
                .iter()
                .map(|lit| {
                    name_idx += 1; // top-level names are provided through schema
                    Ok(Expr::Literal(from_substrait_literal(
                        consumer,
                        lit,
                        &named_struct.names,
                        &mut name_idx,
                    )?, None))
                })
                .collect::<datafusion::common::Result<_>>()?;
            if name_idx != named_struct.names.len() {
                return substrait_err!(
                    "Names list must match exactly to nested schema, but found {} uses for {} names",
                    name_idx,
                    named_struct.names.len()
                );
            }
            Ok(lits)
        })
        .collect::<datafusion::common::Result<_>>()
}

pub fn apply_masking(
    schema: DFSchema,
    mask_expression: &::core::option::Option<MaskExpression>,
) -> datafusion::common::Result<DFSchema> {
    match mask_expression {
        Some(MaskExpression { select, .. }) => match &select.as_ref() {
            Some(projection) => {
                let column_indices: Vec<usize> = projection
                    .struct_items
                    .iter()
                    .map(|item| item.field as usize)
                    .collect();

                let fields = column_indices
                    .iter()
                    .map(|i| schema.qualified_field(*i))
                    .map(|(qualifier, field)| (qualifier.cloned(), Arc::clone(field)))
                    .collect();

                Ok(DFSchema::new_with_metadata(
                    fields,
                    schema.metadata().clone(),
                )?)
            }
            None => Ok(schema),
        },
        None => Ok(schema),
    }
}

/// Narrows `plan` to the fields of `substrait_schema`, in that order, where `narrowing` says the
/// mask should go. Anything but a scan of the read's own making gets a `Projection`.
fn apply_projection(
    plan: LogicalPlan,
    substrait_schema: DFSchema,
    narrowing: Narrowing,
) -> datafusion::common::Result<LogicalPlan> {
    let df_schema = plan.schema().to_owned();
    // Names and types decide whether the read already produces the Substrait schema; qualifiers do
    // not. `substrait_schema` is qualified for a source read only, while the plan behind a resolved
    // read is usually qualified, and the narrowing below matches on unqualified names either way.
    let substrait_schema = substrait_schema.strip_qualifiers();

    if DFSchema::clone(&df_schema)
        .strip_qualifiers()
        .logically_equivalent_names_and_types(&substrait_schema)
    {
        return Ok(plan);
    }

    let column_indices: Vec<usize> = substrait_schema
        .fields()
        .iter()
        .map(|substrait_field| {
            let name = substrait_field.name().as_str();
            df_schema.index_of_column_by_name(None, name).ok_or_else(|| {
                substrait_datafusion_err!(
                    "Field '{name}' of the Substrait schema is not produced by the read"
                )
            })
        })
        .collect::<datafusion::common::Result<_>>()?;

    match (narrowing, plan) {
        (Narrowing::IntoScan, LogicalPlan::TableScan(mut scan)) => {
            // The scan has no projection yet, so an index into its schema is also an index into
            // the source schema, which is what `TableScan::projection` is defined against.
            let fields = column_indices
                .iter()
                .map(|i| df_schema.qualified_field(*i))
                .map(|(qualifier, field)| (qualifier.cloned(), Arc::clone(field)))
                .collect();

            scan.projected_schema = DFSchemaRef::new(DFSchema::new_with_metadata(
                fields,
                df_schema.metadata().clone(),
            )?);
            scan.projection = Some(column_indices);

            Ok(LogicalPlan::TableScan(scan))
        }
        (_, plan) => {
            let columns = column_indices
                .iter()
                .map(|i| Expr::Column(Column::from(df_schema.qualified_field(*i))))
                .collect::<Vec<_>>();

            LogicalPlanBuilder::from(plan).project(columns)?.build()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::extensions::Extensions;
    use crate::logical_plan::consumer::utils::tests::{
        TEST_EXTENSIONS, TEST_SESSION_STATE, test_consumer,
    };
    use crate::logical_plan::consumer::{
        DefaultSubstraitConsumer, ResolvedExtensionTable,
    };
    use crate::logical_plan::producer::{
        DefaultSubstraitProducer, to_substrait_literal, to_substrait_named_struct,
    };
    use async_trait::async_trait;
    use datafusion::arrow::datatypes::{DataType, Field, Schema};
    use datafusion::catalog::TableProvider;
    use datafusion::common::{ScalarValue, assert_contains};
    use datafusion::datasource::empty::EmptyTable;
    use datafusion::execution::{FunctionRegistry, SessionState};
    use datafusion::logical_expr::lit;
    use datafusion::prelude::SessionContext;
    use insta::assert_snapshot;
    use pbjson_types::Any as ProtoAny;
    use std::ops::Deref;
    use substrait::proto::expression::field_reference::{
        ReferenceType as FieldReferenceType, RootReference, RootType,
    };
    use substrait::proto::expression::literal::Struct as LiteralStruct;
    use substrait::proto::expression::mask_expression::{StructItem, StructSelect};
    use substrait::proto::expression::reference_segment::{
        ReferenceType as SegmentReferenceType, StructField,
    };
    use substrait::proto::expression::{FieldReference, ReferenceSegment, RexType};
    use substrait::proto::read_rel;

    /// What [`ResolvingConsumer`] resolves every `ExtensionTable` read to, whatever the detail says.
    enum Resolution {
        Source(Arc<dyn TableSource>),
        Provider(Arc<dyn TableProvider>),
        Plan(LogicalPlan),
    }

    /// A consumer whose only job is to resolve extension tables to a fixed [`Resolution`].
    struct ResolvingConsumer {
        resolution: Resolution,
    }

    #[async_trait]
    impl SubstraitConsumer for ResolvingConsumer {
        async fn resolve_table_ref(
            &self,
            _table_ref: &TableReference,
        ) -> datafusion::common::Result<Option<Arc<dyn TableProvider>>> {
            Ok(None)
        }

        fn get_extensions(&self) -> &Extensions {
            TEST_EXTENSIONS.deref()
        }

        fn get_function_registry(&self) -> &impl FunctionRegistry {
            TEST_SESSION_STATE.deref()
        }

        async fn consume_extension_table(
            &self,
            _table: &read_rel::ExtensionTable,
        ) -> datafusion::common::Result<ResolvedExtensionTable> {
            Ok(match &self.resolution {
                Resolution::Source(source) => {
                    ResolvedExtensionTable::from_source("events", Arc::clone(source))
                }
                Resolution::Provider(provider) => ResolvedExtensionTable::from_provider(
                    "ext_orders",
                    Arc::clone(provider),
                ),
                Resolution::Plan(plan) => ResolvedExtensionTable::from_plan(plan.clone()),
            })
        }
    }

    fn extension_detail() -> ProtoAny {
        ProtoAny {
            type_url: "type.example/custom".to_string(),
            value: vec![25, 100].into(),
        }
    }

    fn projection(fields: &[i32]) -> MaskExpression {
        MaskExpression {
            select: Some(StructSelect {
                struct_items: fields
                    .iter()
                    .map(|&field| StructItem { field, child: None })
                    .collect(),
            }),
            maintain_singular_struct: false,
        }
    }

    /// A predicate that is just a reference to the boolean field at `field`.
    fn field_reference_filter(field: i32) -> Expression {
        Expression {
            rex_type: Some(RexType::Selection(Box::new(FieldReference {
                reference_type: Some(FieldReferenceType::DirectReference(
                    ReferenceSegment {
                        reference_type: Some(SegmentReferenceType::StructField(
                            Box::new(StructField { field, child: None }),
                        )),
                    },
                )),
                root_type: Some(RootType::RootReference(RootReference {})),
            }))),
        }
    }

    fn df_schema(fields: Vec<Field>) -> DFSchemaRef {
        Arc::new(DFSchema::try_from(Schema::new(fields)).unwrap())
    }

    /// The schema a read advertises as its `base_schema`, and that the read produces.
    fn base_schema() -> DFSchemaRef {
        df_schema(vec![
            Field::new("event_id", DataType::Int64, true),
            Field::new("region", DataType::Utf8, true),
            Field::new("keep_row", DataType::Boolean, true),
            Field::new("weight", DataType::Int32, true),
        ])
    }

    /// A table with `base`'s schema and no rows, so a read of it is all shape and no data.
    fn empty_table(base: &DFSchemaRef) -> Arc<EmptyTable> {
        Arc::new(EmptyTable::new(Arc::clone(base.inner())))
    }

    /// A read of `base`, optionally masked to `mask` (indices into `base`) and filtered on the
    /// `filter_field`'th column of `base`.
    fn read_of(
        base: &DFSchemaRef,
        read_type: ReadType,
        mask: Option<&[i32]>,
        filter_field: Option<i32>,
    ) -> ReadRel {
        let mut producer = DefaultSubstraitProducer::new(TEST_SESSION_STATE.deref());
        ReadRel {
            base_schema: Some(to_substrait_named_struct(&mut producer, base).unwrap()),
            filter: filter_field.map(|field| Box::new(field_reference_filter(field))),
            projection: mask.map(projection),
            read_type: Some(read_type),
            ..Default::default()
        }
    }

    /// An `ExtensionTable` read type carrying `detail`.
    fn extension_table(detail: Option<ProtoAny>) -> ReadType {
        ReadType::ExtensionTable(read_rel::ExtensionTable { detail })
    }

    /// A generator-shaped plan: values, not a scan of anything.
    ///
    /// Built directly rather than through [`LogicalPlanBuilder::values_with_schema`], which names
    /// the columns `column1..columnN` instead of taking the names from the schema.
    fn generator(plan_schema: &DFSchemaRef, values: Vec<Vec<Expr>>) -> LogicalPlan {
        LogicalPlan::Values(Values {
            schema: Arc::clone(plan_schema),
            values,
        })
    }

    /// Two rows of [`base_schema`], as values distinguishable from each other and from any default.
    fn base_rows() -> Vec<Vec<ScalarValue>> {
        vec![
            vec![41_i64.into(), "emea".into(), true.into(), 7_i32.into()],
            vec![42_i64.into(), "apac".into(), false.into(), 8_i32.into()],
        ]
    }

    /// A generator producing the full [`base_schema`].
    fn base_generator() -> LogicalPlan {
        generator(
            &base_schema(),
            base_rows()
                .into_iter()
                .map(|row| row.into_iter().map(lit).collect())
                .collect(),
        )
    }

    /// A `VirtualTable` of literal rows, in the deprecated `values` encoding the producer emits.
    #[expect(deprecated)]
    fn virtual_table(rows: Vec<Vec<ScalarValue>>) -> ReadType {
        let mut producer = DefaultSubstraitProducer::new(TEST_SESSION_STATE.deref());
        ReadType::VirtualTable(read_rel::VirtualTable {
            values: rows
                .iter()
                .map(|row| LiteralStruct {
                    fields: row
                        .iter()
                        .map(|value| to_substrait_literal(&mut producer, value).unwrap())
                        .collect(),
                })
                .collect(),
            expressions: vec![],
        })
    }

    /// A `NamedTable` read type for `events`, the table [`events_session`] registers.
    fn named_table() -> ReadType {
        ReadType::NamedTable(read_rel::NamedTable {
            names: vec!["events".to_string()],
            ..Default::default()
        })
    }

    /// A session with `events` registered, so the default consumer resolves a read of it.
    fn events_session(base: &DFSchemaRef) -> SessionState {
        let ctx = SessionContext::new();
        ctx.register_table("events", empty_table(base)).unwrap();
        ctx.state()
    }

    #[tokio::test]
    async fn default_consumer_rejects_extension_table_read() {
        // Nothing handles the extension table, so the read is rejected instead of being silently
        // accepted, and the detail's type_url is threaded from the proto through to the message.
        let base = base_schema();

        let detailed =
            read_of(&base, extension_table(Some(extension_detail())), None, None);
        let err = from_read_rel(&test_consumer(), &detailed)
            .await
            .unwrap_err();

        assert_contains!(
            err.to_string(),
            "Missing handler for ExtensionTable: type.example/custom"
        );

        let bare = read_of(&base, extension_table(None), None, None);
        let err = from_read_rel(&test_consumer(), &bare).await.unwrap_err();

        assert_eq!(
            err.strip_backtrace(),
            "Substrait error: Missing handler for ExtensionTable"
        );
    }

    #[tokio::test]
    async fn extension_table_source_pushes_into_scan() {
        // An extension table that resolves to a source reads like a named table: the filter and the
        // mask land in the TableScan rather than becoming plan nodes. from_provider is from_source
        // with the wrapping done for you, so the two differ only in the name they resolve to.
        let base = base_schema();
        let read = read_of(&base, extension_table(None), Some(&[1, 0]), Some(2));

        let consumer = ResolvingConsumer {
            resolution: Resolution::Source(provider_as_source(empty_table(&base))),
        };
        let plan = from_read_rel(&consumer, &read).await.unwrap();

        assert_snapshot!(
            plan,
            @"TableScan: events projection=[region, event_id], unsupported_filters=[events.keep_row]"
        );

        let consumer = ResolvingConsumer {
            resolution: Resolution::Provider(empty_table(&base)),
        };
        let plan = from_read_rel(&consumer, &read).await.unwrap();

        assert_snapshot!(
            plan,
            @"TableScan: ext_orders projection=[region, event_id], unsupported_filters=[ext_orders.keep_row]"
        );
    }

    #[tokio::test]
    async fn extension_table_plan_filters_then_projects() {
        // The mask keeps region and event_id, in that order, while the filter is on keep_row, which
        // the mask drops. Both have to be honoured: ReadRel.filter is defined against the base
        // schema, so it is evaluated before the projection narrows it.
        let base = base_schema();
        let consumer = ResolvingConsumer {
            resolution: Resolution::Plan(base_generator()),
        };
        let read = read_of(&base, extension_table(None), Some(&[1, 0]), Some(2));

        let plan = from_read_rel(&consumer, &read).await.unwrap();

        assert_snapshot!(plan, @r#"
        Projection: region, event_id
          Filter: keep_row
            Values: (Int64(41), Utf8("emea"), Boolean(true), Int32(7)), (Int64(42), Utf8("apac"), Boolean(false), Int32(8))
        "#);
        // Output is exactly the masked columns, in the mask's order.
        assert_eq!(plan.schema().field_names(), vec!["region", "event_id"]);

        // With no mask and no filter there is nothing to apply, so the resolved plan comes back
        // untouched rather than picking up a redundant Projection.
        let unaltered = read_of(&base, extension_table(None), None, None);

        let plan = from_read_rel(&consumer, &unaltered).await.unwrap();

        assert!(matches!(plan, LogicalPlan::Values(_)), "{plan}");
        assert_eq!(
            plan.schema().field_names(),
            vec!["event_id", "region", "keep_row", "weight"]
        );
    }

    #[tokio::test]
    async fn extension_table_plan_with_qualified_schema_is_unchanged() {
        // A resolved plan usually has a qualified schema, a scan being the plain case, while the
        // read's base schema is unqualified. With nothing to apply that plan has to come back as it
        // was: qualifiers are not a reason to wrap it in a Projection of all of its own columns.
        let base = base_schema();
        let scan =
            LogicalPlanBuilder::scan("t", provider_as_source(empty_table(&base)), None)
                .unwrap()
                .build()
                .unwrap();
        let consumer = ResolvingConsumer {
            resolution: Resolution::Plan(scan),
        };
        let read = read_of(&base, extension_table(None), None, None);

        let plan = from_read_rel(&consumer, &read).await.unwrap();

        assert_snapshot!(plan, @"TableScan: t");
    }

    #[tokio::test]
    async fn extension_table_plan_masks_above_a_projected_scan() {
        // A resolved plan can be a scan that is already projected, which is what an optimized
        // DataFrame hands back. TableScan.projection indexes the source schema, so the mask cannot
        // be written into it: it names columns of the plan's own schema and goes above the plan.
        let base = base_schema();
        let scan = LogicalPlanBuilder::scan(
            "t",
            provider_as_source(empty_table(&base)),
            Some(vec![1, 0]),
        )
        .unwrap()
        .build()
        .unwrap();
        let consumer = ResolvingConsumer {
            resolution: Resolution::Plan(scan),
        };
        // The scan produces region then event_id, and the mask keeps only the second of those.
        let projected = df_schema(vec![
            Field::new("region", DataType::Utf8, true),
            Field::new("event_id", DataType::Int64, true),
        ]);
        let read = read_of(&projected, extension_table(None), Some(&[1]), None);

        let plan = from_read_rel(&consumer, &read).await.unwrap();

        assert_snapshot!(plan, @r"
        Projection: t.event_id
          TableScan: t projection=[region, event_id]
        ");
        assert_eq!(plan.schema().field_names(), vec!["t.event_id"]);
        // Narrowing the scan in place instead leaves its projection and its projected_schema
        // describing different columns, which optimize_projections rejects as an internal error.
        SessionContext::new()
            .state()
            .create_physical_plan(&plan)
            .await
            .unwrap();
    }

    #[tokio::test]
    async fn extension_table_plan_incompatible_schema_errors() {
        // A resolved plan that does not produce the read's base schema is rejected, rather than
        // projected into a plan that lies about its types or invents a column it does not have.
        let mistyped = df_schema(vec![
            Field::new("event_id", DataType::Utf8, true),
            Field::new("region", DataType::Utf8, true),
            Field::new("keep_row", DataType::Boolean, true),
            Field::new("weight", DataType::Int32, true),
        ]);
        let missing_weight = df_schema(vec![
            Field::new("event_id", DataType::Int64, true),
            Field::new("region", DataType::Utf8, true),
            Field::new("keep_row", DataType::Boolean, true),
        ]);
        let cases = [
            (
                &mistyped,
                vec![lit("41"), lit("emea"), lit(true), lit(7_i32)],
                "Field 'event_id' in Substrait schema has a different type (Int64) \
                 than the corresponding field in the table schema (Utf8)",
            ),
            (
                &missing_weight,
                vec![lit(41_i64), lit("emea"), lit(true)],
                "No field named weight.",
            ),
        ];

        for (plan_schema, row, expected) in cases {
            let consumer = ResolvingConsumer {
                resolution: Resolution::Plan(generator(plan_schema, vec![row])),
            };
            let read = read_of(&base_schema(), extension_table(None), Some(&[0]), None);

            let err = from_read_rel(&consumer, &read).await.unwrap_err();

            assert_contains!(err.to_string(), expected);
        }
    }

    #[tokio::test]
    async fn virtual_table_read_applies_filter_and_projection() {
        // The read keeps [region, event_id] and filters on keep_row, which the projection drops. A
        // virtual table is not a scan, so neither of them can be pushed into one.
        let read = read_of(
            &base_schema(),
            virtual_table(base_rows()),
            Some(&[1, 0]),
            Some(2),
        );

        let plan = from_read_rel(&test_consumer(), &read).await.unwrap();

        assert_snapshot!(plan, @r#"
        Projection: region, event_id
          Filter: keep_row
            Values: (Int64(41), Utf8("emea"), Boolean(true), Int32(7)), (Int64(42), Utf8("apac"), Boolean(false), Int32(8))
        "#);
        // Output is exactly the masked columns, in the mask's order.
        assert_eq!(plan.schema().field_names(), vec!["region", "event_id"]);
    }

    #[tokio::test]
    async fn virtual_table_produce_one_row_is_unchanged() {
        // The phantom row of a FROM-less query has an empty base schema and no mask or filter, so
        // the shared tail has to hand it back exactly as it was.
        let read = read_of(
            &Arc::new(DFSchema::empty()),
            virtual_table(vec![vec![]]),
            None,
            None,
        );

        let plan = from_read_rel(&test_consumer(), &read).await.unwrap();

        assert_eq!(
            plan,
            LogicalPlan::EmptyRelation(EmptyRelation {
                produce_one_row: true,
                schema: Arc::new(DFSchema::empty()),
            })
        );
    }

    #[tokio::test]
    async fn named_table_read_filter_lands_in_scan_filters() {
        // A ReadRel.filter over a named table is pushed into TableScan.filters and does not become
        // a Filter node, which is the shape that round trips back to ReadRel.filter. The snapshot
        // is the assertion: one line means nothing wraps the scan, unsupported_filters is the
        // predicate the scan carries, and no projection= means it still reads every column.
        let base = base_schema();
        let state = events_session(&base);
        let consumer = DefaultSubstraitConsumer::new(TEST_EXTENSIONS.deref(), &state);
        let read = read_of(&base, named_table(), None, Some(2));

        let plan = from_read_rel(&consumer, &read).await.unwrap();

        assert_snapshot!(plan, @"TableScan: events, unsupported_filters=[events.keep_row]");
    }

    #[tokio::test]
    async fn named_table_read_projection_lands_in_scan_projection() {
        // A non-identity mask sets TableScan.projection and narrows projected_schema to match, in
        // the mask's order, rather than wrapping the scan in a Projection. Again the snapshot is
        // the assertion: it names the projected columns, in order, on the scan itself.
        let base = base_schema();
        let state = events_session(&base);
        let consumer = DefaultSubstraitConsumer::new(TEST_EXTENSIONS.deref(), &state);
        let read = read_of(&base, named_table(), Some(&[3, 1]), None);

        let plan = from_read_rel(&consumer, &read).await.unwrap();

        assert_snapshot!(plan, @"TableScan: events projection=[weight, region]");
    }
}
