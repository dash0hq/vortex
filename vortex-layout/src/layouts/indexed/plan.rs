// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Lowering an indexed layout into a scan plan, with each index it can read exposed to the scan.

use std::fmt;
use std::sync::Arc;

use vortex_array::ArrayRef;
use vortex_array::VortexSessionExecute;
use vortex_array::dtype::DType;
use vortex_error::VortexResult;
use vortex_expr::BoundExpression;
use vortex_mask::Mask;
use vortex_scan::plan::IndexClaim;
use vortex_scan::plan::IndexPartitions;
use vortex_scan::plan::IndexQuery;
use vortex_scan::plan::IndexedPlan;
use vortex_scan::plan::PlanIndex;
use vortex_scan::plan::PlanRef;
use vortex_session::VortexSession;

use crate::Layout;
use crate::layouts::indexed::IndexSpec;
use crate::layouts::indexed::Indexed;
use crate::layouts::indexed::index::IndexExactness;
use crate::layouts::indexed::index::IndexVTable;
use crate::lowering::slots_from_layout;

/// Plans the data and every index. An index whose kind the session does not know, or whose
/// stored dtype its kind no longer declares, is inert, as in the reader: the scan never reads it.
pub(super) fn new_plan(layout: &Layout<Indexed>) -> VortexResult<PlanRef> {
    let indexes = layout
        .indexes()
        .iter()
        .enumerate()
        .map(|(idx, spec)| {
            let Some(vtable) = spec.vtable() else {
                return Ok(None);
            };
            vtable.plan_index(PlanIndexArgs {
                spec,
                dtype: layout.dtype(),
                data_row_count: layout.row_count(),
                index_row_count: layout.children().child_row_count(idx + 1),
            })
        })
        .collect::<VortexResult<Vec<_>>>()?;
    Ok(IndexedPlan::from_slots(
        layout.dtype().clone(),
        layout.row_count(),
        slots_from_layout(&layout.to_layout()),
        indexes,
    )
    .into_plan())
}

/// What a kind needs to expose one of its indexes to a scan plan.
pub(crate) struct PlanIndexArgs<'a> {
    spec: &'a IndexSpec,
    /// The data child's dtype.
    dtype: &'a DType,
    data_row_count: u64,
    index_row_count: u64,
}

/// Exposes a spec as a `V` index, or `None` if its stored dtype is not what `V` now declares.
pub(crate) fn plan_index<V: IndexVTable>(
    vtable: Arc<V>,
    args: PlanIndexArgs<'_>,
) -> VortexResult<Option<Arc<dyn PlanIndex>>> {
    let options = vtable.deserialize_options(args.spec.options())?;
    let index_dtype = args.spec.index_dtype();
    if vtable.index_dtype(args.dtype, &options).as_ref() != Some(index_dtype) {
        return Ok(None);
    }
    let partitions = match args.spec.partitioning() {
        Some(partitioning) => IndexPartitions::new(
            partitioning.partition_len(),
            args.data_row_count,
            partitioning.index_ends().into(),
            partitioning.declined().clone(),
        ),
        None => IndexPartitions::single(args.data_row_count, args.index_row_count),
    };
    Ok(Some(Arc::new(TypedPlanIndex {
        vtable,
        options: Arc::new(options),
        dtype: args.dtype.clone(),
        index_dtype: index_dtype.clone(),
        partitions,
    })))
}

struct TypedPlanIndex<V: IndexVTable> {
    vtable: Arc<V>,
    options: Arc<V::Options>,
    dtype: DType,
    index_dtype: DType,
    partitions: IndexPartitions,
}

impl<V: IndexVTable> fmt::Debug for TypedPlanIndex<V> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PlanIndex")
            .field("kind", &self.vtable.id())
            .finish()
    }
}

impl<V: IndexVTable> PlanIndex for TypedPlanIndex<V> {
    fn partitions(&self) -> &IndexPartitions {
        &self.partitions
    }

    fn claim(&self, predicate: &BoundExpression) -> VortexResult<Option<IndexClaim>> {
        let Some(plan) =
            self.vtable
                .plan(predicate, &self.dtype, &self.index_dtype, &self.options)?
        else {
            return Ok(None);
        };
        Ok(Some(IndexClaim {
            exact: plan.exactness == IndexExactness::Exact,
            query: Arc::new(TypedIndexQuery {
                vtable: Arc::clone(&self.vtable),
                options: Arc::clone(&self.options),
                partitions: self.partitions.clone(),
                query: plan.query,
            }),
        }))
    }
}

struct TypedIndexQuery<V: IndexVTable> {
    vtable: Arc<V>,
    options: Arc<V::Options>,
    partitions: IndexPartitions,
    query: V::Query,
}

impl<V: IndexVTable> fmt::Debug for TypedIndexQuery<V> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("IndexQuery")
            .field("kind", &self.vtable.id())
            .finish()
    }
}

impl<V: IndexVTable> IndexQuery for TypedIndexQuery<V> {
    /// Decodes the partition's index rows as one chunk, which `decode` accepts for any
    /// contiguous run of rows, and resolves the query from it.
    fn resolve(
        &self,
        partition: usize,
        index_rows: ArrayRef,
        session: &VortexSession,
    ) -> VortexResult<Mask> {
        let mut ctx = session.create_execution_ctx();
        let chunks = if index_rows.is_empty() {
            Vec::new()
        } else {
            vec![Arc::new(self.vtable.decode(
                index_rows,
                &self.options,
                &mut ctx,
            )?)]
        };
        let rows = self.partitions.data_rows(partition);
        let len = rows.end - rows.start;
        self.vtable
            .resolve(&self.query, &chunks, len, &self.options, &mut ctx)?
            .mask_for(&(0..len))
    }
}
