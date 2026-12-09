// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Lowering an indexed layout into a scan plan, with each index it can read exposed to the scan.

use std::fmt;
use std::sync::Arc;

use parking_lot::RwLock;

use vortex_array::ArrayRef;
use vortex_array::VortexSessionExecute;
use vortex_array::dtype::DType;
use vortex_array::dtype::StructFields;
use vortex_buffer::BitBuffer;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure_eq;
use vortex_error::vortex_err;
use vortex_expr::BoundExpression;
use vortex_mask::Mask;
use vortex_scan::plan::IndexClaim;
use vortex_scan::plan::IndexPartitions;
use vortex_scan::plan::IndexQuery;
use vortex_scan::plan::IndexedPlan;
use vortex_scan::plan::PlanIndex;
use vortex_scan::plan::PlanRef;
use vortex_session::VortexSession;
use vortex_utils::aliases::hash_map::HashMap;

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
    Ok(Some(Arc::new(TypedPlanIndex(Arc::new(Loaded {
        vtable,
        options: Arc::new(options),
        dtype: args.dtype.clone(),
        index_dtype: index_dtype.clone(),
        partitions,
        chunks: RwLock::default(),
    })))))
}

/// One partition's decoded chunks.
type Chunks<V> = Arc<[Arc<<V as IndexVTable>::Chunk>]>;

/// A `V` index of one indexed layout, with the partitions a scan loaded so far.
struct Loaded<V: IndexVTable> {
    vtable: Arc<V>,
    options: Arc<V::Options>,
    dtype: DType,
    index_dtype: DType,
    partitions: IndexPartitions,
    /// Each loaded partition's decoded chunks, shared by every claim and projection.
    chunks: RwLock<HashMap<usize, Chunks<V>>>,
}

impl<V: IndexVTable> Loaded<V> {
    fn chunks(&self, partition: usize) -> VortexResult<Chunks<V>> {
        self.chunks
            .read()
            .get(&partition)
            .cloned()
            .ok_or_else(|| vortex_err!("Index partition {partition} was not loaded"))
    }
}

struct TypedPlanIndex<V: IndexVTable>(Arc<Loaded<V>>);

impl<V: IndexVTable> fmt::Debug for TypedPlanIndex<V> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PlanIndex")
            .field("kind", &self.0.vtable.id())
            .finish()
    }
}

impl<V: IndexVTable> PlanIndex for TypedPlanIndex<V> {
    fn partitions(&self) -> &IndexPartitions {
        &self.0.partitions
    }

    fn claim(&self, predicate: &BoundExpression) -> VortexResult<Option<IndexClaim>> {
        let index = &self.0;
        let Some(plan) =
            index
                .vtable
                .plan(predicate, &index.dtype, &index.index_dtype, &index.options)?
        else {
            return Ok(None);
        };
        Ok(Some(IndexClaim {
            exact: plan.exactness == IndexExactness::Exact,
            query: Arc::new(TypedIndexQuery {
                index: Arc::clone(index),
                query: plan.query,
            }),
        }))
    }

    fn projects(&self) -> bool {
        self.0.vtable.projects(&self.0.dtype, &self.0.options)
    }

    fn is_loaded(&self, partition: usize) -> bool {
        self.0.chunks.read().contains_key(&partition)
    }

    /// Decodes the partition's index rows as one chunk, which `decode` accepts for any
    /// contiguous run of rows.
    fn load(
        &self,
        partition: usize,
        index_rows: ArrayRef,
        session: &VortexSession,
    ) -> VortexResult<()> {
        let index = &self.0;
        let chunks: Chunks<V> = if index_rows.is_empty() {
            Arc::new([])
        } else {
            let mut ctx = session.create_execution_ctx();
            Arc::new([Arc::new(index.vtable.decode(
                index_rows,
                &index.options,
                &mut ctx,
            )?)])
        };
        index.chunks.write().entry(partition).or_insert(chunks);
        Ok(())
    }

    fn project(
        &self,
        partition: usize,
        rows: &Mask,
        fields: &StructFields,
        session: &VortexSession,
    ) -> VortexResult<Option<BitBuffer>> {
        let index = &self.0;
        let held = index.vtable.project(
            &index.chunks(partition)?,
            rows,
            fields,
            &index.options,
            &mut session.create_execution_ctx(),
        )?;
        if let Some(held) = &held {
            vortex_ensure_eq!(
                held.len(),
                fields.nfields(),
                "Index {} projected the wrong number of fields",
                index.vtable.id()
            );
        }
        Ok(held)
    }
}

struct TypedIndexQuery<V: IndexVTable> {
    index: Arc<Loaded<V>>,
    query: V::Query,
}

impl<V: IndexVTable> fmt::Debug for TypedIndexQuery<V> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("IndexQuery")
            .field("kind", &self.index.vtable.id())
            .finish()
    }
}

impl<V: IndexVTable> IndexQuery for TypedIndexQuery<V> {
    fn resolve(&self, partition: usize, session: &VortexSession) -> VortexResult<Mask> {
        let index = &self.index;
        let rows = index.partitions.data_rows(partition);
        let len = rows.end - rows.start;
        index
            .vtable
            .resolve(
                &self.query,
                &index.chunks(partition)?,
                len,
                &index.options,
                &mut session.create_execution_ctx(),
            )?
            .mask_for(&(0..len))
    }
}
