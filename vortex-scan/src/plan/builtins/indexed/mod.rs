// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Data read alongside locating indexes that can answer or prune predicates over it.

mod refute;

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::fmt;
use std::ops::Range;
use std::sync::Arc;

use parking_lot::Mutex;
use parking_lot::RwLock;
use roaring::RoaringBitmap;
use vortex_array::ArrayRef;
use vortex_array::Canonical;
use vortex_array::EmptyMetadata;
use vortex_array::IntoArray;
use vortex_array::arrays::BoolArray;
use vortex_array::dtype::DType;
use vortex_array::scalar_fn::builtin::boolean::Boolean;
use vortex_array::scalar_fn::builtin::operators::BooleanOperator;
use vortex_array::validity::Validity;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure_eq;
use vortex_expr::BoundExpression;
use vortex_functions::dynamic::DynamicExprUpdates;
use vortex_mask::Mask;
use vortex_session::VortexSession;
use vortex_session::registry::CachedId;
use vortex_utils::aliases::hash_map::HashMap;

pub use self::refute::Refute;
pub use self::refute::refute;
use self::refute::refuted;
use crate::execution::operators::OnceSource;
use crate::execution::operators::UNBOUNDED;
use crate::execution::operators::WholeSource;
use crate::execution::pipeline::Chain;
use crate::execution::pipeline::Compiler;
use crate::plan::Eval;
use crate::plan::EvalPlan;
use crate::plan::LazyPlanRef;
use crate::plan::Plan;
use crate::plan::PlanId;
use crate::plan::PlanParts;
use crate::plan::PlanRef;
use crate::plan::PlanSlots;
use crate::plan::PlanVTable;
use crate::plan::optimizer::PlanParentReduceRule;
use crate::plan::optimizer::PlanReduceRule;

const DATA: usize = 0;

/// Where each of an index's partitions lives, in the data and in the index child.
///
/// Partition `p` covers data rows `p * partition_len .. (p + 1) * partition_len`, the last one
/// clipped to the data's row count, and index-child rows `index_ends[p - 1] .. index_ends[p]`. A
/// partition whose builder declined holds no index rows and proves nothing about its data rows.
#[derive(Clone, Debug)]
pub struct IndexPartitions {
    partition_len: u64,
    data_row_count: u64,
    index_ends: Arc<[u64]>,
    declined: RoaringBitmap,
}

impl IndexPartitions {
    /// Partitions of `partition_len` data rows each, ending at `index_ends` in the index child.
    pub fn new(
        partition_len: u64,
        data_row_count: u64,
        index_ends: Arc<[u64]>,
        declined: RoaringBitmap,
    ) -> Self {
        Self {
            partition_len: partition_len.max(1),
            data_row_count,
            index_ends,
            declined,
        }
    }

    /// One partition spanning all `data_row_count` data rows and `index_row_count` index rows.
    pub fn single(data_row_count: u64, index_row_count: u64) -> Self {
        Self::new(
            data_row_count,
            data_row_count,
            Arc::new([index_row_count]),
            RoaringBitmap::new(),
        )
    }

    /// The partitions overlapping `rows` of the data.
    fn overlapping(&self, rows: &Range<u64>) -> Range<usize> {
        let count = self.index_ends.len();
        let clamp = |partition: u64| usize::try_from(partition).map_or(count, |p| p.min(count));
        let end = clamp(rows.end.div_ceil(self.partition_len));
        clamp(rows.start / self.partition_len).min(end)..end
    }

    /// The data rows of `partition`.
    pub fn data_rows(&self, partition: usize) -> Range<u64> {
        let start = partition as u64 * self.partition_len;
        start..(start + self.partition_len).min(self.data_row_count)
    }

    /// The index-child rows of `partition`.
    pub fn index_rows(&self, partition: usize) -> Range<u64> {
        let start = partition
            .checked_sub(1)
            .map_or(0, |prev| self.index_ends[prev]);
        start..self.index_ends[partition]
    }

    fn is_declined(&self, partition: usize) -> bool {
        u32::try_from(partition).is_ok_and(|partition| self.declined.contains(partition))
    }

    /// Whether every partition overlapping `rows` was built.
    fn covers(&self, rows: &Range<u64>) -> bool {
        !self
            .overlapping(rows)
            .any(|partition| self.is_declined(partition))
    }
}

/// One index of an [`Indexed`] plan, as the layout storing it exposes it to a scan.
pub trait PlanIndex: fmt::Debug + Send + Sync + 'static {
    /// Where the index's partitions live.
    fn partitions(&self) -> &IndexPartitions;

    /// The index's claim on `predicate`, a boolean expression over the data, or `None` when it
    /// cannot answer it. `None` is always safe: the data answers it.
    fn claim(&self, predicate: &BoundExpression) -> VortexResult<Option<IndexClaim>>;
}

/// What an index can tell about one predicate.
pub struct IndexClaim {
    /// Whether the rows the index locates are exactly the rows the predicate is true for. A
    /// claim that is not exact locates a superset of them, so it only proves the rest false.
    pub exact: bool,
    /// Answers the predicate for one partition at a time.
    pub query: Arc<dyn IndexQuery>,
}

/// Answers one claimed predicate from an index's content.
pub trait IndexQuery: fmt::Debug + Send + Sync + 'static {
    /// The rows of `partition` the index locates, one bit per data row of the partition, from
    /// all of the partition's rows of the index child, in the index child's dtype.
    fn resolve(
        &self,
        partition: usize,
        index_rows: ArrayRef,
        session: &VortexSession,
    ) -> VortexResult<Mask>;
}

/// One index's claim on one predicate, with the answers of the partitions probed so far.
struct Claim {
    /// The index child's slot.
    slot: usize,
    exact: bool,
    partitions: IndexPartitions,
    query: Arc<dyn IndexQuery>,
    /// Each probed partition's answer, shared by every plan derived from one indexed plan and
    /// every execution of them, so a partition is probed once per file.
    probes: RwLock<HashMap<usize, Mask>>,
}

impl fmt::Debug for Claim {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Claim")
            .field("slot", &self.slot)
            .field("exact", &self.exact)
            .field("probed", &self.probes.read().len())
            .finish()
    }
}

impl Claim {
    /// The claim's answer over `rows`: the probed partitions' answers, `fill` elsewhere.
    fn mask(
        &self,
        rows: &Range<u64>,
        fill: bool,
        map: impl Fn(Mask) -> Mask,
    ) -> VortexResult<Mask> {
        let probes = self.probes.read();
        let parts = self
            .partitions
            .overlapping(rows)
            .map(|partition| {
                let data = self.partitions.data_rows(partition);
                let local = offsets(
                    &data.start,
                    rows.start.max(data.start)..rows.end.min(data.end),
                )?;
                Ok(match probes.get(&partition) {
                    Some(probe) if !self.partitions.is_declined(partition) => {
                        map(probe.slice(local))
                    }
                    _ => Mask::new(local.end - local.start, fill),
                })
            })
            .collect::<VortexResult<Vec<_>>>()?;
        Mask::concat(parts.iter())
    }
}

/// `rows`, offsets from `origin`.
fn offsets(origin: &u64, rows: Range<u64>) -> VortexResult<Range<usize>> {
    Ok(usize::try_from(rows.start - origin)?..usize::try_from(rows.end - origin)?)
}

/// The claims on one predicate.
#[derive(Clone, Debug)]
struct Claims {
    /// An exact claim, which answers the predicate itself where every partition was built.
    exact: Option<Arc<Claim>>,
    /// Every claim, each proving the rows it does not locate false.
    pruning: Vec<Arc<Claim>>,
}

/// The indexes of an indexed plan and their claims, shared by every plan derived from it.
struct Indexes {
    /// The index in slot `i + 1`, or `None` for one the scan cannot read, such as a kind the
    /// session does not know. Such an index is never read.
    indexes: Vec<Option<Arc<dyn PlanIndex>>>,
    /// The claims on each predicate seen so far; `None` when no index claims it.
    claims: Mutex<HashMap<BoundExpression, Option<Claims>>>,
}

impl fmt::Debug for Indexes {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Indexes")
            .field("indexes", &self.indexes)
            .finish()
    }
}

impl Indexes {
    /// The claims on `predicate`, planned once per predicate.
    fn claims(&self, predicate: &BoundExpression) -> VortexResult<Option<Claims>> {
        let mut claims = self.claims.lock();
        if let Some(cached) = claims.get(predicate) {
            return Ok(cached.clone());
        }
        let planned = self.plan_claims(predicate)?;
        claims.insert(predicate.clone(), planned.clone());
        Ok(planned)
    }

    fn plan_claims(&self, predicate: &BoundExpression) -> VortexResult<Option<Claims>> {
        // A claim's answers are kept, which would go stale once a dynamic value moves.
        if DynamicExprUpdates::new(predicate).is_some() {
            return Ok(None);
        }
        if let Some(claims) = self.plan_direct_claims(predicate)? {
            return Ok(Some(claims));
        }
        // A scan evaluates the conjuncts that read one column together as one `AND`, which no
        // index claims as a whole. Each conjunct an index claims still proves rows false.
        let Some(members) = and_members(predicate) else {
            return Ok(None);
        };
        let mut pruning = Vec::new();
        for member in members {
            if let Some(claims) = self.plan_claims(member)? {
                pruning.extend(claims.pruning);
            }
        }
        Ok((!pruning.is_empty()).then_some(Claims {
            exact: None,
            pruning,
        }))
    }

    fn plan_direct_claims(&self, predicate: &BoundExpression) -> VortexResult<Option<Claims>> {
        let mut exact = None;
        let mut pruning = Vec::new();
        for (idx, index) in self.indexes.iter().enumerate() {
            let Some(index) = index else {
                continue;
            };
            let Some(claim) = index.claim(predicate)? else {
                continue;
            };
            let claim = Arc::new(Claim {
                slot: idx + 1,
                exact: claim.exact,
                partitions: index.partitions().clone(),
                query: claim.query,
                probes: RwLock::default(),
            });
            if claim.exact {
                if claim.partitions.declined.is_empty() {
                    // Nothing can sharpen an exact answer over every row.
                    return Ok(Some(Claims {
                        exact: Some(Arc::clone(&claim)),
                        pruning: vec![claim],
                    }));
                }
                // Declined partitions leave gaps that only the other claims can prune.
                exact.get_or_insert_with(|| Arc::clone(&claim));
            }
            pruning.push(claim);
        }
        Ok((!pruning.is_empty()).then_some(Claims { exact, pruning }))
    }
}

/// The operands of `expression` when it is a boolean `AND`.
fn and_members(expression: &BoundExpression) -> Option<&[BoundExpression]> {
    expression
        .as_scalar()
        .and_then(|scalar_fn| scalar_fn.as_opt::<Boolean>())
        .is_some_and(|operator| *operator == BooleanOperator::And)
        .then(|| expression.children())
}

/// What an indexed plan produces.
#[derive(Clone, Debug)]
enum Mode {
    /// Its data.
    Data,
    /// A pruning proof, true for the rows some claim proves false.
    Prune(Arc<[Arc<Claim>]>),
    /// A predicate the claim answers exactly, evaluated over the data where it cannot.
    Filter(Arc<Claim>),
}

/// Indexed-plan-specific data.
#[derive(Clone, Debug)]
pub struct IndexedData {
    indexes: Arc<Indexes>,
    mode: Mode,
}

/// Reads data alongside locating indexes over it.
///
/// Its slots are `[data, index...]`. A predicate over it that an index claims rewrites it into
/// a plan answering the predicate from the index: `refute(predicate)`, the pruning proof a filter
/// plans for each conjunct, becomes a plan with no data slot that probes every claiming index,
/// and a non-nullable predicate an index answers exactly becomes a plan that probes that index
/// and evaluates the predicate over the data only where a partition declined. Probes read whole
/// index partitions and keep their answers, so each partition is probed once per file. A plan
/// that reads the data is optimized to its data alone.
#[derive(Clone, Debug)]
pub struct Indexed;

/// A plan that pairs data with its indexes, or answers a predicate from them.
pub type IndexedPlan = Plan<Indexed>;

impl IndexedPlan {
    /// Pairs the data in slot 0 with the index in each later slot, `indexes[i]` in slot `i + 1`.
    pub fn from_slots(
        dtype: DType,
        row_count: u64,
        slots: PlanSlots,
        indexes: Vec<Option<Arc<dyn PlanIndex>>>,
    ) -> Self {
        PlanParts {
            vtable: Indexed,
            dtype,
            row_count,
            slots,
            data: IndexedData {
                indexes: Arc::new(Indexes {
                    indexes,
                    claims: Mutex::default(),
                }),
                mode: Mode::Data,
            },
        }
        .into_typed()
    }

    /// Returns whether this plan proves rows false from its indexes.
    pub fn is_pruning(&self) -> bool {
        matches!(self.data().mode, Mode::Prune(_))
    }

    fn with_mode(&self, dtype: DType, data: Option<PlanRef>, mode: Mode) -> Self {
        let slots = std::iter::once(data.map(LazyPlanRef::ready))
            .chain(self.slots().iter().skip(1).cloned())
            .collect();
        PlanParts {
            vtable: Indexed,
            dtype,
            row_count: self.row_count(),
            slots,
            data: IndexedData {
                indexes: Arc::clone(&self.data().indexes),
                mode,
            },
        }
        .into_typed()
    }
}

impl PlanVTable for Indexed {
    type PlanData = IndexedData;
    type Metadata = EmptyMetadata;

    fn id(&self) -> PlanId {
        static ID: CachedId = CachedId::new("vortex.plan.indexed");
        *ID
    }

    fn fmt(plan: &Plan<Self>, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &plan.data().mode {
            Mode::Data => Ok(()),
            Mode::Prune(claims) => {
                let slots = claims.iter().map(|claim| claim.slot.to_string());
                write!(
                    formatter,
                    " prune=[{}]",
                    slots.collect::<Vec<_>>().join(", ")
                )
            }
            Mode::Filter(claim) => write!(formatter, " filter={}", claim.slot),
        }
    }

    fn metadata(_plan: &Plan<Self>) -> Option<Self::Metadata> {
        None
    }

    fn with_slots(
        plan: &Plan<Self>,
        slots: &PlanSlots,
        data: &mut Self::PlanData,
    ) -> VortexResult<()> {
        slots.check_len("Indexed", 1 + data.indexes.indexes.len())?;
        match (&data.mode, slots.get(DATA)?) {
            (Mode::Prune(_), None) => Ok(()),
            (Mode::Prune(_), Some(_)) => vortex_bail!("Indexed pruning plan has a data child"),
            (_, None) => vortex_bail!("Indexed plan has no data child"),
            (_, Some(child)) => {
                if child.dtype() != plan.dtype() || child.row_count() != plan.row_count() {
                    vortex_bail!("Indexed data child shape does not match the plan output");
                }
                Ok(())
            }
        }
    }

    fn slot_name(plan: &Plan<Self>, slot: usize) -> Cow<'_, str> {
        match (slot, &plan.data().mode) {
            (DATA, Mode::Filter(_)) => Cow::Borrowed("fallback"),
            (DATA, _) => Cow::Borrowed("data"),
            _ => Cow::Owned(format!("index[{}]", slot - 1)),
        }
    }

    /// A data plan compiles as its data. A pruning plan, and a filter plan over partitions that
    /// were all built, read the partitions of the claimed indexes no earlier execution probed,
    /// probe them, keep the answers, and emit them over the selected rows. A filter plan over a
    /// declined partition compiles its fallback evaluation of the data instead.
    fn compile(
        plan: &Plan<Self>,
        rows: Range<u64>,
        mask: &Mask,
        compiler: &mut Compiler<'_>,
    ) -> VortexResult<Option<Chain>> {
        match &plan.data().mode {
            Mode::Data => compiler.compile(&plan.slot_required(DATA)?, rows, mask),
            Mode::Filter(claim) if !claim.partitions.covers(&rows) => {
                compiler.compile(&plan.slot_required(DATA)?, rows, mask)
            }
            Mode::Filter(claim) => {
                let probed = Arc::clone(claim);
                let dtype = plan.dtype().clone();
                compile_probes(
                    plan,
                    std::slice::from_ref(claim),
                    rows.clone(),
                    mask,
                    compiler,
                    move |selection| emit(&dtype, probed.mask(&rows, false, |m| m)?, &selection),
                )
            }
            Mode::Prune(claims) => {
                let probed = Arc::clone(claims);
                let dtype = plan.dtype().clone();
                compile_probes(
                    plan,
                    claims,
                    rows.clone(),
                    mask,
                    compiler,
                    move |selection| {
                        let mut refuted = Mask::new_false(usize::try_from(rows.end - rows.start)?);
                        for claim in probed.iter() {
                            refuted = refuted | &claim.mask(&rows, false, |probe| !probe)?;
                        }
                        emit(&dtype, refuted, &selection)
                    },
                )
            }
        }
    }
}

/// `values`, one per row, as an array of `dtype` holding only the rows `selection` selects.
fn emit(dtype: &DType, values: Mask, selection: &Mask) -> VortexResult<ArrayRef> {
    let validity = if dtype.is_nullable() {
        Validity::AllValid
    } else {
        Validity::NonNullable
    };
    let array = BoolArray::try_new(values.into_bit_buffer(), validity)?.into_array();
    if selection.all_true() {
        return Ok(array);
    }
    array.filter(selection.clone())
}

/// The partitions of one index child that the claims reading it still need probed.
struct Read {
    slot: usize,
    dtype: DType,
    /// Each partition, its index-child rows and the claims probing it, in partition order.
    partitions: Vec<(usize, Range<u64>, Vec<Arc<Claim>>)>,
    /// Whether a chain reads the partitions, which it does unless they hold no index rows.
    compiled: bool,
}

/// Compiles the probes `claims` still need over `rows` under `mask`, then emits what `finish`
/// makes of the kept answers, given the selection.
fn compile_probes(
    plan: &IndexedPlan,
    claims: &[Arc<Claim>],
    rows: Range<u64>,
    mask: &Mask,
    compiler: &mut Compiler<'_>,
    finish: impl FnOnce(Mask) -> VortexResult<ArrayRef> + Send + 'static,
) -> VortexResult<Option<Chain>> {
    if mask.all_false() {
        return Ok(None);
    }
    let mut needed: BTreeMap<usize, BTreeMap<usize, Vec<Arc<Claim>>>> = BTreeMap::new();
    for claim in claims {
        let probes = claim.probes.read();
        for partition in claim.partitions.overlapping(&rows) {
            if claim.partitions.is_declined(partition) || probes.contains_key(&partition) {
                continue;
            }
            let data = claim.partitions.data_rows(partition);
            let selected = offsets(
                &rows.start,
                rows.start.max(data.start)..rows.end.min(data.end),
            )?;
            if mask.slice(selected).all_false() {
                continue;
            }
            needed
                .entry(claim.slot)
                .or_default()
                .entry(partition)
                .or_default()
                .push(Arc::clone(claim));
        }
    }

    let selection = mask.clone();
    if needed.is_empty() {
        return Ok(Some(Chain::new(OnceSource::new(finish(selection)?))));
    }

    let mut reads = Vec::with_capacity(needed.len());
    let mut chains = Vec::new();
    let mut dtypes = Vec::new();
    for (slot, partitions) in needed {
        let index = plan.slot_required(slot)?;
        let partitions = partitions
            .into_iter()
            .map(|(partition, claims)| {
                let rows = claims[0].partitions.index_rows(partition);
                (partition, rows, claims)
            })
            .collect::<Vec<_>>();
        let start = partitions.first().map_or(0, |(_, rows, _)| rows.start);
        let end = partitions.last().map_or(0, |(_, rows, _)| rows.end);
        let mut compiled = false;
        if start < end {
            let mut selected = Vec::with_capacity(partitions.len());
            for (_, rows, _) in &partitions {
                let rows = offsets(&start, rows.clone())?;
                selected.push((rows.start, rows.end));
            }
            let span = Mask::from_slices(usize::try_from(end - start)?, selected);
            if let Some(chain) = compiler.compile(&index, start..end, &span)? {
                chains.push(chain);
                dtypes.push(index.dtype().clone());
                compiled = true;
            }
        }
        reads.push(Read {
            slot,
            dtype: index.dtype().clone(),
            partitions,
            compiled,
        });
    }

    let source = WholeSource::new_many(dtypes, move |wholes, cx| {
        let mut wholes = wholes.into_iter();
        for read in reads {
            let whole = match read.compiled {
                true => wholes.next(),
                false => None,
            };
            let mut offset = 0;
            for (partition, rows, claims) in read.partitions {
                let len = usize::try_from(rows.end - rows.start)?;
                let index_rows = match &whole {
                    Some(whole) => whole.slice(offset..offset + len)?,
                    None => Canonical::try_empty(&read.dtype)?.into_array(),
                };
                offset += len;
                for claim in claims {
                    let answer =
                        claim
                            .query
                            .resolve(partition, index_rows.clone(), cx.session())?;
                    let data = claim.partitions.data_rows(partition);
                    vortex_ensure_eq!(
                        answer.len() as u64,
                        data.end - data.start,
                        "Index in slot {} answered partition {partition} with the wrong length",
                        read.slot
                    );
                    claim.probes.write().entry(partition).or_insert(answer);
                }
            }
        }
        finish(selection)
    });
    Ok(Some(compiler.join_with(chains, |_| UNBOUNDED, source)))
}

/// Rewrites a predicate over an indexed data plan into a plan answering it from the indexes.
#[derive(Debug)]
pub(crate) struct ExpressionIndexedRule;

impl PlanParentReduceRule<Indexed> for ExpressionIndexedRule {
    type Parent = Eval;

    fn reduce_parent(
        &self,
        child: &IndexedPlan,
        parent: &Plan<Eval>,
        _child_idx: usize,
        _session: &VortexSession,
    ) -> VortexResult<Option<PlanRef>> {
        if !matches!(child.data().mode, Mode::Data) {
            return Ok(None);
        }
        let expression = parent.expression();
        if let Some(predicate) = refuted(expression) {
            let Some(claims) = child.data().indexes.claims(predicate)? else {
                return Ok(None);
            };
            let mode = Mode::Prune(claims.pruning.into());
            return Ok(Some(
                child
                    .with_mode(expression.dtype().clone(), None, mode)
                    .into_plan(),
            ));
        }
        // Null rows are false in an index's answer, so only a predicate without nulls is exact.
        if !expression.dtype().is_boolean() || expression.dtype().is_nullable() {
            return Ok(None);
        }
        let Some(exact) = child
            .data()
            .indexes
            .claims(expression)?
            .and_then(|claims| claims.exact)
        else {
            return Ok(None);
        };
        let fallback = EvalPlan::try_new(expression.clone(), child.slot_required(DATA)?)?;
        Ok(Some(
            child
                .with_mode(
                    expression.dtype().clone(),
                    Some(fallback.into_plan()),
                    Mode::Filter(exact),
                )
                .into_plan(),
        ))
    }
}

/// Replaces an indexed data plan by its data: a scan reads the data through it and never its
/// indexes, which only the plans answering predicates read.
#[derive(Debug)]
pub(crate) struct IndexedDataRule;

impl PlanReduceRule<Indexed> for IndexedDataRule {
    fn reduce(
        &self,
        plan: &IndexedPlan,
        _session: &VortexSession,
    ) -> VortexResult<Option<PlanRef>> {
        match plan.data().mode {
            Mode::Data => plan.slot(DATA),
            _ => Ok(None),
        }
    }
}
