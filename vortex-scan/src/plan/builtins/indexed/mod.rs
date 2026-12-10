// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Data read alongside locating indexes that can answer or prune predicates over it.

mod refute;

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::collections::BTreeSet;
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
use vortex_array::dtype::Nullability;
use vortex_array::dtype::StructFields;
use vortex_array::scalar::Scalar;
use vortex_array::scalar_fn::builtin::boolean::Boolean;
use vortex_array::scalar_fn::builtin::get_item::GetItem;
use vortex_array::scalar_fn::builtin::operators::BooleanOperator;
use vortex_array::validity::Validity;
use vortex_buffer::BitBuffer;
use vortex_buffer::BitBufferMut;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure_eq;
use vortex_expr::BoundExpression;
use vortex_expr::get_item;
use vortex_expr::is_not_null;
use vortex_expr::lit;
use vortex_expr::mask;
use vortex_expr::pack;
use vortex_expr::root;
use vortex_functions::dynamic::DynamicExprUpdates;
use vortex_functions::select::Select;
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
use crate::plan::optimize;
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
///
/// A scan loads an index a partition at a time, from all of the partition's rows of the index
/// child, and the index keeps what it loaded for every later claim and projection.
pub trait PlanIndex: fmt::Debug + Send + Sync + 'static {
    /// Where the index's partitions live.
    fn partitions(&self) -> &IndexPartitions;

    /// The index's claim on `predicate`, a boolean expression over the data, or `None` when it
    /// cannot answer it. `None` is always safe: the data answers it.
    fn claim(&self, predicate: &BoundExpression) -> VortexResult<Option<IndexClaim>>;

    /// Whether [`project`](Self::project) can tell which fields of a struct the rows hold, so a
    /// scan loads the index before it reads the data.
    fn projects(&self) -> bool {
        false
    }

    /// Whether `partition` was loaded.
    fn is_loaded(&self, partition: usize) -> bool;

    /// Loads `partition` from all of its rows of the index child, in the index child's dtype.
    fn load(
        &self,
        partition: usize,
        index_rows: ArrayRef,
        session: &VortexSession,
    ) -> VortexResult<()>;

    /// The fields of `fields` that the rows of `partition` set in `rows` may hold, one bit per
    /// field, or `None` to read every field. `rows` has one bit per data row of the partition,
    /// which was loaded.
    fn project(
        &self,
        partition: usize,
        rows: &Mask,
        fields: &StructFields,
        session: &VortexSession,
    ) -> VortexResult<Option<BitBuffer>> {
        let _ = (partition, rows, fields, session);
        Ok(None)
    }
}

/// What an index can tell about one predicate.
pub struct IndexClaim {
    /// Whether the rows the index locates are exactly the rows the predicate is true for. A
    /// claim that is not exact locates a superset of them, so it only proves the rest false.
    pub exact: bool,
    /// Answers the predicate for one partition at a time.
    pub query: Arc<dyn IndexQuery>,
}

/// Answers one claimed predicate from an index's loaded partitions.
pub trait IndexQuery: fmt::Debug + Send + Sync + 'static {
    /// The rows of the loaded `partition` the index locates, one bit per data row of the
    /// partition.
    fn resolve(&self, partition: usize, session: &VortexSession) -> VortexResult<Mask>;
}

/// One index's claim on one predicate, with the answers of the partitions resolved so far.
struct Claim {
    /// The index child's slot.
    slot: usize,
    exact: bool,
    index: Arc<dyn PlanIndex>,
    query: Arc<dyn IndexQuery>,
    /// Each resolved partition's answer, shared by every plan derived from one indexed plan.
    answers: RwLock<HashMap<usize, Mask>>,
}

impl fmt::Debug for Claim {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Claim")
            .field("slot", &self.slot)
            .field("exact", &self.exact)
            .field("resolved", &self.answers.read().len())
            .finish()
    }
}

impl Claim {
    fn partitions(&self) -> &IndexPartitions {
        self.index.partitions()
    }

    /// The answer of a built and loaded `partition`, resolved once.
    fn answer(&self, partition: usize, session: &VortexSession) -> VortexResult<Option<Mask>> {
        if self.partitions().is_declined(partition) || !self.index.is_loaded(partition) {
            return Ok(None);
        }
        if let Some(answer) = self.answers.read().get(&partition) {
            return Ok(Some(answer.clone()));
        }
        let answer = self.query.resolve(partition, session)?;
        let data = self.partitions().data_rows(partition);
        vortex_ensure_eq!(
            answer.len() as u64,
            data.end - data.start,
            "Index in slot {} answered partition {partition} with the wrong length",
            self.slot
        );
        self.answers
            .write()
            .entry(partition)
            .or_insert_with(|| answer.clone());
        Ok(Some(answer))
    }

    /// The claim's answer over `rows`: the loaded partitions' answers, `fill` elsewhere.
    fn mask(
        &self,
        rows: &Range<u64>,
        fill: bool,
        map: impl Fn(Mask) -> Mask,
        session: &VortexSession,
    ) -> VortexResult<Mask> {
        let parts = self
            .partitions()
            .overlapping(rows)
            .map(|partition| {
                let data = self.partitions().data_rows(partition);
                let local = offsets(
                    &data.start,
                    rows.start.max(data.start)..rows.end.min(data.end),
                )?;
                Ok(match self.answer(partition, session)? {
                    Some(answer) => map(answer.slice(local)),
                    None => Mask::new(local.end - local.start, fill),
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
    /// The plan reading only the fields set in the key, with the rest filled with nulls.
    narrowed: Mutex<HashMap<Vec<usize>, PlanRef>>,
}

impl fmt::Debug for Indexes {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Indexes")
            .field("indexes", &self.indexes)
            .finish()
    }
}

impl Indexes {
    /// The indexes that can narrow a projection, with their slots.
    fn projecting(&self) -> impl Iterator<Item = (usize, &Arc<dyn PlanIndex>)> {
        self.indexes
            .iter()
            .enumerate()
            .filter_map(|(idx, index)| Some((idx + 1, index.as_ref()?)))
            .filter(|(_, index)| index.projects())
    }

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
                index: Arc::clone(index),
                query: claim.query,
                answers: RwLock::default(),
            });
            if claim.exact {
                if claim.partitions().declined.is_empty() {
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

    /// The fields of `fields` that the rows `mask` selects of `rows` may hold, from the first
    /// projecting index that answers for every overlapping partition, or `None` to read every
    /// field. Non-nullable fields are always held.
    fn held_fields(
        &self,
        fields: &StructFields,
        rows: &Range<u64>,
        mask: &Mask,
        session: &VortexSession,
    ) -> VortexResult<Option<BitBuffer>> {
        'indexes: for (_, index) in self.projecting() {
            let partitions = index.partitions();
            let mut held = BitBufferMut::new_unset(fields.nfields());
            for (field, dtype) in fields.fields().enumerate() {
                if !dtype.is_nullable() {
                    held.set(field);
                }
            }
            for partition in partitions.overlapping(rows) {
                let data = partitions.data_rows(partition);
                let overlap = rows.start.max(data.start)..rows.end.min(data.end);
                let selected = mask.slice(offsets(&rows.start, overlap.clone())?);
                if selected.all_false() {
                    continue;
                }
                if partitions.is_declined(partition) || !index.is_loaded(partition) {
                    continue 'indexes;
                }
                let local = offsets(&data.start, overlap)?;
                let partition_rows = Mask::concat(
                    [
                        Mask::new_false(local.start),
                        selected,
                        Mask::new_false(usize::try_from(data.end - data.start)? - local.end),
                    ]
                    .iter(),
                )?;
                let Some(partition_held) =
                    index.project(partition, &partition_rows, fields, session)?
                else {
                    continue 'indexes;
                };
                for field in partition_held.set_indices() {
                    held.set(field);
                }
            }
            return Ok(Some(held.freeze()));
        }
        Ok(None)
    }

    /// The plan reading only the `held` fields of `data`, `dtype`, filling the rest with nulls.
    fn narrowed(
        &self,
        dtype: &DType,
        fields: &StructFields,
        held: &BitBuffer,
        data: PlanRef,
        session: &VortexSession,
    ) -> VortexResult<PlanRef> {
        let key = held.set_indices().collect::<Vec<_>>();
        if let Some(plan) = self.narrowed.lock().get(&key) {
            return Ok(plan.clone());
        }
        let packed = pack(
            fields.names().iter().zip(fields.fields()).enumerate().map(
                |(field, (name, field_dtype))| {
                    let value = if held.value(field) {
                        get_item(name.clone(), root())
                    } else {
                        lit(Scalar::null(field_dtype))
                    };
                    (name.clone(), value)
                },
            ),
            Nullability::NonNullable,
        );
        let expression = if dtype.is_nullable() {
            mask(packed, is_not_null(root()))
        } else {
            packed
        };
        let plan = optimize(
            EvalPlan::try_new(expression.bind(dtype)?, data)?.into_plan(),
            session,
        )?;
        vortex_ensure_eq!(plan.dtype(), dtype, "Narrowed projection changed the dtype");
        self.narrowed.lock().insert(key, plan.clone());
        Ok(plan)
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

/// Whether `expression` reads its whole scope somewhere, rather than only through `get_item` or
/// `select`, which read just the fields they name.
fn reads_whole_root(expression: &BoundExpression) -> bool {
    expression.is_root()
        || (!expression.is::<GetItem>()
            && !expression.is::<Select>()
            && expression.children().iter().any(reads_whole_root))
}

/// What an indexed plan produces.
#[derive(Clone, Debug)]
enum Mode {
    /// Its data, reading only the fields a projecting index says the selected rows hold.
    Data,
    /// A pruning proof, true for the rows some claim proves false.
    Prune(Arc<[Arc<Claim>]>),
    /// A predicate the claim answers exactly, evaluated over the data where it cannot.
    Filter(Arc<Claim>),
    /// Nothing, as a pruning proof that proves no row false, after loading the partitions the
    /// projecting indexes need to narrow a projection of the selected rows.
    Probe,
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
/// and evaluates the predicate over the data only where a partition declined. Probes load whole
/// index partitions, which the indexes keep, so each partition is read once per file.
///
/// A plan reading its data is optimized to its data alone, unless an index can tell which fields
/// of a struct the selected rows hold: such a plan reads only those fields and fills the rest
/// with nulls, once a probe plan from [`probe_plans`] loaded the partitions it needs.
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
                    narrowed: Mutex::default(),
                }),
                mode: Mode::Data,
            },
        }
        .into_typed()
    }

    /// Returns whether this plan proves rows false from its indexes, or loads them to narrow a
    /// projection.
    pub fn is_pruning(&self) -> bool {
        matches!(self.data().mode, Mode::Prune(_) | Mode::Probe)
    }

    /// Whether this plan reads its data and an index can narrow which fields it reads.
    fn narrows(&self) -> bool {
        matches!(self.data().mode, Mode::Data)
            && self.dtype().is_struct()
            && self.data().indexes.projecting().next().is_some()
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

/// The plans that load what the narrowing indexed plans in `projection` need, each over the
/// rows of `projection`, for a scan to run with its pruning plans before it compiles any
/// projection. Indexed plans over another row domain, such as one chunk of a concatenation, are
/// not probed, so they read every field. `worth` gets each narrowing plan's data and its probe,
/// and an indexed plan whose probe it rejects is not probed either.
pub(crate) fn probe_plans(
    projection: &PlanRef,
    worth: &dyn Fn(&PlanRef, &PlanRef) -> VortexResult<bool>,
) -> VortexResult<Vec<PlanRef>> {
    fn walk(
        plan: &PlanRef,
        row_count: u64,
        worth: &dyn Fn(&PlanRef, &PlanRef) -> VortexResult<bool>,
        probes: &mut Vec<PlanRef>,
    ) -> VortexResult<()> {
        if let Some(indexed) = plan.as_opt::<Indexed>()
            && indexed.narrows()
        {
            let dtype = DType::Bool(Nullability::NonNullable);
            let probe = indexed.with_mode(dtype, None, Mode::Probe).into_plan();
            if worth(&indexed.slot_required(DATA)?, &probe)? {
                probes.push(probe);
            }
            return Ok(());
        }
        for child in plan.children() {
            let child = child?;
            if child.row_count() == row_count {
                walk(child, row_count, worth, probes)?;
            }
        }
        Ok(())
    }
    let mut probes = Vec::new();
    walk(projection, projection.row_count(), worth, &mut probes)?;
    Ok(probes)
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
            Mode::Probe => write!(formatter, " probe"),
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
            (Mode::Prune(_) | Mode::Probe, None) => Ok(()),
            (Mode::Prune(_) | Mode::Probe, Some(_)) => {
                vortex_bail!("Indexed pruning plan has a data child")
            }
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

    /// A data plan compiles as its data, narrowed to the fields its loaded projecting index says
    /// the selected rows hold. A pruning, probe or filter plan over partitions that were all
    /// built reads the partitions of its indexes no earlier execution loaded, loads them, and
    /// emits its answer over the selected rows. A filter plan over a declined partition compiles
    /// its fallback evaluation of the data instead.
    fn compile(
        plan: &Plan<Self>,
        rows: Range<u64>,
        mask: &Mask,
        compiler: &mut Compiler<'_>,
    ) -> VortexResult<Option<Chain>> {
        let indexes = &plan.data().indexes;
        match &plan.data().mode {
            Mode::Data => {
                let data = plan.slot_required(DATA)?;
                if plan.narrows()
                    && let Some(fields) = plan.dtype().as_struct_fields_opt()
                    && let Some(held) =
                        indexes.held_fields(fields, &rows, mask, compiler.session())?
                    && held.true_count() < fields.nfields()
                {
                    let narrowed =
                        indexes.narrowed(plan.dtype(), fields, &held, data, compiler.session())?;
                    return compiler.compile(&narrowed, rows, mask);
                }
                compiler.compile(&data, rows, mask)
            }
            Mode::Filter(claim) if !claim.partitions().covers(&rows) => {
                compiler.compile(&plan.slot_required(DATA)?, rows, mask)
            }
            Mode::Filter(claim) => {
                let mut loads = Loads::default();
                loads.add(claim.slot, &claim.index, &rows, mask)?;
                let claim = Arc::clone(claim);
                let dtype = plan.dtype().clone();
                loads.compile(plan, mask, compiler, move |selection, session| {
                    emit(
                        &dtype,
                        claim.mask(&rows, false, |m| m, session)?,
                        &selection,
                    )
                })
            }
            Mode::Prune(claims) => {
                let mut loads = Loads::default();
                for claim in claims.iter() {
                    loads.add(claim.slot, &claim.index, &rows, mask)?;
                }
                let claims = Arc::clone(claims);
                let dtype = plan.dtype().clone();
                loads.compile(plan, mask, compiler, move |selection, session| {
                    let mut refuted = Mask::new_false(usize::try_from(rows.end - rows.start)?);
                    for claim in claims.iter() {
                        refuted = refuted | &claim.mask(&rows, false, |probe| !probe, session)?;
                    }
                    emit(&dtype, refuted, &selection)
                })
            }
            Mode::Probe => {
                let mut loads = Loads::default();
                for (slot, index) in indexes.projecting() {
                    loads.add(slot, index, &rows, mask)?;
                }
                let dtype = plan.dtype().clone();
                loads.compile(plan, mask, compiler, move |selection, _| {
                    emit(&dtype, Mask::new_false(selection.len()), &selection)
                })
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

/// The partitions of each index child that a plan needs loaded and no execution loaded yet.
#[derive(Default)]
struct Loads {
    /// For each index child's slot, its index and the partitions to load.
    slots: BTreeMap<usize, (Arc<dyn PlanIndex>, BTreeSet<usize>)>,
}

impl Loads {
    /// Adds the partitions of `index`, in `slot`, holding rows `mask` selects of `rows`.
    fn add(
        &mut self,
        slot: usize,
        index: &Arc<dyn PlanIndex>,
        rows: &Range<u64>,
        mask: &Mask,
    ) -> VortexResult<()> {
        let partitions = index.partitions();
        for partition in partitions.overlapping(rows) {
            if partitions.is_declined(partition) || index.is_loaded(partition) {
                continue;
            }
            let data = partitions.data_rows(partition);
            let selected = offsets(
                &rows.start,
                rows.start.max(data.start)..rows.end.min(data.end),
            )?;
            if mask.slice(selected).all_false() {
                continue;
            }
            self.slots
                .entry(slot)
                .or_insert_with(|| (Arc::clone(index), BTreeSet::new()))
                .1
                .insert(partition);
        }
        Ok(())
    }

    /// Reads and loads the partitions, then emits what `finish` makes of the selection.
    fn compile(
        self,
        plan: &IndexedPlan,
        mask: &Mask,
        compiler: &mut Compiler<'_>,
        finish: impl FnOnce(Mask, &VortexSession) -> VortexResult<ArrayRef> + Send + 'static,
    ) -> VortexResult<Option<Chain>> {
        if mask.all_false() {
            return Ok(None);
        }
        let selection = mask.clone();
        if self.slots.is_empty() {
            let batch = finish(selection, compiler.session())?;
            return Ok(Some(Chain::new(OnceSource::new(batch))));
        }

        let mut reads = Vec::with_capacity(self.slots.len());
        let mut chains = Vec::new();
        let mut dtypes = Vec::new();
        for (slot, (index, partitions)) in self.slots {
            let child = plan.slot_required(slot)?;
            let partitions = partitions
                .into_iter()
                .map(|partition| (partition, index.partitions().index_rows(partition)))
                .collect::<Vec<_>>();
            let start = partitions.first().map_or(0, |(_, rows)| rows.start);
            let end = partitions.last().map_or(0, |(_, rows)| rows.end);
            let mut compiled = false;
            if start < end {
                let selected = partitions
                    .iter()
                    .map(|(_, rows)| {
                        offsets(&start, rows.clone()).map(|rows| (rows.start, rows.end))
                    })
                    .collect::<VortexResult<Vec<_>>>()?;
                let span = Mask::from_slices(usize::try_from(end - start)?, selected);
                if let Some(chain) = compiler.compile(&child, start..end, &span)? {
                    chains.push(chain);
                    dtypes.push(child.dtype().clone());
                    compiled = true;
                }
            }
            reads.push((index, child.dtype().clone(), partitions, compiled));
        }

        let source = WholeSource::new_many(dtypes, move |wholes, cx| {
            let mut wholes = wholes.into_iter();
            for (index, dtype, partitions, compiled) in reads {
                let whole = if compiled { wholes.next() } else { None };
                let mut offset = 0;
                for (partition, rows) in partitions {
                    let len = usize::try_from(rows.end - rows.start)?;
                    let index_rows = match &whole {
                        Some(whole) => whole.slice(offset..offset + len)?,
                        None => Canonical::try_empty(&dtype)?.into_array(),
                    };
                    offset += len;
                    if !index.is_loaded(partition) {
                        index.load(partition, index_rows, cx.session())?;
                    }
                }
            }
            finish(selection, cx.session())
        });
        Ok(Some(compiler.join_with(chains, |_| UNBOUNDED, source)))
    }
}

/// Rewrites a predicate over an indexed data plan into a plan answering it from the indexes, and
/// an expression that reads only some fields of the data into one over the data alone.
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
        if expression.dtype().is_boolean()
            && !expression.dtype().is_nullable()
            && let Some(exact) = child
                .data()
                .indexes
                .claims(expression)?
                .and_then(|claims| claims.exact)
        {
            let fallback = EvalPlan::try_new(expression.clone(), child.slot_required(DATA)?)?;
            return Ok(Some(
                child
                    .with_mode(
                        expression.dtype().clone(),
                        Some(fallback.into_plan()),
                        Mode::Filter(exact),
                    )
                    .into_plan(),
            ));
        }
        // Reading named fields of the data reads only those, so narrowing has nothing to add.
        if child.narrows() && !reads_whole_root(expression) {
            return Ok(Some(
                EvalPlan::try_new(expression.clone(), child.slot_required(DATA)?)?.into_plan(),
            ));
        }
        Ok(None)
    }
}

/// Replaces an indexed data plan by its data, unless an index narrows which of its fields it
/// reads: a scan then reads the data through it and never its indexes, which only the plans
/// answering predicates read.
#[derive(Debug)]
pub(crate) struct IndexedDataRule;

impl PlanReduceRule<Indexed> for IndexedDataRule {
    fn reduce(
        &self,
        plan: &IndexedPlan,
        _session: &VortexSession,
    ) -> VortexResult<Option<PlanRef>> {
        match plan.data().mode {
            Mode::Data if !plan.narrows() => plan.slot(DATA),
            _ => Ok(None),
        }
    }
}
