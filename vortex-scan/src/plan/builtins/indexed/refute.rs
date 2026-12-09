// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! The `refute` scalar function, which asks an index to prove a predicate false.

use std::fmt::Formatter;

use vortex_array::ArrayRef;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::arrays::ConstantArray;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_array::kernel::SupportsFn;
use vortex_array::scalar_fn::Arity;
use vortex_array::scalar_fn::ChildName;
use vortex_array::scalar_fn::EmptyOptions;
use vortex_array::scalar_fn::ExecutionArgs;
use vortex_array::scalar_fn::ScalarFnId;
use vortex_array::scalar_fn::ScalarFnVTable;
use vortex_array::scalar_fn::display::ExprDisplay;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_expr::BoundExpression;
use vortex_expr::ScalarFnExprExt;
use vortex_session::registry::CachedId;

/// `refute(predicate)`: true for the rows an index proves `predicate` false for.
///
/// It is a pruning proof, like a falsified statistics expression: a row it is true for can be
/// skipped, and a row it is false for proves nothing. Only an [`Indexed`](crate::plan::Indexed)
/// plan answers it, from the indexes that claim `predicate`. Anything else evaluates it to false,
/// which proves nothing, so a pruning plan still holding it is dropped.
#[derive(Clone)]
pub struct Refute;

impl ScalarFnVTable for Refute {
    type Options = EmptyOptions;

    fn id(&self) -> ScalarFnId {
        static ID: CachedId = CachedId::new("vortex.refute");
        *ID
    }

    fn arity(&self, _options: &Self::Options) -> Arity {
        Arity::Exact(1)
    }

    fn child_name(&self, _options: &Self::Options, child_idx: usize) -> ChildName {
        match child_idx {
            0 => ChildName::from("predicate"),
            _ => unreachable!("Invalid child index {} for refute", child_idx),
        }
    }

    fn fmt_sql(
        &self,
        _options: &Self::Options,
        expr: &dyn ExprDisplay,
        f: &mut Formatter<'_>,
    ) -> std::fmt::Result {
        write!(f, "refute({})", expr.display_child(0))
    }

    fn return_dtype(&self, _options: &Self::Options, arg_dtypes: &[DType]) -> VortexResult<DType> {
        if !matches!(arg_dtypes, [DType::Bool(_)]) {
            vortex_bail!("refute expects one boolean predicate, got {arg_dtypes:?}");
        }
        Ok(DType::Bool(Nullability::NonNullable))
    }

    fn supports(
        &self,
        _supports: SupportsFn<'_>,
        _options: &Self::Options,
        args: &[DType],
    ) -> bool {
        matches!(args, [DType::Bool(_)])
    }

    fn execute(
        &self,
        _options: &Self::Options,
        args: &dyn ExecutionArgs,
        _ctx: &mut ExecutionCtx,
    ) -> VortexResult<ArrayRef> {
        Ok(ConstantArray::new(false, args.row_count()).into_array())
    }

    fn is_infallible(&self, _options: &Self::Options) -> bool {
        true
    }
}

/// `refute(predicate)` over a bound boolean `predicate`.
pub fn refute(predicate: BoundExpression) -> BoundExpression {
    Refute
        .try_new_bound_expr(EmptyOptions, [predicate])
        .vortex_expect("refute takes a boolean predicate")
}

/// The predicate of a `refute(predicate)` expression.
pub(crate) fn refuted(expression: &BoundExpression) -> Option<&BoundExpression> {
    expression
        .as_scalar()
        .is_some_and(|scalar_fn| scalar_fn.is::<Refute>())
        .then(|| expression.child(0))
}
