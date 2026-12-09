// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Collecting inlets whole before producing one batch from them.

use vortex_array::ArrayRef;
use vortex_array::dtype::DType;
use vortex_error::VortexResult;

use super::join_inlet;
use crate::execution::operator::Cx;
use crate::execution::operator::Input;
use crate::execution::operator::Operator;
use crate::execution::operator::Source;
use crate::execution::operator::SourceBlocked;
use crate::execution::operator::SourceReady;
use crate::execution::operator::Step;

type Finish = Box<dyn FnOnce(Vec<ArrayRef>, &mut Cx<'_>) -> VortexResult<ArrayRef> + Send>;

/// Joins the whole of each of its inlets, inlet `i` of `dtypes[i]`, once they have all closed,
/// and emits what `finish` makes of them. Its inlets should be unbounded.
pub(crate) struct WholeSource {
    dtypes: Vec<DType>,
    finish: Option<Finish>,
}

impl WholeSource {
    /// Joins its one inlet, of `dtype`.
    pub(crate) fn new(
        dtype: DType,
        finish: impl FnOnce(ArrayRef, &mut Cx<'_>) -> VortexResult<ArrayRef> + Send + 'static,
    ) -> Self {
        Self::new_many(vec![dtype], move |mut wholes, cx| {
            finish(wholes.remove(0), cx)
        })
    }

    /// Joins one inlet per entry of `dtypes`.
    pub(crate) fn new_many(
        dtypes: Vec<DType>,
        finish: impl FnOnce(Vec<ArrayRef>, &mut Cx<'_>) -> VortexResult<ArrayRef> + Send + 'static,
    ) -> Self {
        Self {
            dtypes,
            finish: Some(Box::new(finish)),
        }
    }
}

impl Source for WholeSource {
    fn ready(&mut self, cx: &mut Cx<'_>) -> VortexResult<SourceReady> {
        if self.finish.is_some()
            && let Some(open) = (0..self.dtypes.len()).find(|&index| !cx.inlet(index).closed())
        {
            return Ok(SourceReady::Blocked(SourceBlocked::Inlet(open)));
        }
        Ok(SourceReady::Ready)
    }
}

impl Operator for WholeSource {
    fn compute(&mut self, _input: Input, cx: &mut Cx<'_>) -> VortexResult<Step> {
        let Some(finish) = self.finish.take() else {
            return Ok(Step::End);
        };
        let wholes = self
            .dtypes
            .iter()
            .enumerate()
            .map(|(index, dtype)| join_inlet(cx, index, dtype))
            .collect::<VortexResult<Vec<_>>>()?;
        Ok(Step::Final(finish(wholes, cx)?))
    }
}
