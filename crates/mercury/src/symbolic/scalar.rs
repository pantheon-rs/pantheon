//! The write-once contract: model code generic over [`Scalar`] runs as plain
//! `f64` arithmetic for simulation and traces into a CasADi graph when
//! instantiated with [`Sym`](crate::Sym). The arithmetic half of the
//! contract is [`atlas::Real`]; `Scalar` adds the operations that need
//! Mercury.

use atlas::Real;

use crate::interp::Interpolator;
use crate::{Function, Result};

/// A [`Real`] that Mercury can also evaluate through CasADi.
///
/// Implemented by `f64` (native arithmetic, never touches CasADi) and
/// [`Sym`](crate::Sym) (a CasADi SX graph node). Model code that needs only
/// arithmetic, math functions and branching is written against
/// [`atlas::Real`], which lives in the flight-safe `atlas` crate, and runs
/// on both lanes unchanged; see its documentation for the arithmetic and
/// branching rules. `Scalar` adds what still needs Mercury: calls to a
/// traced [`Function`] and table lookups. Each has an `f64`
/// implementation and a traced one, so one generic function still serves
/// both lanes.
pub trait Scalar: Real {
    /// Evaluates a [`Function`] on scalars of this type: numerically for
    /// `f64`, as a call node in the current trace for `Sym`. Prefer
    /// [`Function::call`].
    #[doc(hidden)]
    fn call_function(f: &Function, args: &[&[Self]]) -> Result<Vec<Vec<Self>>>;

    /// Looks up a table at `x`: natively for `f64`, as a branch-free
    /// expression for `Sym`. `x` has one element per dimension. Prefer
    /// [`Interpolator::eval`](crate::interp::Interpolator::eval).
    #[doc(hidden)]
    fn interpolate(table: &Interpolator, x: &[Self]) -> Self;

    /// Looks up `table` at `x` with `values` in place of its own; the hook
    /// behind [`Interpolator::eval_with_values`], which checks sizes.
    #[doc(hidden)]
    fn interpolate_values(table: &Interpolator, values: &[Self], x: &[Self]) -> Result<Self>;
}

impl Scalar for f64 {
    fn call_function(f: &Function, args: &[&[Self]]) -> Result<Vec<Vec<Self>>> {
        Ok(f.eval(args)?
            .into_iter()
            .map(crate::Matrix::into_vec)
            .collect())
    }
    fn interpolate(table: &Interpolator, x: &[Self]) -> Self {
        table.eval_native(x)
    }
    fn interpolate_values(table: &Interpolator, values: &[Self], x: &[Self]) -> Result<Self> {
        table.eval_native_with(values, x)
    }
}

/// A count or index as `f64`. Grid sizes are far below 2^52, so it is exact.
#[allow(clippy::cast_precision_loss)]
pub(crate) const fn count(i: usize) -> f64 {
    i as f64
}
