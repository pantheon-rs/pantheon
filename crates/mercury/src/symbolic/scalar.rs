//! The write-once contract: model code generic over [`Scalar`] runs as plain
//! `f64` arithmetic for simulation and traces into a CasADi graph when
//! instantiated with [`Sym`].
//!
//! [`Scalar`] is [`atlas::Real`] under Mercury's name. The few Mercury
//! operations that need CasADi on one lane, calling a traced
//! [`Function`](crate::Function) and looking up an
//! [`Interpolator`](crate::interp::Interpolator), take any `T: Scalar` and
//! dispatch on which of the two lanes `T` is, through [`Lane`].

use std::any::{Any, TypeId, type_name};

use crate::{Error, Result, Sym};

/// A scalar that model code is written against once: [`atlas::Real`].
///
/// Implemented by `f64` (native arithmetic, never touches CasADi) and
/// [`Sym`] (a CasADi SX graph node). See [`atlas::Real`] for the arithmetic
/// and branching rules. Code that needs only `Real` builds without CasADi
/// and runs on the flight target; Mercury still traces it.
#[doc(inline)]
pub use atlas::Real as Scalar;

/// Which of Mercury's two scalar types a generic `T` is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Lane {
    /// `f64`: evaluate numerically.
    Native,
    /// [`Sym`]: record nodes in the current trace.
    Traced,
}

impl Lane {
    /// The lane of `T`.
    ///
    /// # Errors
    /// [`Error::Invalid`] naming `what` if `T` is another `Real`, which
    /// Mercury cannot evaluate through CasADi.
    pub(crate) fn of<T: Scalar>(what: &str) -> Result<Self> {
        let t = TypeId::of::<T>();
        if t == TypeId::of::<f64>() {
            Ok(Self::Native)
        } else if t == TypeId::of::<Sym>() {
            Ok(Self::Traced)
        } else {
            Err(Error::Invalid(format!(
                "{what}: Mercury evaluates f64 and Sym, not {}",
                type_name::<T>()
            )))
        }
    }
}

/// `x` as type `U`, which must be `T` itself, as [`Lane::of`] establishes.
///
/// # Panics
/// If `U` is not `T`.
pub(crate) fn recast<T: Scalar, U: Scalar>(x: T) -> U {
    *(&x as &dyn Any)
        .downcast_ref::<U>()
        .expect("recast to the lane's own type")
}

/// The elements of `x` as type `U`, which must be `T`; see [`recast`].
pub(crate) fn recast_all<T: Scalar, U: Scalar>(x: &[T]) -> Vec<U> {
    x.iter().map(|&v| recast(v)).collect()
}

/// A count or index as `f64`. Grid sizes are far below 2^52, so it is exact.
#[allow(clippy::cast_precision_loss)]
pub(crate) const fn count(i: usize) -> f64 {
    i as f64
}
