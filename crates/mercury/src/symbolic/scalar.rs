//! The two lanes of the write-once contract: model code generic over
//! [`Float`] runs as plain `f64` arithmetic for simulation and traces into
//! a CasADi graph when instantiated with [`Sym`].
//!
//! The few Mercury operations that need CasADi or Mercury's own tables on
//! one lane, calling a traced [`Function`](crate::Function) and looking up
//! an [`Interpolator`](crate::interp::Interpolator), take any `T: Float` and
//! dispatch on which of the two lanes `T` is, through [`Lane`].

use std::any::{Any, TypeId, type_name};

use crate::{Error, Float, Result, Sym};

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
    /// [`Error::Invalid`] naming `what` if `T` is another `Float`, which
    /// Mercury cannot evaluate through CasADi.
    pub(crate) fn of<T: Float>(what: &str) -> Result<Self> {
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
pub(crate) fn recast<T: Float, U: Float>(x: T) -> U {
    *(&x as &dyn Any)
        .downcast_ref::<U>()
        .expect("recast to the lane's own type")
}

/// The elements of `x` as type `U`, which must be `T`; see [`recast`].
pub(crate) fn recast_all<T: Float, U: Float>(x: &[T]) -> Vec<U> {
    x.iter().map(|&v| recast(v)).collect()
}

/// A count or index as `f64`. Grid sizes are far below 2^52, so it is exact.
#[allow(clippy::cast_precision_loss)]
pub(crate) const fn count(i: usize) -> f64 {
    i as f64
}
