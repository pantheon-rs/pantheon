//! Value-dependent branching that works for `f64` and `Sym` alike.
//!
//! The comparisons, [`if_else`], [`clamp`] and [`sigmoid_blend`] come from
//! [`atlas::logic`], which documents the rules: conditions are `1` or `0`,
//! and both arms are always computed. This module adds the slice versions,
//! whose lengths are only known at run time and so can fail.

pub use atlas::logic::{
    all, and, any, clamp, eq, ge, gt, if_else, le, lt, ne, not, or, sigmoid_blend,
};

use crate::error::expect_len;
use crate::{Error, Result, Scalar};

/// Smallest element, skipping NaN like [`Real::min`](atlas::Real::min);
/// NaN only if every element is NaN.
///
/// # Errors
/// [`Error::Invalid`] for an empty slice, which has no minimum.
pub fn minimum<T: Scalar>(values: &[T]) -> Result<T> {
    reduce(values, "minimum", T::min)
}

/// Largest element, skipping NaN like [`Real::max`](atlas::Real::max);
/// NaN only if every element is NaN.
///
/// # Errors
/// [`Error::Invalid`] for an empty slice, which has no maximum.
pub fn maximum<T: Scalar>(values: &[T]) -> Result<T> {
    reduce(values, "maximum", T::max)
}

fn reduce<T: Scalar>(values: &[T], what: &str, f: impl Fn(T, T) -> T) -> Result<T> {
    let (&first, rest) = values
        .split_first()
        .ok_or_else(|| Error::Invalid(format!("{what} of an empty slice")))?;
    Ok(rest.iter().fold(first, |acc, &v| f(acc, v)))
}

/// Element-wise [`if_else`]: `if_true[i]` where `conditions[i]` is nonzero,
/// else `if_false[i]`.
///
/// # Errors
/// [`Error::Shape`] if the three slices differ in length.
pub fn if_else_each<T: Scalar>(conditions: &[T], if_true: &[T], if_false: &[T]) -> Result<Vec<T>> {
    let n = conditions.len();
    expect_len(|| "if_else_each: if_true".to_owned(), n, if_true.len())?;
    expect_len(|| "if_else_each: if_false".to_owned(), n, if_false.len())?;
    Ok(conditions
        .iter()
        .zip(if_true.iter().zip(if_false))
        .map(|(&c, (&t, &f))| if_else(c, t, f))
        .collect())
}

/// Multi-way branch, like `switch`: the value of the first nonzero
/// condition, or `default` if none is. Every value is computed.
///
/// ```
/// use mercury::{Scalar, lt, select};
///
/// fn drag_coefficient<T: Scalar>(mach: T) -> mercury::Result<T> {
///     select(
///         &[lt(mach, T::from(0.8)), lt(mach, T::from(1.2))],
///         &[T::from(0.025), T::from(0.05)],
///         T::from(0.03),
///     )
/// }
/// assert_eq!(drag_coefficient(1.0)?, 0.05);
/// # Ok::<(), mercury::Error>(())
/// ```
///
/// # Errors
/// [`Error::Shape`] if `conditions` and `values` differ in length.
pub fn select<T: Scalar>(conditions: &[T], values: &[T], default: T) -> Result<T> {
    expect_len(
        || "select: values for conditions".to_owned(),
        conditions.len(),
        values.len(),
    )?;
    Ok(conditions
        .iter()
        .zip(values)
        .rev()
        .fold(default, |acc, (&c, &v)| if_else(c, v, acc)))
}
