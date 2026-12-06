//! Value-dependent branching that works for `f64` and `Sym` alike.
//!
//! Conditions are scalars: `1` for true, `0` for false. Both arms of
//! [`if_else`] are always computed, so keep each arm finite over the whole
//! domain, derivatives included (e.g. floor a `sqrt` argument at a small
//! positive value with `max`, not at zero), because a NaN in the unused arm
//! still poisons derivatives.

use crate::error::expect_len;
use crate::{Error, Result, Scalar};

/// `1` if `a < b`, else `0`.
pub fn lt<T: Scalar>(a: T, b: T) -> T {
    a.less(b)
}

/// `1` if `a <= b`, else `0`.
pub fn le<T: Scalar>(a: T, b: T) -> T {
    a.less_eq(b)
}

/// `1` if `a > b`, else `0`.
pub fn gt<T: Scalar>(a: T, b: T) -> T {
    b.less(a)
}

/// `1` if `a >= b`, else `0`.
pub fn ge<T: Scalar>(a: T, b: T) -> T {
    b.less_eq(a)
}

/// `1` if `a == b`, else `0`.
pub fn eq<T: Scalar>(a: T, b: T) -> T {
    a.equal(b)
}

/// `1` if `a != b`, else `0`.
pub fn ne<T: Scalar>(a: T, b: T) -> T {
    not(a.equal(b))
}

/// Logical and of two conditions.
pub fn and<T: Scalar>(a: T, b: T) -> T {
    a.select(b.select(T::from(1.0), T::from(0.0)), T::from(0.0))
}

/// Logical or of two conditions.
pub fn or<T: Scalar>(a: T, b: T) -> T {
    a.select(T::from(1.0), b.select(T::from(1.0), T::from(0.0)))
}

/// Logical negation of a condition.
pub fn not<T: Scalar>(a: T) -> T {
    a.select(T::from(0.0), T::from(1.0))
}

/// `if_true` where `condition` is nonzero, else `if_false`.
pub fn if_else<T: Scalar>(condition: T, if_true: T, if_false: T) -> T {
    condition.select(if_true, if_false)
}

/// `x` limited to `[lower, upper]`.
pub fn clamp<T: Scalar>(x: T, lower: T, upper: T) -> T {
    x.max(lower).min(upper)
}

/// `1` if every condition is nonzero, else `0`. Empty input gives `1`, the
/// identity of logical and, as in Metis.
pub fn all<T: Scalar>(conditions: &[T]) -> T {
    conditions.iter().fold(T::from(1.0), |acc, &c| and(acc, c))
}

/// `1` if any condition is nonzero, else `0`. Empty input gives `0`, the
/// identity of logical or, as in Metis.
pub fn any<T: Scalar>(conditions: &[T]) -> T {
    conditions.iter().fold(T::from(0.0), |acc, &c| or(acc, c))
}

/// Smallest element, skipping NaN like [`Scalar::min`]; NaN only if every
/// element is NaN.
///
/// # Errors
/// [`Error::Invalid`] for an empty slice, which has no minimum.
pub fn minimum<T: Scalar>(values: &[T]) -> Result<T> {
    reduce(values, "minimum", T::min)
}

/// Largest element, skipping NaN like [`Scalar::max`]; NaN only if every
/// element is NaN.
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

/// Smooth, differentiable step from `low` to `high` around `x_switch`.
///
/// Returns `low + (high - low) * σ(sharpness * (x - x_switch))` with the
/// logistic `σ`; larger `sharpness` gives a steeper switch. Unlike
/// [`if_else`] it has a useful derivative everywhere. `σ(z)` is computed as
/// `(1 + tanh(z / 2)) / 2`, which stays finite, with a finite derivative,
/// for any `z`.
pub fn sigmoid_blend<T: Scalar>(x: T, x_switch: T, low: T, high: T, sharpness: T) -> T {
    let alpha = ((sharpness * (x - x_switch) * 0.5).tanh() + 1.0) * 0.5;
    low + (high - low) * alpha
}
