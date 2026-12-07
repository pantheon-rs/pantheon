//! Value-dependent branching that works on every [`Float`] lane alike.
//!
//! Conditions are scalars: `1` for true, `0` for false, and any nonzero
//! value counts as true. Both arms of [`if_else`] are always computed, so
//! keep each arm finite over the whole domain, derivatives included (floor
//! a `sqrt` argument at a small positive value with `max`, not at zero),
//! because a NaN in the unused arm still poisons derivatives.
//!
//! ```
//! use atlas::{Float, if_else, lt};
//!
//! /// Drag coefficient with a step at Mach 1.
//! fn cd<T: Float>(mach: T) -> T {
//!     if_else(lt(mach, T::from(1.0)), T::from(0.02), T::from(0.05))
//! }
//! assert_eq!(cd(0.8), 0.02);
//! assert_eq!(cd(1.2), 0.05);
//! ```

use crate::Float;

/// `1` if `a < b`, else `0`.
pub fn lt<T: Float>(a: T, b: T) -> T {
    a.less(b)
}

/// `1` if `a <= b`, else `0`.
pub fn le<T: Float>(a: T, b: T) -> T {
    a.less_eq(b)
}

/// `1` if `a > b`, else `0`.
pub fn gt<T: Float>(a: T, b: T) -> T {
    b.less(a)
}

/// `1` if `a >= b`, else `0`.
pub fn ge<T: Float>(a: T, b: T) -> T {
    b.less_eq(a)
}

/// `1` if `a == b`, else `0`.
pub fn eq<T: Float>(a: T, b: T) -> T {
    a.equal(b)
}

/// `1` if `a != b`, else `0`.
pub fn ne<T: Float>(a: T, b: T) -> T {
    not(a.equal(b))
}

/// Logical and of two conditions.
pub fn and<T: Float>(a: T, b: T) -> T {
    a.select(b.select(T::one(), T::zero()), T::zero())
}

/// Logical or of two conditions.
pub fn or<T: Float>(a: T, b: T) -> T {
    a.select(T::one(), b.select(T::one(), T::zero()))
}

/// Logical negation of a condition.
pub fn not<T: Float>(a: T) -> T {
    a.select(T::zero(), T::one())
}

/// `if_true` where `condition` is nonzero, else `if_false`.
pub fn if_else<T: Float>(condition: T, if_true: T, if_false: T) -> T {
    condition.select(if_true, if_false)
}

/// `x` limited to `[lower, upper]`, as `min(max(x, lower), upper)`.
///
/// [`Float::max`] and [`Float::min`] skip NaN, so a NaN `x` comes back as
/// `lower`, not NaN: check for NaN first where a bad input must not pass
/// as a valid one. With `lower > upper` the result is `upper`.
pub fn clamp<T: Float>(x: T, lower: T, upper: T) -> T {
    x.max(lower).min(upper)
}

/// `1` if every condition is nonzero, else `0`. No conditions give `1`, the
/// identity of logical and.
pub fn all<T: Float>(conditions: &[T]) -> T {
    conditions.iter().fold(T::one(), |acc, &c| and(acc, c))
}

/// `1` if any condition is nonzero, else `0`. No conditions give `0`, the
/// identity of logical or.
pub fn any<T: Float>(conditions: &[T]) -> T {
    conditions.iter().fold(T::zero(), |acc, &c| or(acc, c))
}

/// Multi-way branch, like `match`: the value paired with the first nonzero
/// condition, or `default` if none is. Every value is computed.
///
/// The arrays have one length by construction, so this cannot fail; for
/// lengths known only at run time, Mercury has a slice version.
///
/// ```
/// use atlas::{Float, lt, select};
///
/// fn drag_coefficient<T: Float>(mach: T) -> T {
///     select(
///         [lt(mach, T::from(0.8)), lt(mach, T::from(1.2))],
///         [T::from(0.025), T::from(0.05)],
///         T::from(0.03),
///     )
/// }
/// assert_eq!(drag_coefficient(1.0), 0.05);
/// assert_eq!(drag_coefficient(2.0), 0.03);
/// ```
pub fn select<T: Float, const N: usize>(conditions: [T; N], values: [T; N], default: T) -> T {
    // Folded from the last pair, so the first true condition is outermost.
    // Reversing the arrays, not the zipped iterator, keeps the length
    // reconciliation of a reversed `Zip`, and its panic path, out.
    let (mut conditions, mut values) = (conditions, values);
    conditions.reverse();
    values.reverse();
    conditions
        .into_iter()
        .zip(values)
        .fold(default, |acc, (c, v)| if_else(c, v, acc))
}

/// Smooth, differentiable step from `low` to `high` around `x_switch`.
///
/// Returns `low + (high - low) * σ(sharpness * (x - x_switch))` with the
/// logistic `σ`; larger `sharpness` gives a steeper switch. Unlike
/// [`if_else`] it has a useful derivative everywhere. `σ(z)` is computed as
/// `(1 + tanh(z / 2)) / 2`, which stays finite, with a finite derivative,
/// for any `z`.
pub fn sigmoid_blend<T: Float>(x: T, x_switch: T, low: T, high: T, sharpness: T) -> T {
    let alpha = ((sharpness * (x - x_switch) * 0.5).tanh() + 1.0) * 0.5;
    low + (high - low) * alpha
}
