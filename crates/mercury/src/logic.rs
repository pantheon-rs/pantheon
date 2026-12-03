//! Value-dependent branching that works for `f64` and `Sym` alike.
//!
//! Conditions are scalars: `1` for true, `0` for false. Both arms of
//! [`if_else`] are always computed, so keep each arm finite over the whole
//! domain (e.g. guard a `sqrt` argument with `max`), because a NaN in the
//! unused arm still poisons derivatives.

use crate::Scalar;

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
