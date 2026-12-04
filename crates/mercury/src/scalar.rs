//! The write-once contract: model code generic over [`Scalar`] runs as plain
//! `f64` arithmetic for simulation and traces into a CasADi graph when
//! instantiated with [`Sym`](crate::Sym).

use std::fmt::Debug;
use std::ops::{Add, Div, Mul, Neg, Sub};

use crate::interp::Interpolator;
use crate::{Function, Result};

/// A scalar that model code can be written against once.
///
/// Implemented by `f64` (native arithmetic, never touches CasADi) and
/// [`Sym`](crate::Sym) (a CasADi SX graph node). Both are `Copy`, so model
/// code reads like ordinary floating-point code.
///
/// Rust's `if` cannot branch on a symbolic value. Branch on values with
/// [`if_else`](crate::if_else) and the comparison functions in this crate;
/// branch on structure (loop counts, sizes, configuration) with ordinary Rust.
/// Comparisons return `1.0`/`0.0` in the scalar type, following CasADi.
pub trait Scalar:
    Copy
    + Debug
    + From<f64>
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
    + Add<f64, Output = Self>
    + Sub<f64, Output = Self>
    + Mul<f64, Output = Self>
    + Div<f64, Output = Self>
{
    /// Sine.
    fn sin(self) -> Self;
    /// Cosine.
    fn cos(self) -> Self;
    /// Tangent.
    fn tan(self) -> Self;
    /// Arcsine.
    fn asin(self) -> Self;
    /// Arccosine.
    fn acos(self) -> Self;
    /// Arctangent.
    fn atan(self) -> Self;
    /// Four-quadrant arctangent of `self / x`.
    fn atan2(self, x: Self) -> Self;
    /// Hyperbolic sine.
    fn sinh(self) -> Self;
    /// Hyperbolic cosine.
    fn cosh(self) -> Self;
    /// Hyperbolic tangent.
    fn tanh(self) -> Self;
    /// Inverse hyperbolic sine.
    fn asinh(self) -> Self;
    /// Inverse hyperbolic cosine.
    fn acosh(self) -> Self;
    /// Inverse hyperbolic tangent.
    fn atanh(self) -> Self;
    /// Exponential.
    fn exp(self) -> Self;
    /// Natural logarithm.
    fn ln(self) -> Self;
    /// Base-10 logarithm.
    fn log10(self) -> Self;
    /// Square root.
    fn sqrt(self) -> Self;
    /// `self` raised to `e`.
    fn powf(self, e: Self) -> Self;
    /// `self` raised to an integer power.
    fn powi(self, n: i32) -> Self;
    /// `sqrt(self² + y²)`.
    fn hypot(self, y: Self) -> Self;
    /// Absolute value.
    fn abs(self) -> Self;
    /// Sign as CasADi defines it: `-1`, `1`, or `self` when `self` is zero or NaN.
    fn sign(self) -> Self;
    /// Largest integer not greater than `self`.
    fn floor(self) -> Self;
    /// Smallest integer not less than `self`.
    fn ceil(self) -> Self;
    /// Smaller of two values; a NaN argument yields the other value.
    fn min(self, other: Self) -> Self;
    /// Larger of two values; a NaN argument yields the other value.
    fn max(self, other: Self) -> Self;

    /// `1` if `self < other`, else `0`. Prefer [`lt`](crate::lt).
    fn less(self, other: Self) -> Self;
    /// `1` if `self <= other`, else `0`. Prefer [`le`](crate::le).
    fn less_eq(self, other: Self) -> Self;
    /// `1` if `self == other`, else `0`. Prefer [`eq`](crate::eq).
    fn equal(self, other: Self) -> Self;
    /// `if_true` where `self` is nonzero, else `if_false`. Prefer
    /// [`if_else`](crate::if_else).
    fn select(self, if_true: Self, if_false: Self) -> Self;

    /// The value, if it is known without evaluating a function: always for
    /// `f64`, and for [`Sym`](crate::Sym) when the node is a numeric
    /// constant. Generic code uses it to reject invalid arguments on both
    /// lanes alike; arguments that are only known at evaluation are not
    /// checked.
    fn constant(self) -> Option<f64>;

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
}

impl Scalar for f64 {
    fn sin(self) -> Self {
        Self::sin(self)
    }
    fn cos(self) -> Self {
        Self::cos(self)
    }
    fn tan(self) -> Self {
        Self::tan(self)
    }
    fn asin(self) -> Self {
        Self::asin(self)
    }
    fn acos(self) -> Self {
        Self::acos(self)
    }
    fn atan(self) -> Self {
        Self::atan(self)
    }
    fn atan2(self, x: Self) -> Self {
        Self::atan2(self, x)
    }
    fn sinh(self) -> Self {
        Self::sinh(self)
    }
    fn cosh(self) -> Self {
        Self::cosh(self)
    }
    fn tanh(self) -> Self {
        Self::tanh(self)
    }
    fn asinh(self) -> Self {
        Self::asinh(self)
    }
    fn acosh(self) -> Self {
        Self::acosh(self)
    }
    fn atanh(self) -> Self {
        Self::atanh(self)
    }
    fn exp(self) -> Self {
        Self::exp(self)
    }
    fn ln(self) -> Self {
        Self::ln(self)
    }
    fn log10(self) -> Self {
        Self::log10(self)
    }
    fn sqrt(self) -> Self {
        Self::sqrt(self)
    }
    fn powf(self, e: Self) -> Self {
        Self::powf(self, e)
    }
    fn powi(self, n: i32) -> Self {
        Self::powi(self, n)
    }
    fn hypot(self, y: Self) -> Self {
        Self::hypot(self, y)
    }
    fn abs(self) -> Self {
        Self::abs(self)
    }
    fn sign(self) -> Self {
        if self < 0.0 {
            -1.0
        } else if self > 0.0 {
            1.0
        } else {
            self
        }
    }
    fn floor(self) -> Self {
        Self::floor(self)
    }
    fn ceil(self) -> Self {
        Self::ceil(self)
    }
    fn min(self, other: Self) -> Self {
        Self::min(self, other)
    }
    fn max(self, other: Self) -> Self {
        Self::max(self, other)
    }
    fn less(self, other: Self) -> Self {
        Self::from(u8::from(self < other))
    }
    fn less_eq(self, other: Self) -> Self {
        Self::from(u8::from(self <= other))
    }
    #[allow(clippy::float_cmp)]
    fn equal(self, other: Self) -> Self {
        Self::from(u8::from(self == other))
    }
    fn select(self, if_true: Self, if_false: Self) -> Self {
        if self == 0.0 { if_false } else { if_true }
    }
    fn constant(self) -> Option<f64> {
        Some(self)
    }
    fn call_function(f: &Function, args: &[&[Self]]) -> Result<Vec<Vec<Self>>> {
        Ok(f.eval(args)?
            .into_iter()
            .map(crate::Matrix::into_vec)
            .collect())
    }
    fn interpolate(table: &Interpolator, x: &[Self]) -> Self {
        table.eval_native(x)
    }
}

/// A count or index as `f64`. Grid sizes are far below 2^52, so it is exact.
#[allow(clippy::cast_precision_loss)]
pub(crate) const fn count(i: usize) -> f64 {
    i as f64
}
