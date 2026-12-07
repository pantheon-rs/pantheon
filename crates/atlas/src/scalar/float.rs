//! [`Float`]: the trait that physics, navigation and guidance code is
//! generic over. Numbers are plain `f64`; nothing wraps them.

use core::fmt::Debug;
use core::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Rem, Sub, SubAssign};

use crate::linalg::{LinalgError, SMatrix, SVector};

/// A floating-point number that model code is written against once.
///
/// `Float` is a trait, not a type: numeric code passes plain `f64`, which
/// implements it with every function from [`libm`], so a model gives the
/// same bits on the host and on the flight target. Mercury
/// implements it for its symbolic `Sym`, so the same generic code also
/// traces into a CasADi graph for derivatives, optimization and generated C.
/// Neither lane needs `std` or an allocator.
///
/// # Branching
///
/// Rust's `if` cannot branch on a symbolic value. Branch on values with
/// [`if_else`](crate::if_else) and the comparisons in [`logic`](crate::logic),
/// which return `1` for true and `0` for false in the scalar type, as CasADi
/// does. Branch on structure (loop counts, sizes, configuration) with
/// ordinary Rust.
///
/// # Arithmetic
///
/// `Float` is closed under `+ - * / %` and negation, with itself and with
/// `f64` on the right, so model code reads like floating-point code:
/// `v * 0.5 + 1.0`. `%` is C's `fmod`: the remainder of truncated division,
/// with the sign of the dividend, NaN for a zero divisor or infinite
/// dividend, and the dividend itself for an infinite divisor.
///
/// `Float` implies nalgebra's arithmetic bounds, so generic code can use
/// small fixed-size matrices ([`Vector3<T>`](crate::linalg::Vector3),
/// [`Matrix3<T>`](crate::linalg::Matrix3)) with only `T: Float`. Those bounds
/// include `PartialEq`, which panics on a symbolic scalar because a trace has
/// no values to compare: compare with [`eq`](crate::eq) instead.
///
/// # Linear algebra
///
/// Pivoting and iterating to convergence compare values, which a trace
/// cannot. So each lane supplies [`solve`](crate::linalg::solve),
/// [`det`](crate::linalg::det) and
/// [`eig_symmetric`](crate::linalg::eig_symmetric) through hidden hooks:
/// `f64` pivots and rotates natively, `Sym` traces CasADi's `solve` and
/// `det` and branch-free closed forms. Call the functions in
/// [`linalg`](crate::linalg), which check known values first.
///
/// # `f32`
///
/// Only `f64` implements `Float` today. The mixed `T op f64` bounds cannot be
/// met by `f32` without an implicit, lossy conversion, so `f32` is added
/// only when a flight target needs it.
pub trait Float:
    Copy
    + Debug
    + nalgebra::Scalar
    + num_traits::Zero
    + num_traits::One
    + From<f64>
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Rem<Output = Self>
    + Neg<Output = Self>
    + Add<f64, Output = Self>
    + Sub<f64, Output = Self>
    + Mul<f64, Output = Self>
    + Div<f64, Output = Self>
    + Rem<f64, Output = Self>
    + AddAssign
    + SubAssign
    + MulAssign
    + DivAssign
    + AddAssign<f64>
    + SubAssign<f64>
    + MulAssign<f64>
    + DivAssign<f64>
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
    /// `2` raised to `self`.
    fn exp2(self) -> Self;
    /// `exp(self) - 1`, accurate near zero.
    fn exp_m1(self) -> Self;
    /// Natural logarithm.
    fn ln(self) -> Self;
    /// `ln(1 + self)`, accurate near zero.
    fn ln_1p(self) -> Self;
    /// Base-2 logarithm.
    fn log2(self) -> Self;
    /// Base-10 logarithm.
    fn log10(self) -> Self;
    /// Square root.
    fn sqrt(self) -> Self;
    /// Real cube root: negative for negative `self`, with the sign of zero
    /// kept.
    fn cbrt(self) -> Self;
    /// `self * self`.
    fn square(self) -> Self {
        self * self
    }
    /// `self` raised to `e`.
    fn powf(self, e: Self) -> Self;
    /// `self` raised to an integer power.
    fn powi(self, n: i32) -> Self;
    /// `sqrt(self² + y²)`, without overflow in the squares.
    fn hypot(self, y: Self) -> Self;
    /// Absolute value.
    fn abs(self) -> Self;
    /// Sign as CasADi defines it: `-1`, `1`, or `self` when `self` is zero or
    /// NaN.
    fn sign(self) -> Self;
    /// Largest integer not greater than `self`.
    fn floor(self) -> Self;
    /// Smallest integer not less than `self`.
    fn ceil(self) -> Self;
    /// Nearest integer, rounding half-way cases away from zero (C `round`).
    fn round(self) -> Self;
    /// Integer part, rounding toward zero (C `trunc`).
    fn trunc(self) -> Self;
    /// Magnitude of `self` with the sign of `sign`, including the sign of a
    /// zero (C `copysign`).
    fn copysign(self, sign: Self) -> Self;
    /// Smaller of two values; a NaN argument yields the other value. For
    /// `f64`, the smaller of `0.0` and `-0.0` is `-0.0` in either order.
    fn min(self, other: Self) -> Self;
    /// Larger of two values; a NaN argument yields the other value. For
    /// `f64`, the larger of `0.0` and `-0.0` is `0.0` in either order.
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

    /// The value, if it is known without evaluating anything: always for
    /// `f64`, and for a symbolic scalar when it is a numeric constant.
    /// Generic code uses it to reject invalid arguments on every lane
    /// alike; arguments only known at evaluation are not checked.
    fn constant(self) -> Option<f64>;

    /// Solves `A X = B` for square `A`; the hook behind
    /// [`linalg::solve`](crate::linalg::solve).
    #[doc(hidden)]
    fn linalg_solve<const N: usize, const M: usize>(
        a: &SMatrix<Self, N, N>,
        b: &SMatrix<Self, N, M>,
    ) -> Result<SMatrix<Self, N, M>, LinalgError>;

    /// The determinant of square `A`; the hook behind
    /// [`linalg::det`](crate::linalg::det).
    #[doc(hidden)]
    fn linalg_det<const N: usize>(a: &SMatrix<Self, N, N>) -> Self;

    /// Eigenvalues, ascending, and unit eigenvectors as columns of a
    /// symmetric `A`, read from its upper triangle; the hook behind
    /// [`linalg::eig_symmetric`](crate::linalg::eig_symmetric), which has
    /// checked any known values.
    #[doc(hidden)]
    fn linalg_eig_symmetric<const N: usize>(
        a: &SMatrix<Self, N, N>,
    ) -> Result<(SVector<Self, N>, SMatrix<Self, N, N>), LinalgError>;
}

impl Float for f64 {
    fn sin(self) -> Self {
        libm::sin(self)
    }
    fn cos(self) -> Self {
        libm::cos(self)
    }
    fn tan(self) -> Self {
        libm::tan(self)
    }
    fn asin(self) -> Self {
        libm::asin(self)
    }
    fn acos(self) -> Self {
        libm::acos(self)
    }
    fn atan(self) -> Self {
        libm::atan(self)
    }
    fn atan2(self, x: Self) -> Self {
        libm::atan2(self, x)
    }
    fn sinh(self) -> Self {
        libm::sinh(self)
    }
    fn cosh(self) -> Self {
        libm::cosh(self)
    }
    fn tanh(self) -> Self {
        libm::tanh(self)
    }
    fn asinh(self) -> Self {
        libm::asinh(self)
    }
    fn acosh(self) -> Self {
        libm::acosh(self)
    }
    fn atanh(self) -> Self {
        libm::atanh(self)
    }
    fn exp(self) -> Self {
        libm::exp(self)
    }
    fn exp2(self) -> Self {
        libm::exp2(self)
    }
    fn exp_m1(self) -> Self {
        libm::expm1(self)
    }
    fn ln(self) -> Self {
        libm::log(self)
    }
    fn ln_1p(self) -> Self {
        libm::log1p(self)
    }
    fn log2(self) -> Self {
        libm::log2(self)
    }
    fn log10(self) -> Self {
        libm::log10(self)
    }
    fn sqrt(self) -> Self {
        libm::sqrt(self)
    }
    fn cbrt(self) -> Self {
        libm::cbrt(self)
    }
    fn powf(self, e: Self) -> Self {
        libm::pow(self, e)
    }
    /// `pow(self, n)`, as CasADi traces it, rather than repeated
    /// multiplication: one rounding, whatever `n`.
    fn powi(self, n: i32) -> Self {
        libm::pow(self, Self::from(n))
    }
    fn hypot(self, y: Self) -> Self {
        libm::hypot(self, y)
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
        libm::floor(self)
    }
    fn ceil(self) -> Self {
        libm::ceil(self)
    }
    fn round(self) -> Self {
        libm::round(self)
    }
    fn trunc(self) -> Self {
        libm::trunc(self)
    }
    fn copysign(self, sign: Self) -> Self {
        Self::copysign(self, sign)
    }
    // Core's `f64::min` and `f64::max` may return either zero for `0.0`
    // and `-0.0`, so the result could differ between targets. Equal
    // nonzero values have the same bits, so only zeros need a rule.
    fn min(self, other: Self) -> Self {
        if self < other || other.is_nan() {
            self
        } else if other < self || self.is_nan() {
            other
        } else if self.is_sign_negative() {
            self
        } else {
            other
        }
    }
    fn max(self, other: Self) -> Self {
        if self > other || other.is_nan() {
            self
        } else if other > self || self.is_nan() {
            other
        } else if self.is_sign_positive() {
            self
        } else {
            other
        }
    }
    fn less(self, other: Self) -> Self {
        Self::from(u8::from(self < other))
    }
    fn less_eq(self, other: Self) -> Self {
        Self::from(u8::from(self <= other))
    }
    #[allow(clippy::float_cmp)] // Exact equality is what `equal` means.
    fn equal(self, other: Self) -> Self {
        Self::from(u8::from(self == other))
    }
    fn select(self, if_true: Self, if_false: Self) -> Self {
        if self == 0.0 { if_false } else { if_true }
    }
    fn constant(self) -> Option<f64> {
        Some(self)
    }
    fn linalg_solve<const N: usize, const M: usize>(
        a: &SMatrix<Self, N, N>,
        b: &SMatrix<Self, N, M>,
    ) -> Result<SMatrix<Self, N, M>, LinalgError> {
        crate::geometry::dense::solve(a, b)
    }
    fn linalg_det<const N: usize>(a: &SMatrix<Self, N, N>) -> Self {
        crate::geometry::dense::determinant(a)
    }
    fn linalg_eig_symmetric<const N: usize>(
        a: &SMatrix<Self, N, N>,
    ) -> Result<(SVector<Self, N>, SMatrix<Self, N, N>), LinalgError> {
        crate::geometry::dense::symmetric_eigen(a)
    }
}
