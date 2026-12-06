//! Small fixed-size vectors and matrices, written once over [`Real`].
//!
//! Atlas uses nalgebra's statically sized types ([`SMatrix`], [`Vector3`],
//! [`Matrix3`], ...) with `T: Real`. They live on the stack, so nothing here
//! allocates, and every operation nalgebra builds from arithmetic works on
//! every lane: `+`, `-`, scalar and matrix `*`,
//! [`transpose`](SMatrix::transpose), [`dot`](SMatrix::dot),
//! [`cross`](SMatrix::cross), [`component_mul`](SMatrix::component_mul),
//! [`map`](SMatrix::map) and outer products `a * b.transpose()`.
//!
//! nalgebra gates `norm`, `normalize` and its decompositions behind
//! `RealField`, which needs value comparisons to pivot or branch. A symbolic
//! scalar cannot implement that, because a pivot chosen while tracing would
//! be baked into the graph and be silently wrong at other inputs. So for
//! `T: Real` use [`inner`], [`norm`] and [`normalize`] here instead:
//!
//! ```
//! use atlas::Real;
//! use atlas::linalg::{Vector3, normalize};
//!
//! /// Unit vector from `a` towards `b`.
//! fn direction<T: Real>(a: &Vector3<T>, b: &Vector3<T>) -> Vector3<T> {
//!     normalize(&(b - a))
//! }
//!
//! let d = direction(&Vector3::new(1.0, 1.0, 0.0), &Vector3::new(1.0, 4.0, 4.0));
//! assert_eq!(d, Vector3::new(0.0, 0.6, 0.8));
//! ```
//!
//! nalgebra stores matrices column-major.

pub use nalgebra::{Matrix2, Matrix3, Matrix4, SMatrix, SVector, Vector2, Vector3, Vector4};

use crate::Real;

/// Sum of the element-wise products, `Σ a_ij b_ij`: the dot product for
/// vectors, the Frobenius inner product for matrices.
pub fn inner<T: Real, const R: usize, const C: usize>(
    a: &SMatrix<T, R, C>,
    b: &SMatrix<T, R, C>,
) -> T {
    let mut products = a.iter().zip(b.iter()).map(|(&x, &y)| x * y);
    products
        .next()
        .map_or_else(T::zero, |first| products.fold(first, |acc, p| acc + p))
}

/// Euclidean norm of a vector, Frobenius norm of a matrix:
/// `sqrt(inner(a, a))`.
///
/// The elements are divided by the largest magnitude before squaring, so
/// the largest square is 1: the result is finite whenever the true norm is
/// representable, and nonzero for a nonzero input. The scale cancels
/// exactly, from derivatives too. The derivative at the zero vector is NaN,
/// as for `sqrt` at zero.
pub fn norm<T: Real, const R: usize, const C: usize>(a: &SMatrix<T, R, C>) -> T {
    let (unit, m) = balanced(a);
    inner(&unit, &unit).sqrt() * m
}

/// `a / norm(a)`.
///
/// Computed from the scaled elements, so it stays finite for any nonzero
/// finite input. The zero vector gives NaN elements: model code
/// cannot branch on the norm, so guard the input (for example with
/// [`if_else`](crate::if_else)) where it can vanish.
pub fn normalize<T: Real, const R: usize, const C: usize>(
    a: &SMatrix<T, R, C>,
) -> SMatrix<T, R, C> {
    let (unit, _) = balanced(a);
    let n = inner(&unit, &unit).sqrt();
    unit.map(|x| x / n)
}

/// `a` divided by its largest absolute element `m`, and `m`. Both callers
/// are homogeneous in the elements, so `m` cancels from values and
/// derivatives alike. `m` is floored to the smallest positive `f64`, so
/// zero stays zero.
fn balanced<T: Real, const R: usize, const C: usize>(
    a: &SMatrix<T, R, C>,
) -> (SMatrix<T, R, C>, T) {
    let m = a
        .iter()
        .fold(T::from(f64::from_bits(1)), |m, &x| m.max(x.abs()));
    (a.map(|x| x / m), m)
}
