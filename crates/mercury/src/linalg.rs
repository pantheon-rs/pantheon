//! Small fixed-size vectors and matrices for model code: 3-vectors, rotation
//! matrices and small dense systems, written once over [`Scalar`].
//!
//! Mercury uses nalgebra's statically sized types ([`SMatrix`],
//! [`Vector3`], [`Matrix3`], ...) with `T: Scalar`. They live on the stack,
//! so the `f64` lane never allocates, and every operation nalgebra builds
//! from arithmetic works on both lanes: `+`, `-`, scalar and matrix `*`,
//! [`transpose`](SMatrix::transpose), [`dot`](SMatrix::dot),
//! [`cross`](SMatrix::cross), [`component_mul`](SMatrix::component_mul),
//! [`map`](SMatrix::map) and outer products `a * b.transpose()`.
//!
//! ```
//! use mercury::Scalar;
//! use mercury::linalg::{Matrix3, Vector3, norm};
//!
//! /// Velocity of a body point in the world frame: R (v + ω × r).
//! fn point_velocity<T: Scalar>(
//!     rotation: &Matrix3<T>,
//!     v: &Vector3<T>,
//!     omega: &Vector3<T>,
//!     r: &Vector3<T>,
//! ) -> Vector3<T> {
//!     rotation * (v + omega.cross(r))
//! }
//!
//! let (x, z) = (Vector3::<f64>::x(), Vector3::z());
//! let v = point_velocity(&Matrix3::identity(), &x, &z, &x);
//! assert_eq!(norm(&v), 2.0_f64.sqrt());
//! ```
//!
//! nalgebra gates `norm`, `normalize`, `lu`, `try_inverse` and other
//! decompositions behind its `RealField`/`ComplexField` traits, which need
//! value comparisons to pivot or branch. `Sym` does not implement them, by
//! design: a pivot chosen while tracing would be baked into the graph and be
//! silently wrong at other inputs. So these do not compile for `T: Scalar`:
//!
//! ```compile_fail
//! # use mercury::{Scalar, linalg::Vector3};
//! fn length<T: Scalar>(v: &Vector3<T>) -> T {
//!     v.norm()
//! }
//! ```
//!
//! ```compile_fail
//! # use mercury::{Sym, linalg::Matrix3};
//! fn factor(m: Matrix3<Sym>) {
//!     let _ = m.lu();
//! }
//! ```
//!
//! Use [`norm`], [`normalize`] and [`inner`] here instead; they are written
//! over `Scalar`, so `f64` and `Sym` share one implementation.
//!
//! nalgebra stores matrices column-major, as [`Function`](crate::Function)
//! inputs and outputs and [`Matrix`] do: pass `m.as_slice()` as an argument,
//! and read results back with [`from_column_major`] or
//! [`Matrix::to_smatrix`].

pub use nalgebra::{Matrix2, Matrix3, Matrix4, SMatrix, SVector, Vector2, Vector3, Vector4};

use crate::{Error, Matrix, Result, Scalar};

/// Sum of the element-wise products, `Σ a_ij b_ij`: the dot product for
/// vectors, the Frobenius inner product for matrices.
pub fn inner<T: Scalar, const R: usize, const C: usize>(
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
/// It is not scaled against overflow, and its derivative at the zero vector
/// is NaN, as for `sqrt` at zero.
pub fn norm<T: Scalar, const R: usize, const C: usize>(a: &SMatrix<T, R, C>) -> T {
    inner(a, a).sqrt()
}

/// `a / norm(a)`. The zero vector gives NaN elements: model code cannot
/// branch on the norm, so guard the input (for example with
/// [`if_else`](crate::if_else)) where it can vanish.
pub fn normalize<T: Scalar, const R: usize, const C: usize>(
    a: &SMatrix<T, R, C>,
) -> SMatrix<T, R, C> {
    let n = norm(a);
    a.map(|x| x / n)
}

/// An `R × C` matrix from column-major `data`, such as one input or output
/// of a [`Function`](crate::Function).
///
/// # Errors
/// [`Error::Shape`] if `data.len() != R * C`.
pub fn from_column_major<T: Scalar, const R: usize, const C: usize>(
    data: &[T],
) -> Result<SMatrix<T, R, C>> {
    if data.len() != R * C {
        return Err(Error::Shape {
            what: format!("{R}x{C} matrix data"),
            expected: R * C,
            got: data.len(),
        });
    }
    Ok(SMatrix::from_column_slice(data))
}

impl Matrix {
    /// This matrix as an `R × C` nalgebra matrix.
    ///
    /// # Errors
    /// [`Error::Invalid`] if this matrix is not `R × C`, including a
    /// transposed shape with the same element count.
    pub fn to_smatrix<const R: usize, const C: usize>(&self) -> Result<SMatrix<f64, R, C>> {
        if (self.rows(), self.cols()) != (R, C) {
            return Err(Error::Invalid(format!(
                "expected a {R}x{C} matrix, got {}x{}",
                self.rows(),
                self.cols()
            )));
        }
        Ok(SMatrix::from_column_slice(self.as_slice()))
    }
}

impl<const R: usize, const C: usize> From<SMatrix<f64, R, C>> for Matrix {
    fn from(m: SMatrix<f64, R, C>) -> Self {
        Self::from_column_major(R, C, m.as_slice().to_vec())
            .expect("an R x C matrix has R * C elements")
    }
}
