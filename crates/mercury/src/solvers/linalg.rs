//! Small fixed-size vectors and matrices for model code: 3-vectors, rotation
//! matrices and small dense systems, written once over [`Float`].
//!
//! Mercury uses nalgebra's statically sized types ([`SMatrix`],
//! [`Vector3`], [`Matrix3`], ...) with `T: Float`. They live on the stack,
//! so the `f64` lane never allocates, and every operation nalgebra builds
//! from arithmetic works on both lanes: `+`, `-`, scalar and matrix `*`,
//! [`transpose`](SMatrix::transpose), [`dot`](SMatrix::dot),
//! [`cross`](SMatrix::cross), [`component_mul`](SMatrix::component_mul),
//! [`map`](SMatrix::map) and outer products `a * b.transpose()`.
//!
//! ```
//! use mercury::Float;
//! use mercury::linalg::{Matrix3, Vector3, norm};
//!
//! /// Velocity of a body point in the world frame: R (v + ω × r).
//! fn point_velocity<T: Float>(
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
//! silently wrong at other inputs. So these do not compile for `T: Float`:
//!
//! ```compile_fail
//! # use mercury::{Float, linalg::Vector3};
//! fn length<T: Float>(v: &Vector3<T>) -> T {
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
//! Use the functions here instead. Most come from
//! [`atlas::linalg`], so flight code calls the same ones: [`norm`],
//! [`normalize`] and [`inner`] are written once over `Float`. [`solve`],
//! [`inv`] and [`pinv`] pivot natively for `f64`, failing on a singular
//! matrix, and trace as one CasADi `solve` for `Sym`, with no pivot baked
//! into the graph. [`det`] never fails. [`eig_symmetric`] rotates natively
//! and traces branch-free closed forms up to 3x3. Failures are a
//! [`LinalgError`], which `?` turns into [`Error::Linalg`]. Mercury adds
//! [`norm_with`] and the `f64`-only general [`eig`].
//!
//! nalgebra stores matrices column-major, as [`Function`](crate::Function)
//! inputs and outputs and [`Matrix`] do: pass `m.as_slice()` as an argument,
//! and read results back with [`from_column_major`] or
//! [`Matrix::to_smatrix`].

pub use atlas::linalg::{
    EigenDecomposition, LinalgError, MAX_EXPM_SQUARINGS, Matrix2, Matrix3, Matrix4, SMatrix,
    SVector, Vector2, Vector3, Vector4, det, eig_symmetric, expm, expm_squarings,
    expm_with_squarings, inner, inv, norm, normalize, pinv, solve,
};

pub use crate::eigen::eig;

use crate::{Error, Float, Matrix, Result};

/// An `R × C` matrix from column-major `data`, such as one input or output
/// of a [`Function`](crate::Function).
///
/// # Errors
/// [`Error::Shape`] if `data.len() != R * C`.
pub fn from_column_major<T: Float, const R: usize, const C: usize>(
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

/// Which norm [`norm_with`] computes. Every kind treats the elements of a
/// matrix as one vector, as Metis and CasADi do.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NormType {
    /// `Σ |a_ij|`.
    L1,
    /// The Euclidean norm of a vector (a single row or column). The
    /// spectral norm of a general matrix needs singular values and is not
    /// supported.
    L2,
    /// `max |a_ij|`.
    Inf,
    /// `sqrt(Σ a_ij²)`, the same as [`norm`].
    Frobenius,
}

/// The `kind` norm of `a`; see [`NormType`]. An empty matrix has norm 0.
///
/// ```
/// use mercury::linalg::{NormType, Vector3, norm_with};
///
/// let v = Vector3::new(1.0, -2.0, 3.0);
/// assert_eq!(norm_with(&v, NormType::L1)?, 6.0);
/// assert_eq!(norm_with(&v, NormType::Inf)?, 3.0);
/// # Ok::<(), mercury::Error>(())
/// ```
///
/// # Errors
/// [`Error::Invalid`] for [`NormType::L2`] of a matrix with more than one
/// row and more than one column.
pub fn norm_with<T: Float, const R: usize, const C: usize>(
    a: &SMatrix<T, R, C>,
    kind: NormType,
) -> Result<T> {
    let fold = |f: fn(T, T) -> T| a.iter().map(|x| x.abs()).reduce(f).unwrap_or_else(T::zero);
    match kind {
        NormType::L1 => Ok(fold(|s, x| s + x)),
        NormType::Inf => Ok(fold(T::max)),
        NormType::Frobenius => Ok(norm(a)),
        NormType::L2 if R == 1 || C == 1 => Ok(norm(a)),
        NormType::L2 => Err(Error::Invalid(format!(
            "norm_with: the L2 (spectral) norm of a {R}x{C} matrix is not supported; \
             use NormType::Frobenius for the element-wise 2-norm"
        ))),
    }
}
