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
//! Use [`norm`], [`normalize`], [`inner`] and [`norm_with`] here instead;
//! they are written over `Scalar`, so `f64` and `Sym` share one
//! implementation. [`solve`], [`inv`], [`det`] and [`pinv`] factor natively
//! for `f64` and trace as one CasADi operation for `Sym`, with no pivot
//! baked into the graph.
//!
//! nalgebra stores matrices column-major, as [`Function`](crate::Function)
//! inputs and outputs and [`Matrix`] do: pass `m.as_slice()` as an argument,
//! and read results back with [`from_column_major`] or
//! [`Matrix::to_smatrix`].

pub use nalgebra::{Matrix2, Matrix3, Matrix4, SMatrix, SVector, Vector2, Vector3, Vector4};

pub use crate::eigen::{EigenDecomposition, eig, eig_symmetric};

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

/// Solves `A X = B` for square `A`.
///
/// With `f64` this is LU with partial pivoting. With [`Sym`](crate::Sym)
/// it is CasADi's `solve`, one operation on the whole matrix, so the
/// result and its derivatives `dX = A⁻¹ (dB − dA X)` hold at every input
/// where `A` is nonsingular. A trace cannot check singularity: evaluating
/// the traced result at a singular `A` gives infinities or NaN.
///
/// ```
/// use mercury::linalg::{Matrix2, Vector2, solve};
///
/// let a = Matrix2::new(2.0, 1.0, 1.0, 3.0);
/// let x = solve(&a, &Vector2::new(3.0, 5.0))?;
/// assert!((a * x - Vector2::new(3.0, 5.0)).abs().max() < 1e-15);
/// # Ok::<(), mercury::Error>(())
/// ```
///
/// # Errors
/// With `f64`, [`Error::Invalid`] if `A` is numerically singular (a pivot
/// below `N · ε · max|A|`) or the result is not finite.
pub fn solve<T: Scalar, const N: usize, const M: usize>(
    a: &SMatrix<T, N, N>,
    b: &SMatrix<T, N, M>,
) -> Result<SMatrix<T, N, M>> {
    let x = T::solve_dense(a.as_slice(), b.as_slice(), N)?;
    Ok(SMatrix::from_column_slice(&x))
}

/// The inverse of square `A`: [`solve`] against the identity. Prefer
/// [`solve`] when the inverse only multiplies a vector.
///
/// # Errors
/// As [`solve`].
pub fn inv<T: Scalar, const N: usize>(a: &SMatrix<T, N, N>) -> Result<SMatrix<T, N, N>> {
    solve(a, &SMatrix::identity())
}

/// The determinant of square `A`: LU with partial pivoting for `f64`
/// (exactly `0` for exactly singular input), CasADi's `det` for
/// [`Sym`](crate::Sym). The empty matrix has determinant 1.
pub fn det<T: Scalar, const N: usize>(a: &SMatrix<T, N, N>) -> T {
    T::det_dense(a.as_slice(), N)
}

/// The Moore-Penrose pseudo-inverse of a full-rank `A`.
///
/// It goes through the normal equations as CasADi's `pinv`: `(AᵀA)⁻¹Aᵀ`
/// when `A` has at least as many rows as columns, `Aᵀ(AAᵀ)⁻¹` otherwise. Both lanes run the same
/// formula through [`solve`], so they agree and differentiate alike.
///
/// The normal equations square the condition number, so this suits small,
/// well-conditioned matrices such as least-squares fits on a few
/// parameters.
///
/// ```
/// use mercury::linalg::{SMatrix, pinv};
///
/// // Least-squares line through (0, 1), (1, 3), (2, 5): y = 1 + 2 x.
/// let a = SMatrix::<f64, 3, 2>::new(1.0, 0.0, 1.0, 1.0, 1.0, 2.0);
/// let fit = pinv(&a)? * SMatrix::<f64, 3, 1>::new(1.0, 3.0, 5.0);
/// assert!((fit[0] - 1.0).abs() < 1e-14 && (fit[1] - 2.0).abs() < 1e-14);
/// # Ok::<(), mercury::Error>(())
/// ```
///
/// # Errors
/// As [`solve`]: with `f64`, [`Error::Invalid`] if `A` is rank-deficient.
pub fn pinv<T: Scalar, const R: usize, const C: usize>(
    a: &SMatrix<T, R, C>,
) -> Result<SMatrix<T, C, R>> {
    let at = a.transpose();
    if R >= C {
        solve(&(at * a), &at)
    } else {
        Ok(solve(&(a * at), a)?.transpose())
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
pub fn norm_with<T: Scalar, const R: usize, const C: usize>(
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
