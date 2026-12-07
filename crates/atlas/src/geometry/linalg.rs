//! Small fixed-size vectors and matrices, written once over [`Float`].
//!
//! Atlas uses nalgebra's statically sized types ([`SMatrix`], [`Vector3`],
//! [`Matrix3`], ...) with `T: Float`. They live on the stack, so nothing here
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
//! `T: Float` use the functions here instead: [`inner`], [`norm`] and
//! [`normalize`], written once over `Float`, and [`solve`], [`inv`], [`det`],
//! [`pinv`], [`eig_symmetric`] and [`expm`], which each lane implements its own way
//! (see [`Float`'s linear algebra](Float#linear-algebra)):
//!
//! ```
//! use atlas::Float;
//! use atlas::linalg::{Vector3, normalize};
//!
//! /// Unit vector from `a` towards `b`.
//! fn direction<T: Float>(a: &Vector3<T>, b: &Vector3<T>) -> Vector3<T> {
//!     normalize(&(b - a))
//! }
//!
//! let d = direction(&Vector3::new(1.0, 1.0, 0.0), &Vector3::new(1.0, 4.0, 4.0));
//! assert_eq!(d, Vector3::new(0.0, 0.6, 0.8));
//! ```
//!
//! nalgebra stores matrices column-major.

use core::fmt;

pub use nalgebra::{Matrix2, Matrix3, Matrix4, SMatrix, SVector, Vector2, Vector3, Vector4};

use crate::Float;

/// Why [`solve`], [`inv`], [`pinv`] or [`eig_symmetric`] failed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LinalgError {
    /// The matrix is numerically singular: an `f64` pivot is at most
    /// `N · ε · max|A|`.
    Singular,
    /// A result is too large to represent in `f64`: a solution of an
    /// ill-conditioned system, or an eigenvalue beyond `f64::MAX`.
    Overflow,
    /// The matrix given to [`eig_symmetric`] differs from its transpose by
    /// more than `1e-12 · max|A|`.
    NotSymmetric,
    /// An element is NaN or infinite.
    NotFinite,
    /// The `f64` eigenvalue iteration did not converge. It converges for
    /// every finite symmetric input; the bound keeps the loop finite.
    NotConverged,
    /// The scalar type decomposes matrices only up to `max × max`: a traced
    /// [`eig_symmetric`] uses closed forms, which stop at 3×3.
    TooLarge {
        /// The largest order supported.
        max: usize,
    },
    /// [`expm`] needs the matrix's values to choose its squaring count,
    /// and a traced matrix has none: call [`expm_with_squarings`].
    UnknownValues,
    /// [`expm_with_squarings`] was given more squarings than `max`, past
    /// which the scale `2^-s` underflows to zero.
    TooManySquarings {
        /// The largest count accepted, [`MAX_EXPM_SQUARINGS`].
        max: u32,
    },
}

impl fmt::Display for LinalgError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Singular => f.write_str("the matrix is singular"),
            Self::Overflow => f.write_str("the result is too large to represent"),
            Self::NotSymmetric => f.write_str("the matrix is not symmetric"),
            Self::NotFinite => f.write_str("the matrix is not finite"),
            Self::NotConverged => f.write_str("the eigenvalue iteration did not converge"),
            Self::TooLarge { max } => write!(
                f,
                "this scalar type decomposes matrices up to {max}x{max} only"
            ),
            Self::UnknownValues => {
                f.write_str("the matrix's values are not known; give the squaring count")
            }
            Self::TooManySquarings { max } => {
                write!(f, "a matrix exponential takes at most {max} squarings")
            }
        }
    }
}

impl core::error::Error for LinalgError {}

/// Sum of the element-wise products, `Σ a_ij b_ij`: the dot product for
/// vectors, the Frobenius inner product for matrices.
pub fn inner<T: Float, const R: usize, const C: usize>(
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
/// as for `sqrt` at zero. An infinite element gives NaN, not infinity,
/// since it is divided by itself; so does a NaN element.
pub fn norm<T: Float, const R: usize, const C: usize>(a: &SMatrix<T, R, C>) -> T {
    let (unit, m) = balanced(a);
    inner(&unit, &unit).sqrt() * m
}

/// `a / norm(a)`.
///
/// Computed from the scaled elements, so it stays finite for any nonzero
/// finite input. The zero vector, or any non-finite element, gives NaN
/// elements: model code
/// cannot branch on the norm, so guard the input (for example with
/// [`if_else`](crate::if_else)) where it can vanish.
pub fn normalize<T: Float, const R: usize, const C: usize>(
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
fn balanced<T: Float, const R: usize, const C: usize>(
    a: &SMatrix<T, R, C>,
) -> (SMatrix<T, R, C>, T) {
    let m = a
        .iter()
        .fold(T::from(f64::from_bits(1)), |m, &x| m.max(x.abs()));
    (a.map(|x| x / m), m)
}

/// The value of every element, if all are known; see [`Float::constant`].
fn known<T: Float, const R: usize, const C: usize>(
    a: &SMatrix<T, R, C>,
) -> Option<SMatrix<f64, R, C>> {
    let mut out = SMatrix::<f64, R, C>::zeros();
    for (o, x) in out.iter_mut().zip(a.iter()) {
        *o = x.constant()?;
    }
    Some(out)
}

/// [`LinalgError::NotFinite`] if any element known now is NaN or infinite.
fn check_finite<T: Float, const R: usize, const C: usize>(
    a: &SMatrix<T, R, C>,
) -> Result<(), LinalgError> {
    if a.iter()
        .any(|x| x.constant().is_some_and(|v| !v.is_finite()))
    {
        Err(LinalgError::NotFinite)
    } else {
        Ok(())
    }
}

/// Solves `A X = B` for square `A`.
///
/// With `f64` this is Gaussian elimination with partial pivoting on
/// stack copies, scaled by powers of two so that neither a mix of large
/// and small entries in `B` nor a solution near `f64::MAX` is lost on the
/// way. A traced scalar solves as one operation on the whole
/// matrix (CasADi's `solve`), so the result and its derivatives
/// `dX = A⁻¹ (dB − dA X)` hold wherever `A` is nonsingular, with no pivot
/// baked into the graph. A trace cannot check singularity: evaluating it
/// at a singular `A` gives infinities or NaN.
///
/// ```
/// use atlas::linalg::{Matrix2, Vector2, solve};
///
/// let a = Matrix2::new(2.0, 1.0, 1.0, 3.0);
/// let x = solve(&a, &Vector2::new(3.0, 5.0))?;
/// assert!((a * x - Vector2::new(3.0, 5.0)).amax() < 1e-15);
/// # Ok::<(), atlas::linalg::LinalgError>(())
/// ```
///
/// # Errors
/// [`LinalgError::NotFinite`] if an element of `A` or `B` known now is not
/// finite. With `f64`, [`LinalgError::Singular`] if `A` is numerically
/// singular (a pivot at most `N · ε · max|A|`), and
/// [`LinalgError::Overflow`] if the solution is too large to represent.
pub fn solve<T: Float, const N: usize, const M: usize>(
    a: &SMatrix<T, N, N>,
    b: &SMatrix<T, N, M>,
) -> Result<SMatrix<T, N, M>, LinalgError> {
    check_finite(a)?;
    check_finite(b)?;
    T::linalg_solve(a, b)
}

/// The inverse of square `A`: [`solve`] against the identity. Prefer
/// [`solve`] when the inverse only multiplies a vector.
///
/// # Errors
/// As [`solve`].
pub fn inv<T: Float, const N: usize>(
    a: &SMatrix<T, N, N>,
) -> Result<SMatrix<T, N, N>, LinalgError> {
    solve(a, &SMatrix::identity())
}

/// The determinant of square `A`; the empty matrix has determinant 1.
///
/// With `f64` this is Gaussian elimination with partial pivoting and no
/// threshold, so exactly singular input gives exactly `±0`. A determinant
/// beyond the `f64` range comes out as `±inf` or `±0`, as the product of
/// the pivots does; compare [`solve`]'s pivots, which are scaled first.
/// Traced, it is CasADi's `det`.
pub fn det<T: Float, const N: usize>(a: &SMatrix<T, N, N>) -> T {
    T::linalg_det(a)
}

/// The Moore-Penrose pseudo-inverse of a full-rank `A`.
///
/// It goes through the normal equations, as CasADi's `pinv` does:
/// `(AᵀA)⁻¹Aᵀ` when `A` has at least as many rows as columns, `Aᵀ(AAᵀ)⁻¹`
/// otherwise. Every lane runs the same formula through [`solve`], so they
/// agree and differentiate alike. `A` is first divided by its largest
/// magnitude, as in [`norm`], and the result by the same: the Gram matrix
/// then neither underflows nor overflows, and the scale cancels exactly
/// from values and derivatives.
///
/// The normal equations square the condition number, so this suits small,
/// well-conditioned matrices such as least-squares fits on a few
/// parameters. A full-rank `A` with condition number past about `1e8`
/// (`1/√ε`) has a numerically singular Gram matrix, so with `f64` it is
/// [`LinalgError::Singular`]; `diag(1, 1e-10)` is one.
///
/// ```
/// use atlas::linalg::{SMatrix, pinv};
///
/// // Least-squares line through (0, 1), (1, 3), (2, 5): y = 1 + 2 x.
/// let a = SMatrix::<f64, 3, 2>::new(1.0, 0.0, 1.0, 1.0, 1.0, 2.0);
/// let fit = pinv(&a)? * SMatrix::<f64, 3, 1>::new(1.0, 3.0, 5.0);
/// assert!((fit[0] - 1.0).abs() < 1e-14 && (fit[1] - 2.0).abs() < 1e-14);
/// # Ok::<(), atlas::linalg::LinalgError>(())
/// ```
///
/// # Errors
/// As [`solve`]: with `f64`, [`LinalgError::Singular`] if `A` is
/// rank-deficient.
pub fn pinv<T: Float, const R: usize, const C: usize>(
    a: &SMatrix<T, R, C>,
) -> Result<SMatrix<T, C, R>, LinalgError> {
    let (unit, m) = balanced(a);
    let at = unit.transpose();
    let inverse = if R >= C {
        solve(&(at * unit), &at)?
    } else {
        solve(&(unit * at), &unit)?.transpose()
    };
    Ok(inverse.map(|x| x / m))
}

/// Eigenvalues in ascending order and matching unit eigenvectors as
/// columns: `A vectors[:, i] = values[i] · vectors[:, i]`.
///
/// An eigenvector's sign is not specified.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EigenDecomposition<T: Float, const N: usize> {
    /// The eigenvalues, ascending.
    pub values: SVector<T, N>,
    /// The eigenvectors, one unit column per eigenvalue.
    pub vectors: SMatrix<T, N, N>,
}

/// Eigen-decomposition of a symmetric matrix: real eigenvalues in
/// ascending order with orthonormal eigenvectors. Only the upper triangle
/// is read once the checks pass.
///
/// - **`f64`**: cyclic Jacobi rotations, any `N`, on a copy scaled by a
///   power of two so no rotation overflows. Rotation stops when the
///   off-diagonal part is below `ε · ‖A‖_F`, so the eigenvalues are
///   accurate to a small multiple of `ε · ‖A‖_F`. Repeated eigenvalues get
///   an orthonormal basis of their eigenspace.
/// - **Traced** (Mercury's `Sym`): branch-free closed forms for `N ≤ 3`.
///   Near a double eigenvalue of a 3×3 matrix the cubic's `acos` is
///   ill-conditioned, so that pair is accurate to about `sqrt(ε) · max|A|`.
///
/// ```
/// use atlas::linalg::{Matrix2, eig_symmetric};
///
/// let e = eig_symmetric(&Matrix2::new(2.0, 1.0, 1.0, 2.0))?;
/// assert!((e.values[0] - 1.0).abs() < 1e-15 && (e.values[1] - 3.0).abs() < 1e-15);
/// # Ok::<(), atlas::linalg::LinalgError>(())
/// ```
///
/// # Errors
/// When every element is known now (always for `f64`):
/// [`LinalgError::NotFinite`] if one is not finite, else
/// [`LinalgError::NotSymmetric`] if `A` differs from its transpose by more
/// than `1e-12 · max|A|`. Otherwise [`LinalgError::NotFinite`] if a known
/// element is not finite, and [`LinalgError::TooLarge`] past what the
/// scalar type decomposes. With `f64`, [`LinalgError::Overflow`] for an
/// eigenvalue beyond `f64::MAX`.
pub fn eig_symmetric<T: Float, const N: usize>(
    a: &SMatrix<T, N, N>,
) -> Result<EigenDecomposition<T, N>, LinalgError> {
    check_finite(a)?;
    if let Some(values) = known(a) {
        let tolerance = 1e-12 * values.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
        for c in 0..N {
            for r in c + 1..N {
                if (values[(r, c)] - values[(c, r)]).abs() > tolerance {
                    return Err(LinalgError::NotSymmetric);
                }
            }
        }
    }
    let (values, vectors) = T::linalg_eig_symmetric(a)?;
    Ok(EigenDecomposition { values, vectors })
}

/// Coefficients `b₀ … b₁₃` of the degree-13 Padé approximant of `exp`
/// (Higham, "The scaling and squaring method for the matrix exponential
/// revisited", SIAM J. Matrix Anal. Appl. 26, 2005, eq. 2.4).
const PADE13: [f64; 14] = [
    64_764_752_532_480_000.0,
    32_382_376_266_240_000.0,
    7_771_770_303_897_600.0,
    1_187_353_796_428_800.0,
    129_060_195_264_000.0,
    10_559_470_521_600.0,
    670_442_572_800.0,
    33_522_128_640.0,
    1_323_241_920.0,
    40_840_800.0,
    960_960.0,
    16_380.0,
    182.0,
    1.0,
];

/// Higham's `θ₁₃`: the largest `‖A‖₁` for which the degree-13 Padé
/// approximant of `exp(A)` is accurate to `f64` rounding.
const THETA13: f64 = 5.371_920_351_148_152;

/// The most squarings [`expm_with_squarings`] accepts: `2^-1074` is the
/// smallest positive `f64`, so the scale `2^-s` is never zero. A matrix of
/// order below 2048 with finite elements needs at most 1035.
pub const MAX_EXPM_SQUARINGS: u32 = 1074;

/// The number of squarings [`expm`] uses for a matrix with 1-norm `norm_1`.
///
/// The 1-norm is the largest absolute column sum; the count is the least `s >= 0` with
/// `norm_1 / 2^s <= θ₁₃ ≈ 5.37`, at most [`MAX_EXPM_SQUARINGS`]. Traced
/// code passes it, from a bound on the norm, to [`expm_with_squarings`].
/// NaN gives 0.
pub fn expm_squarings(norm_1: f64) -> u32 {
    halvings_to(norm_1, THETA13)
}

/// The least `s` with `x / 2^s <= limit`, at most [`MAX_EXPM_SQUARINGS`].
fn halvings_to(x: f64, limit: f64) -> u32 {
    let mut s = 0;
    let mut scaled = x;
    while scaled > limit && s < MAX_EXPM_SQUARINGS {
        scaled *= 0.5;
        s += 1;
    }
    s
}

/// `2^-11`: column sums are taken of scaled elements, so a sum of up to
/// 2048 finite elements cannot overflow; [`expm`] refuses larger orders
/// at compile time. Scaling by a power of two is exact.
const COLUMN_SUM_SCALE: f64 = 1.0 / 2048.0;

/// The matrix exponential `exp(A) = Σ Aⁿ / n!`.
///
/// Scaling and squaring with the degree-13 Padé approximant (Higham 2005): `exp(A) =
/// r₁₃(A / 2ˢ)^(2ˢ)`, with `s` from the values, as [`expm_squarings`]. It
/// is accurate to a small multiple of `ε` for well-conditioned problems.
///
/// The squaring count depends on the values, so a traced matrix, whose
/// values are not known, needs [`expm_with_squarings`] instead.
///
/// ```
/// use atlas::linalg::{Matrix2, expm};
///
/// // exp of the rotation generator [[0, -θ], [θ, 0]] is the rotation by θ.
/// let theta = 0.75_f64;
/// let r = expm(&Matrix2::new(0.0, -theta, theta, 0.0))?;
/// assert!((r[(1, 0)] - libm::sin(theta)).abs() < 1e-15);
/// # Ok::<(), atlas::linalg::LinalgError>(())
/// ```
///
/// # Errors
/// [`LinalgError::NotFinite`] if an element known now is not finite;
/// [`LinalgError::UnknownValues`] if any element is not known now (a
/// traced matrix); with `f64`, [`LinalgError::Overflow`] if the result is
/// beyond the `f64` range.
pub fn expm<T: Float, const N: usize>(
    a: &SMatrix<T, N, N>,
) -> Result<SMatrix<T, N, N>, LinalgError> {
    // The scaled column sums below cannot overflow for orders up to 2048.
    const { assert!(N <= 2048, "expm supports matrices up to 2048x2048") };
    check_finite(a)?;
    let values = known(a).ok_or(LinalgError::UnknownValues)?;
    // The 1-norm times 2^-11, which stays finite where the norm itself
    // would overflow (two elements near f64::MAX in one column).
    let scaled_norm = values
        .column_iter()
        .map(|c| c.iter().fold(0.0, |s, x| s + x.abs() * COLUMN_SUM_SCALE))
        .fold(0.0, f64::max);
    expm_with_squarings(a, halvings_to(scaled_norm, THETA13 * COLUMN_SUM_SCALE))
}

/// The matrix exponential with a squaring count chosen by the caller.
///
/// It computes `r₁₃(A / 2ˢ)^(2ˢ)`, the same computation as [`expm`] on every lane, so
/// it traces. Choose `squarings` with [`expm_squarings`] from a bound on
/// `‖A‖₁` over the inputs the trace will see: too few lose accuracy once
/// `‖A‖₁ / 2ˢ` exceeds `θ₁₃ ≈ 5.37`; each extra one costs a matrix product
/// and a little rounding.
///
/// # Errors
/// [`LinalgError::TooManySquarings`] for more than
/// [`MAX_EXPM_SQUARINGS`]; [`LinalgError::NotFinite`] if an element known
/// now is not finite; with `f64`, [`LinalgError::Overflow`] if the result
/// is beyond the `f64` range, and [`LinalgError::Singular`] if the Padé
/// denominator is, which happens only with far too few squarings.
pub fn expm_with_squarings<T: Float, const N: usize>(
    a: &SMatrix<T, N, N>,
    squarings: u32,
) -> Result<SMatrix<T, N, N>, LinalgError> {
    if squarings > MAX_EXPM_SQUARINGS {
        return Err(LinalgError::TooManySquarings {
            max: MAX_EXPM_SQUARINGS,
        });
    }
    check_finite(a)?;
    let scale = libm::exp2(-f64::from(squarings));
    let a1 = a.map(|x| x * scale);
    let coefficient = |n: usize| T::from(PADE13[n]);
    let identity = SMatrix::<T, N, N>::identity();
    let a2 = a1 * a1;
    let a4 = a2 * a2;
    let a6 = a4 * a2;
    let u = a1
        * (a6 * (a6 * coefficient(13) + a4 * coefficient(11) + a2 * coefficient(9))
            + a6 * coefficient(7)
            + a4 * coefficient(5)
            + a2 * coefficient(3)
            + identity * coefficient(1));
    let v = a6 * (a6 * coefficient(12) + a4 * coefficient(10) + a2 * coefficient(8))
        + a6 * coefficient(6)
        + a4 * coefficient(4)
        + a2 * coefficient(2)
        + identity * coefficient(0);
    let mut x = solve(&(v - u), &(v + u))?;
    for _ in 0..squarings {
        x = x * x;
    }
    if x.iter()
        .any(|e| e.constant().is_some_and(|v| !v.is_finite()))
    {
        return Err(LinalgError::Overflow);
    }
    Ok(x)
}
