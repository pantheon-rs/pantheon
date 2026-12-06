//! The `f64` lane of [`linalg`](crate::linalg)'s `solve`, `det` and
//! `eig_symmetric`: Gaussian elimination with partial pivoting and cyclic
//! Jacobi rotations, on fixed-size copies, so nothing allocates.
//!
//! These choose pivots and rotations by comparing values, which only a
//! numeric scalar can do. A symbolic scalar supplies its own branch-free
//! versions through the same [`Real`](crate::Real) hooks.

// A, B, X, U, S and the rotation's p, q, c, s are the textbook names.
#![allow(clippy::many_single_char_names)]

use crate::linalg::{LinalgError, SMatrix, SVector};

/// Whether every element is finite.
fn finite<const R: usize, const C: usize>(a: &SMatrix<f64, R, C>) -> bool {
    a.iter().all(|x| x.is_finite())
}

/// The row in `from..N` with the largest `|a[(row, col)]|`, the first on a
/// tie.
fn pivot_row<const N: usize, const C: usize>(
    a: &SMatrix<f64, N, C>,
    col: usize,
    from: usize,
) -> usize {
    let mut best = from;
    for row in from + 1..N {
        if a[(row, col)].abs() > a[(best, col)].abs() {
            best = row;
        }
    }
    best
}

/// The binary exponent `e` with `max|a| = f · 2^e`, `f` in `[0.5, 1)`;
/// zero for the zero matrix. Scaling by `2^-e` is exact.
fn exponent<const R: usize, const C: usize>(a: &SMatrix<f64, R, C>) -> i32 {
    let largest = a.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
    libm::frexp(largest).1
}

/// `a` times `2^e`, element by element: exact unless an element leaves
/// the normal range.
fn scaled<const R: usize, const C: usize>(a: &SMatrix<f64, R, C>, e: i32) -> SMatrix<f64, R, C> {
    a.map(|x| libm::scalbn(x, e))
}

/// Solves `A X = B` by Gaussian elimination with partial pivoting, every
/// column of `B` at once.
///
/// `A` is scaled by a power of two, exactly, so its largest element lies
/// in `[0.5, 1)`, and `B` by the same power: the system is unchanged and
/// the solution comes out at its own scale. An entry of `B` lost to
/// underflow there contributes less to `X` than the smallest subnormal,
/// times the conditioning of the scaled `A`. Only when that pass overflows
/// is `B` scaled on its own, largest element into `[0.5, 1)`, and the
/// solution rescaled; [`LinalgError::Overflow`] means that failed too. `A`
/// is numerically singular when a pivot is at most `N · ε · max|A|`.
pub(crate) fn solve<const N: usize, const M: usize>(
    a: &SMatrix<f64, N, N>,
    b: &SMatrix<f64, N, M>,
) -> Result<SMatrix<f64, N, M>, LinalgError> {
    if !finite(a) || !finite(b) {
        return Err(LinalgError::NotFinite);
    }
    let ea = exponent(a);
    let u = scaled(a, -ea);
    // (2^-ea A) X = 2^-ea B, the same system.
    let x = eliminate(u, scaled(b, -ea))?;
    if finite(&x) {
        return Ok(x);
    }
    // (2^-ea A) Y = 2^-eb B, so X = 2^(eb - ea) Y: no intermediate
    // overflows, at the cost of entries of B far below its largest.
    let eb = exponent(b);
    let x = scaled(&eliminate(u, scaled(b, -eb))?, eb - ea);
    if finite(&x) {
        Ok(x)
    } else {
        Err(LinalgError::Overflow)
    }
}

/// Solves `U Y = B` for `U` scaled so its largest element lies in
/// `[0.5, 1)`, or reports it singular. The result may be non-finite.
fn eliminate<const N: usize, const M: usize>(
    mut u: SMatrix<f64, N, N>,
    mut y: SMatrix<f64, N, M>,
) -> Result<SMatrix<f64, N, M>, LinalgError> {
    let largest = u.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
    #[allow(clippy::cast_precision_loss)] // Matrix orders are far below 2^52.
    let tiny = N as f64 * f64::EPSILON * largest;

    // Forward elimination: `u` becomes upper triangular and `y` follows.
    for col in 0..N {
        let pivot = pivot_row(&u, col, col);
        // Written so that the zero matrix is singular too.
        if u[(pivot, col)].abs() <= tiny {
            return Err(LinalgError::Singular);
        }
        u.swap_rows(pivot, col);
        y.swap_rows(pivot, col);
        let p = u[(col, col)];
        for row in col + 1..N {
            let factor = u[(row, col)] / p;
            for c in col + 1..N {
                u[(row, c)] -= factor * u[(col, c)];
            }
            for k in 0..M {
                y[(row, k)] -= factor * y[(col, k)];
            }
        }
    }

    // Back substitution.
    for row in (0..N).rev() {
        for k in 0..M {
            let mut s = y[(row, k)];
            for c in row + 1..N {
                s -= u[(row, c)] * y[(c, k)];
            }
            y[(row, k)] = s / u[(row, row)];
        }
    }
    Ok(y)
}

/// The determinant, by Gaussian elimination with partial pivoting and no
/// singularity threshold: exactly singular input gives `±0`, a NaN entry
/// NaN, and the empty matrix 1.
pub(crate) fn determinant<const N: usize>(m: &SMatrix<f64, N, N>) -> f64 {
    let mut a = *m;
    let mut det = 1.0;
    for k in 0..N {
        let pivot = pivot_row(&a, k, k);
        if pivot != k {
            a.swap_rows(pivot, k);
            det = -det;
        }
        let p = a[(k, k)];
        det *= p;
        if p == 0.0 {
            return det;
        }
        for i in k + 1..N {
            let factor = a[(i, k)] / p;
            for j in k + 1..N {
                a[(i, j)] -= factor * a[(k, j)];
            }
        }
    }
    det
}

/// Sweeps allowed before [`symmetric_eigen`] gives up. Jacobi converges
/// quadratically once the off-diagonal part is small, typically in 5 to 10
/// sweeps for the orders flight code uses; the cap only bounds the loop.
const MAX_SWEEPS: usize = 64;

/// Eigenvalues (ascending) and orthonormal eigenvectors (columns) of the
/// symmetric `a`, read from its upper triangle, by cyclic Jacobi rotations.
///
/// The matrix is first scaled by a power of two, exactly, so its largest
/// element lies in `[0.5, 1)` and no rotation overflows; undoing the scale
/// overflows only for an eigenvalue beyond `f64::MAX`, which is
/// [`LinalgError::Overflow`]. Each rotation zeroes one off-diagonal pair.
/// A sweep rotates every pair larger than `ε · ‖A‖_F / N`, and the
/// iteration stops after a sweep that rotates nothing. The off-diagonal
/// part left is then below `ε · ‖A‖_F`, which moves each eigenvalue by at
/// most that (Weyl's inequality); with the rounding of the rotations
/// themselves, the eigenvalues are accurate to a small multiple of
/// `ε · ‖A‖_F`.
///
/// The caller checks that `a` is finite and symmetric.
pub(crate) fn symmetric_eigen<const N: usize>(
    a: &SMatrix<f64, N, N>,
) -> Result<(SVector<f64, N>, SMatrix<f64, N, N>), LinalgError> {
    let mut vectors = SMatrix::<f64, N, N>::identity();
    if a.iter().all(|&x| x == 0.0) {
        return Ok((SVector::zeros(), vectors));
    }
    let e = exponent(a);
    // The symmetric matrix the upper triangle describes, scaled.
    let mut s = SMatrix::<f64, N, N>::from_fn(|i, j| libm::scalbn(a[(i.min(j), i.max(j))], -e));
    let frobenius = s.iter().fold(0.0, |acc, x| acc + x * x);
    #[allow(clippy::cast_precision_loss)] // Matrix orders are far below 2^52.
    let threshold = f64::EPSILON * libm::sqrt(frobenius) / N as f64;

    let mut converged = false;
    for _ in 0..MAX_SWEEPS {
        let mut rotated = false;
        for p in 0..N {
            for q in p + 1..N {
                if s[(p, q)].abs() > threshold {
                    rotate(&mut s, &mut vectors, p, q);
                    rotated = true;
                }
            }
        }
        if !rotated {
            converged = true;
            break;
        }
    }
    if !converged {
        return Err(LinalgError::NotConverged);
    }

    let mut values = SVector::<f64, N>::from_fn(|i, _| libm::scalbn(s[(i, i)], e));
    if !finite(&values) {
        return Err(LinalgError::Overflow);
    }
    // Insertion sort, ascending, carrying the eigenvector columns along.
    for i in 1..N {
        let mut j = i;
        while j > 0 && values[j - 1] > values[j] {
            values.swap_rows(j - 1, j);
            vectors.swap_columns(j - 1, j);
            j -= 1;
        }
    }
    Ok((values, vectors))
}

/// Applies the Jacobi rotation in the `(p, q)` plane that zeroes `s[(p, q)]`:
/// `S ← Jᵀ S J` and `V ← V J`, with `J` the identity except
/// `J_pp = J_qq = c`, `J_pq = s`, `J_qp = -s`.
///
/// The angle solves `t² + 2θt − 1 = 0` for `t = tan φ`, with
/// `θ = (S_qq − S_pp) / (2 S_pq)`; the smaller root keeps `|φ| ≤ π/4`, so
/// the rotation moves the matrix as little as possible.
fn rotate<const N: usize>(
    s: &mut SMatrix<f64, N, N>,
    vectors: &mut SMatrix<f64, N, N>,
    p: usize,
    q: usize,
) {
    // The diagonal is at most N in magnitude after scaling, and only pairs
    // above `ε · ‖A‖_F / N` with `‖A‖_F ≥ 0.5` are rotated, so
    // `|θ| < 2 N² / ε` and `θ²` cannot overflow.
    let theta = (s[(q, q)] - s[(p, p)]) / (2.0 * s[(p, q)]);
    let t = 1.0 / (theta.abs() + libm::sqrt(theta * theta + 1.0));
    let t = if theta < 0.0 { -t } else { t };
    let c = 1.0 / libm::sqrt(t * t + 1.0);
    let sn = t * c;
    for k in 0..N {
        let (kp, kq) = (s[(k, p)], s[(k, q)]);
        s[(k, p)] = c * kp - sn * kq;
        s[(k, q)] = sn * kp + c * kq;
    }
    for k in 0..N {
        let (pk, qk) = (s[(p, k)], s[(q, k)]);
        s[(p, k)] = c * pk - sn * qk;
        s[(q, k)] = sn * pk + c * qk;
    }
    // Exactly zero, as the rotation makes it in exact arithmetic.
    s[(p, q)] = 0.0;
    s[(q, p)] = 0.0;
    for k in 0..N {
        let (kp, kq) = (vectors[(k, p)], vectors[(k, q)]);
        vectors[(k, p)] = c * kp - sn * kq;
        vectors[(k, q)] = sn * kp + c * kq;
    }
}
