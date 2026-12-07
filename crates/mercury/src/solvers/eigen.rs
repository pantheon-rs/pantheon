//! Eigen-decomposition beyond Atlas: the numeric general [`eig`], and the
//! branch-free closed forms behind traced
//! [`eig_symmetric`](crate::linalg::eig_symmetric) for 1×1 to 3×3.

use atlas::linalg::{EigenDecomposition, LinalgError};
use nalgebra::{DMatrix, SMatrix, SVector, Vector2, Vector3};

use crate::{Error, Float, Result, ge, gt, if_else};

/// Eigen-decomposition of a general square matrix with a real spectrum,
/// eigenvalues ascending.
///
/// A repeated eigenvalue gets independent eigenvectors spanning its
/// eigenspace. Only `f64`: CasADi has no traced general eigensolver, so
/// traced symmetric matrices use
/// [`eig_symmetric`](crate::linalg::eig_symmetric):
///
/// ```compile_fail
/// # use mercury::{Sym, linalg::{Matrix2, eig}};
/// fn traced(m: &Matrix2<Sym>) {
///     let _ = eig(m);
/// }
/// ```
///
/// # Errors
/// [`Error::Invalid`] if an eigenvalue is complex (imaginary part above
/// `1e-10 · max|A|`), the matrix is defective (a repeated eigenvalue
/// with fewer independent eigenvectors than its multiplicity) or `A` is
/// not finite.
pub fn eig<const N: usize>(a: &SMatrix<f64, N, N>) -> Result<EigenDecomposition<f64, N>> {
    let (values, vectors) = general_native(a.as_slice(), N)?;
    Ok(EigenDecomposition {
        values: SVector::from_column_slice(&values),
        vectors: SMatrix::from_column_slice(&vectors),
    })
}

fn finite(a: &[f64], what: &str) -> Result<()> {
    if a.iter().all(|x| x.is_finite()) {
        Ok(())
    } else {
        Err(Error::Invalid(format!("{what}: the matrix is not finite")))
    }
}

/// The `f64` lane of [`eig`]: real Schur form for the eigenvalues, then the
/// null space of `A - λ I` from its SVD for each distinct eigenvalue.
fn general_native(a: &[f64], n: usize) -> Result<(Vec<f64>, Vec<f64>)> {
    finite(a, "eig")?;
    if n == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    let matrix = DMatrix::from_column_slice(n, n, a);
    // Tolerances relative to the matrix's own scale, so that a uniformly
    // scaled matrix gets the same answer.
    let scale = matrix.amax();
    if scale == 0.0 {
        return Ok((
            vec![0.0; n],
            DMatrix::<f64>::identity(n, n).as_slice().to_vec(),
        ));
    }
    let complex = matrix.complex_eigenvalues();
    if let Some(z) = complex.iter().find(|z| z.im.abs() > 1e-10 * scale) {
        return Err(Error::Invalid(format!(
            "eig: complex eigenvalue {} {:+}i is not supported",
            z.re, z.im
        )));
    }
    let mut values: Vec<f64> = complex.iter().map(|z| z.re).collect();
    values.sort_by(f64::total_cmp);
    let cluster = 1e-8 * scale;
    let mut vectors = Vec::with_capacity(n * n);
    let mut i = 0;
    while i < n {
        // A run of values within the cluster tolerance is one eigenvalue.
        let mut j = i + 1;
        while j < n && values[j] - values[j - 1] <= cluster {
            j += 1;
        }
        // The mean as the first value plus the mean deviation from it: the
        // deviations are within the cluster tolerance, so this neither
        // overflows near f64::MAX nor rounds subnormal values to zero.
        let count = crate::scalar::count(j - i);
        let lambda = values[i]
            + values[i + 1..j]
                .iter()
                .map(|v| (v - values[i]) / count)
                .sum::<f64>();
        let shifted = &matrix - DMatrix::identity(n, n) * lambda;
        let svd = shifted.svd(false, true);
        let v_t = svd
            .v_t
            .ok_or_else(|| Error::Invalid("eig: SVD failed".to_owned()))?;
        // Right singular vectors for the smallest singular values.
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&p, &q| svd.singular_values[p].total_cmp(&svd.singular_values[q]));
        for &k in order.iter().take(j - i) {
            // A null vector has a singular value at rounding level; one
            // well above it means the eigenspace is too small. NaN fails.
            let sigma = svd.singular_values[k];
            if sigma.is_nan() || sigma > 1e-6 * scale {
                return Err(Error::Invalid(format!(
                    "eig: the matrix is defective at eigenvalue {lambda}: \
                     too few independent eigenvectors"
                )));
            }
            vectors.extend(v_t.row(k).iter().copied());
        }
        i = j;
    }
    Ok((values, vectors))
}

/// `v / |v|`, or `fallback` where `|v|` is zero.
fn unit_or<T: Float, const N: usize>(v: &SVector<T, N>, fallback: &SVector<T, N>) -> SVector<T, N> {
    let n2 = crate::linalg::inner(v, v);
    let ok = gt(n2, T::zero());
    let n = if_else(ok, n2, T::one()).sqrt();
    v.zip_map(fallback, |x, f| if_else(ok, x / n, f))
}

/// `if condition { a } else { b }` element-wise.
fn pick<T: Float, const R: usize, const C: usize>(
    condition: T,
    a: &SMatrix<T, R, C>,
    b: &SMatrix<T, R, C>,
) -> SMatrix<T, R, C> {
    a.zip_map(b, |x, y| if_else(condition, x, y))
}

/// The closed forms behind traced
/// [`eig_symmetric`](crate::linalg::eig_symmetric), written once over
/// `Float` with no branches on values, as in Metis: the trigonometric cubic
/// solution for the eigenvalues, cross products of the shifted rows for the
/// eigenvectors. Repeated eigenvalues still give an orthonormal basis
/// (where Metis divides zero by zero). They read only the upper triangle.
/// Near a double eigenvalue of a 3×3 matrix the cubic's `acos` is
/// ill-conditioned, so the pair is accurate to about `sqrt(ε) · max|A|`,
/// not `ε · max|A|`.
pub(crate) fn symmetric_closed_form<T: Float, const N: usize>(
    a: &SMatrix<T, N, N>,
) -> std::result::Result<(SVector<T, N>, SMatrix<T, N, N>), LinalgError> {
    match N {
        0 | 1 => Ok((a.diagonal(), SMatrix::identity())),
        2 => {
            let (values, vectors) = closed_form_2(a.as_slice());
            Ok((
                SVector::from_column_slice(&values),
                SMatrix::from_column_slice(&vectors),
            ))
        }
        3 => {
            let (values, vectors) = closed_form_3(a.as_slice());
            Ok((
                SVector::from_column_slice(&values),
                SMatrix::from_column_slice(&vectors),
            ))
        }
        _ => Err(LinalgError::TooLarge { max: 3 }),
    }
}

fn closed_form_2<T: Float>(a: &[T]) -> ([T; 2], [T; 4]) {
    let (a00, a01, a11) = (a[0], a[2], a[3]);
    let half = T::from(0.5);
    let mean = (a00 + a11) * half;
    let d = (a00 - a11) * half;
    let r = (d * d + a01 * a01).sqrt();
    let (low, high) = (mean - r, mean + r);
    // Null vectors of the rows of A - low I; the longer one is accurate.
    let first = Vector2::new(a01, low - a00);
    let second = Vector2::new(low - a11, a01);
    let longer = pick(
        ge(
            crate::linalg::inner(&first, &first),
            crate::linalg::inner(&second, &second),
        ),
        &first,
        &second,
    );
    let v0 = unit_or(&longer, &Vector2::new(T::one(), T::zero()));
    let v1 = Vector2::new(-v0[1], v0[0]);
    ([low, high], [v0[0], v0[1], v1[0], v1[1]])
}

#[allow(clippy::many_single_char_names)] // The names of the closed form.
#[allow(clippy::suspicious_operation_groupings)] // A cofactor expansion of B.
fn closed_form_3<T: Float>(a: &[T]) -> ([T; 3], [T; 9]) {
    let m = |i: usize, j: usize| a[i.min(j) + 3 * i.max(j)];
    let (zero, one) = (T::zero(), T::one());
    let three = T::from(3.0);

    // Eigenvalues: A = q I + p B with tr B = 0, |B|_F² = 6, and the
    // eigenvalues of B are 2 cos(φ + 2πk/3) with cos 3φ = det(B) / 2.
    let q = (m(0, 0) + m(1, 1) + m(2, 2)) / three;
    let off = m(0, 1) * m(0, 1) + m(0, 2) * m(0, 2) + m(1, 2) * m(1, 2);
    let (b00, b11, b22) = (m(0, 0) - q, m(1, 1) - q, m(2, 2) - q);
    let p2 = b00 * b00 + b11 * b11 + b22 * b22 + T::from(2.0) * off;
    let spread = gt(p2, zero);
    let p = if_else(spread, (p2 / T::from(6.0)).sqrt(), one);
    let det_b = (b00 * (b11 * b22 - m(1, 2) * m(1, 2))
        - m(0, 1) * (m(0, 1) * b22 - m(1, 2) * m(0, 2))
        + m(0, 2) * (m(0, 1) * m(1, 2) - b11 * m(0, 2)))
        / (p * p * p);
    let r = crate::clamp(det_b * T::from(0.5), -one, one);
    let phi = r.acos() / three;
    let two_p = T::from(2.0) * p;
    let high = if_else(spread, q + two_p * phi.cos(), q);
    let low = if_else(
        spread,
        q + two_p * (phi + T::from(2.0 * std::f64::consts::FRAC_PI_3)).cos(),
        q,
    );
    let mid = if_else(spread, three * q - high - low, q);

    let shifted = |lambda: T| {
        [
            Vector3::new(m(0, 0) - lambda, m(0, 1), m(0, 2)),
            Vector3::new(m(0, 1), m(1, 1) - lambda, m(1, 2)),
            Vector3::new(m(0, 2), m(1, 2), m(2, 2) - lambda),
        ]
    };
    let e = [
        Vector3::new(one, zero, zero),
        Vector3::new(zero, one, zero),
        Vector3::new(zero, zero, one),
    ];

    // Start from the end eigenvalue farther from the middle one: it is
    // simple unless all three coincide.
    let top_first = ge(high - mid, mid - low);
    let end = if_else(top_first, high, low);
    let rows = shifted(end);
    let crosses = [
        rows[0].cross(&rows[1]),
        rows[0].cross(&rows[2]),
        rows[1].cross(&rows[2]),
    ];
    let norms = crosses.map(|c| crate::linalg::inner(&c, &c));
    let best01 = pick(gt(norms[1], norms[0]), &crosses[1], &crosses[0]);
    let n01 = norms[1].max(norms[0]);
    let best = pick(gt(norms[2], n01), &crosses[2], &best01);
    let w = unit_or(&best, &e[0]);

    // An orthonormal basis (u, v) of the plane orthogonal to w.
    let x_larger = ge(w[0].abs(), w[1].abs());
    let u = unit_or(
        &pick(
            x_larger,
            &Vector3::new(-w[2], zero, w[0]),
            &Vector3::new(zero, w[2], -w[1]),
        ),
        &e[1],
    );
    let v = w.cross(&u);

    // The middle eigenvector solves the 2x2 problem in that plane.
    let sym = nalgebra::Matrix3::from_fn(m);
    let (au, av) = (sym * u, sym * v);
    let m00 = crate::linalg::inner(&u, &au) - mid;
    let m01 = crate::linalg::inner(&u, &av);
    let m11 = crate::linalg::inner(&v, &av) - mid;
    let from_row0 = u * m01 - v * m00;
    let from_row1 = u * m11 - v * m01;
    let longer = pick(
        ge(
            crate::linalg::inner(&from_row0, &from_row0),
            crate::linalg::inner(&from_row1, &from_row1),
        ),
        &from_row0,
        &from_row1,
    );
    let middle = unit_or(&longer, &u);
    let other = w.cross(&middle);

    let first = pick(top_first, &other, &w);
    let last = pick(top_first, &w, &other);
    let vectors = [
        first[0], first[1], first[2], middle[0], middle[1], middle[2], last[0], last[1], last[2],
    ];
    ([low, mid, high], vectors)
}
