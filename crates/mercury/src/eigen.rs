//! Eigen-decomposition of small square matrices: numeric for `f64`, closed
//! forms for traced symmetric 1×1 to 3×3 matrices.

use nalgebra::{DMatrix, SMatrix, SVector, Vector2, Vector3};

use crate::{Error, Result, Scalar, ge, gt, if_else};

/// Eigenvalues in ascending order and matching unit eigenvectors as
/// columns: `A vectors[:, i] = values[i] · vectors[:, i]`.
///
/// An eigenvector's sign is not specified.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EigenDecomposition<T: Scalar, const N: usize> {
    /// The eigenvalues, ascending.
    pub values: SVector<T, N>,
    /// The eigenvectors, one unit column per eigenvalue.
    pub vectors: SMatrix<T, N, N>,
}

/// Eigen-decomposition of a symmetric matrix: real eigenvalues in
/// ascending order with orthonormal eigenvectors.
///
/// - **`f64`**: nalgebra's symmetric QR algorithm, any `N`. Repeated
///   eigenvalues get an orthonormal basis of their eigenspace.
/// - **[`Sym`](crate::Sym)**: branch-free closed forms for `N ≤ 3`, as in
///   Metis: the trigonometric cubic solution for the eigenvalues, cross
///   products of the shifted rows for the eigenvectors. Repeated
///   eigenvalues still give an orthonormal basis (where Metis divides zero
///   by zero). The closed forms read only the upper triangle. Near a double
///   eigenvalue of a 3×3 matrix the cubic's `acos` is ill-conditioned, so
///   the pair is accurate to about `sqrt(ε) · max|A|`, not `ε · max|A|`.
///
/// ```
/// use mercury::linalg::{Matrix2, eig_symmetric};
///
/// let e = eig_symmetric(&Matrix2::new(2.0, 1.0, 1.0, 2.0))?;
/// assert!((e.values[0] - 1.0).abs() < 1e-15 && (e.values[1] - 3.0).abs() < 1e-15);
/// # Ok::<(), mercury::Error>(())
/// ```
///
/// # Errors
/// With `f64`, [`Error::Invalid`] if `A` is not symmetric to within
/// `1e-12 · max|A|`, or not finite. With `Sym`, [`Error::Invalid`] for
/// `N > 3`.
pub fn eig_symmetric<T: Scalar, const N: usize>(
    a: &SMatrix<T, N, N>,
) -> Result<EigenDecomposition<T, N>> {
    let (values, vectors) = T::eig_symmetric_dense(a.as_slice(), N)?;
    Ok(EigenDecomposition {
        values: SVector::from_column_slice(&values),
        vectors: SMatrix::from_column_slice(&vectors),
    })
}

/// Eigen-decomposition of a general square matrix with a real spectrum,
/// eigenvalues ascending.
///
/// A repeated eigenvalue gets independent eigenvectors spanning its
/// eigenspace. Only `f64`: CasADi has no traced general eigensolver.
///
/// # Errors
/// [`Error::Invalid`] if an eigenvalue is complex (imaginary part above
/// `1e-10 · max|A|`), the matrix is defective (a repeated eigenvalue
/// with fewer independent eigenvectors than its multiplicity) or `A` is
/// not finite; always for
/// [`Sym`](crate::Sym), pointing to [`eig_symmetric`].
pub fn eig<T: Scalar, const N: usize>(a: &SMatrix<T, N, N>) -> Result<EigenDecomposition<T, N>> {
    let (values, vectors) = T::eig_dense(a.as_slice(), N)?;
    Ok(EigenDecomposition {
        values: SVector::from_column_slice(&values),
        vectors: SMatrix::from_column_slice(&vectors),
    })
}

/// Sorts eigenpairs ascending by value; vectors are column-major `n × n`.
fn sorted(values: &[f64], vectors: &[f64], n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| values[i].total_cmp(&values[j]));
    let values = order.iter().map(|&i| values[i]).collect();
    let vectors = order
        .iter()
        .flat_map(|&i| vectors[i * n..(i + 1) * n].iter().copied())
        .collect();
    (values, vectors)
}

fn finite(a: &[f64], what: &str) -> Result<()> {
    if a.iter().all(|x| x.is_finite()) {
        Ok(())
    } else {
        Err(Error::Invalid(format!("{what}: the matrix is not finite")))
    }
}

/// The `f64` lane of [`eig_symmetric`].
/// The boundary checks of [`eig_symmetric`]: finite and symmetric to
/// within `1e-12 · max|A|`.
fn check_symmetric(a: &[f64], n: usize) -> Result<()> {
    finite(a, "eig_symmetric")?;
    let scale = a.iter().fold(0.0_f64, |s, x| s.max(x.abs()));
    for c in 0..n {
        for r in c + 1..n {
            if (a[c * n + r] - a[r * n + c]).abs() > 1e-12 * scale {
                return Err(Error::Invalid(
                    "eig_symmetric: the matrix is not symmetric".to_owned(),
                ));
            }
        }
    }
    Ok(())
}

/// The `f64` lane of [`eig_symmetric`].
pub(crate) fn symmetric_native(a: &[f64], n: usize) -> Result<(Vec<f64>, Vec<f64>)> {
    check_symmetric(a, n)?;
    let m = DMatrix::from_column_slice(n, n, a);
    if n == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    let e = m.symmetric_eigen();
    Ok(sorted(
        e.eigenvalues.as_slice(),
        e.eigenvectors.as_slice(),
        n,
    ))
}

/// The `f64` lane of [`eig`]: real Schur form for the eigenvalues, then the
/// null space of `A - λ I` from its SVD for each distinct eigenvalue.
pub(crate) fn general_native(a: &[f64], n: usize) -> Result<(Vec<f64>, Vec<f64>)> {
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
fn unit_or<T: Scalar, const N: usize>(
    v: &SVector<T, N>,
    fallback: &SVector<T, N>,
) -> SVector<T, N> {
    let n2 = crate::linalg::inner(v, v);
    let ok = gt(n2, T::zero());
    let n = if_else(ok, n2, T::one()).sqrt();
    v.zip_map(fallback, |x, f| if_else(ok, x / n, f))
}

/// `if condition { a } else { b }` element-wise.
fn pick<T: Scalar, const R: usize, const C: usize>(
    condition: T,
    a: &SMatrix<T, R, C>,
    b: &SMatrix<T, R, C>,
) -> SMatrix<T, R, C> {
    a.zip_map(b, |x, y| if_else(condition, x, y))
}

/// The closed forms behind traced [`eig_symmetric`], written once over
/// `Scalar` with no branches on values.
pub(crate) fn symmetric_closed_form<T: Scalar>(a: &[T], n: usize) -> Result<(Vec<T>, Vec<T>)> {
    // A matrix known while tracing gets the native lane's checks; one only
    // known at evaluation reads its upper triangle.
    if let Some(known) = a.iter().map(|x| x.constant()).collect::<Option<Vec<f64>>>() {
        check_symmetric(&known, n)?;
    }
    match n {
        0 => Ok((Vec::new(), Vec::new())),
        1 => Ok((vec![a[0]], vec![T::one()])),
        2 => Ok(closed_form_2(a)),
        3 => Ok(closed_form_3(a)),
        _ => Err(Error::Invalid(format!(
            "eig_symmetric: traced matrices are limited to 3x3, got {n}x{n}"
        ))),
    }
}

fn closed_form_2<T: Scalar>(a: &[T]) -> (Vec<T>, Vec<T>) {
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
    (vec![low, high], vec![v0[0], v0[1], v1[0], v1[1]])
}

#[allow(clippy::many_single_char_names)] // The names of the closed form.
#[allow(clippy::suspicious_operation_groupings)] // A cofactor expansion of B.
fn closed_form_3<T: Scalar>(a: &[T]) -> (Vec<T>, Vec<T>) {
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
    let mut vectors = Vec::with_capacity(9);
    for column in [first, middle, last] {
        vectors.extend(column.iter().copied());
    }
    (vec![low, mid, high], vectors)
}
