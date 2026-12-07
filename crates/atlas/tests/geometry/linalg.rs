//! The norms written over `Float`, nalgebra's arithmetic on fixed-size
//! types through the `Float` bound alone, and the `f64` lane of `solve`,
//! `inv`, `det`, `pinv` and `eig_symmetric` against exact answers.

use atlas::Float;
use atlas::linalg::{
    EigenDecomposition, LinalgError, Matrix2, Matrix3, SMatrix, SVector, Vector2, Vector3, det,
    eig_symmetric, inner, inv, norm, normalize, pinv, solve,
};

use super::{MaxError, close};

/// A rigid-body velocity written only against `T: Float`: `R (v + ω × r)`.
fn point_velocity<T: Float>(
    rotation: &Matrix3<T>,
    v: &Vector3<T>,
    omega: &Vector3<T>,
    r: &Vector3<T>,
) -> Vector3<T> {
    rotation * (v + omega.cross(r))
}

#[test]
fn inner_is_the_dot_and_frobenius_product() {
    let (a, b) = (Vector3::new(1.0, 2.0, 3.0), Vector3::new(-4.0, 0.5, 2.0));
    assert_eq!(inner(&a, &b), a.dot(&b));
    let m = Matrix2::new(1.0, 2.0, 3.0, 4.0);
    assert_eq!(inner(&m, &m), 30.0);
}

#[test]
fn norm_and_normalize_match_the_definitions() {
    let v = Vector3::new(3.0, 4.0, 12.0);
    assert_eq!(norm(&v), 13.0);
    let u = normalize(&v);
    assert!((u - Vector3::new(3.0, 4.0, 12.0) / 13.0).err() < 1e-16);
    close(norm(&u), 1.0, 1e-16);
    // Frobenius norm of a matrix.
    assert_eq!(norm(&Matrix2::new(1.0, 2.0, 2.0, 4.0)), 5.0);
}

#[test]
fn norms_of_tiny_and_huge_vectors_are_scaled() {
    // Unscaled, the squares underflow to 0 or overflow to infinity.
    for scale in [1e-200, 1e200, f64::from_bits(1)] {
        let v = Vector3::new(3.0, 4.0, 12.0) * scale;
        close(norm(&v), 13.0 * scale, 1e-15 * 13.0 * scale);
        let u = normalize(&v);
        assert!(
            (u - Vector3::new(3.0, 4.0, 12.0) / 13.0).amax() < 1e-15,
            "{scale:e}: {u:?}"
        );
    }
    let big = Vector3::new(f64::MAX, f64::MAX, 0.0);
    assert!(norm(&big).is_infinite(), "the true norm is beyond f64");
    let u = normalize(&big);
    close(u[0], core::f64::consts::FRAC_1_SQRT_2, f64::EPSILON);
    assert_eq!(norm(&Vector3::<f64>::zeros()), 0.0);
    let infinite = Vector3::new(f64::INFINITY, 1.0, 0.0);
    assert!(norm(&infinite).is_nan(), "inf / inf in the scaling");
    assert!(normalize(&infinite).iter().any(|x| x.is_nan()));
}

#[test]
fn normalizing_zero_gives_nan_not_a_panic() {
    let u = normalize(&Vector3::<f64>::zeros());
    assert!(u.iter().all(|x| x.is_nan()));
}

#[test]
fn generic_code_uses_nalgebra_arithmetic() {
    let spin = Vector3::new(0.0, 0.0, 2.0);
    let v = point_velocity(&Matrix3::identity(), &Vector3::x(), &spin, &Vector3::x());
    assert_eq!(v, Vector3::new(1.0, 2.0, 0.0));
}

/// An `N × N` Hilbert matrix, `1 / (i + j + 1)`: condition number about
/// `1e10` at `N = 8`.
fn hilbert<const N: usize>() -> SMatrix<f64, N, N> {
    SMatrix::from_fn(|i, j| 1.0 / f64::from(u32::try_from(i + j + 1).unwrap()))
}

/// `|A X - B| / (max|A| · max|X|)`: the backward error of a solve.
fn relative_residual<const N: usize, const M: usize>(
    a: &SMatrix<f64, N, N>,
    x: &SMatrix<f64, N, M>,
    b: &SMatrix<f64, N, M>,
) -> f64 {
    (a * x - b).err() / (a.amax() * x.amax())
}

#[test]
fn small_systems_have_their_exact_answers() {
    let a = Matrix2::new(2.0, 1.0, 1.0, 2.0);
    let x = solve(&a, &Vector2::new(3.0, 3.0)).unwrap();
    assert!((x - Vector2::new(1.0, 1.0)).err() < 1e-15);
    close(det(&a), 3.0, 1e-15);
    let a_inv = inv(&a).unwrap();
    assert!((a_inv - Matrix2::new(2.0, -1.0, -1.0, 2.0) / 3.0).err() < 1e-15);
    // The pseudo-inverse of a nonsingular matrix is its inverse.
    assert!((pinv(&a).unwrap() - a_inv).err() < 1e-14);
    // Several right-hand sides at once.
    let b = Matrix2::new(3.0, 1.0, 3.0, -1.0);
    let x = solve(&a, &b).unwrap();
    assert!((x - Matrix2::new(1.0, 1.0, 1.0, -1.0)).err() < 1e-15);

    // A permutation needs pivoting; its determinant is its sign.
    let p = Matrix3::new(0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0);
    assert_eq!(det(&p), 1.0);
    assert_eq!(det(&Matrix2::new(0.0, 1.0, 1.0, 0.0)), -1.0);
    assert_eq!(inv(&p).unwrap(), p.transpose());
}

#[test]
fn pinv_is_the_least_squares_and_minimum_norm_solution() {
    // Least squares through (0, 1), (1, 3), (2, 5): y = 1 + 2 x.
    let tall = SMatrix::<f64, 3, 2>::new(1.0, 0.0, 1.0, 1.0, 1.0, 2.0);
    let fit = pinv(&tall).unwrap() * Vector3::new(1.0, 3.0, 5.0);
    assert!((fit - Vector2::new(1.0, 2.0)).err() < 1e-14);
    // Minimum norm: x + y = 2 has least-norm solution (1, 1).
    let wide = SMatrix::<f64, 1, 2>::new(1.0, 1.0);
    let x = pinv(&wide).unwrap() * SMatrix::<f64, 1, 1>::new(2.0);
    assert!((x - Vector2::new(1.0, 1.0)).err() < 1e-15);
    // The Moore-Penrose conditions A A⁺ A = A and A⁺ A A⁺ = A⁺.
    let a = SMatrix::<f64, 4, 2>::new(1.0, 2.0, -1.0, 0.5, 3.0, 1.0, 0.0, -2.0);
    let p = pinv(&a).unwrap();
    assert!((a * p * a - a).err() < 1e-14);
    assert!((p * a * p - p).err() < 1e-14);
}

/// Residuals stay at rounding level as the condition number grows to
/// about 1e10.
#[test]
fn residuals_stay_at_rounding_level_when_ill_conditioned() {
    fn rhs<const N: usize>() -> SMatrix<f64, N, 1> {
        SMatrix::from_fn(|i, _| f64::from(u32::try_from(i).unwrap()) - 1.5)
    }
    let tridiagonal = Matrix3::new(4.0, 1.0, 0.0, 1.0, 4.0, 1.0, 0.0, 1.0, 4.0);
    let x = solve(&tridiagonal, &rhs()).unwrap();
    assert!(relative_residual(&tridiagonal, &x, &rhs()) < 1e-16);
    let x = solve(&hilbert::<4>(), &rhs()).unwrap();
    assert!(relative_residual(&hilbert::<4>(), &x, &rhs()) < 1e-15);
    let x = solve(&hilbert::<8>(), &rhs()).unwrap();
    assert!(relative_residual(&hilbert::<8>(), &x, &rhs()) < 1e-15);
    // det(H4) = 1 / 6048000.
    close(det(&hilbert::<4>()) * 6_048_000.0, 1.0, 1e-9);
    let h = hilbert::<6>();
    assert!((h * inv(&h).unwrap() - SMatrix::<f64, 6, 6>::identity()).err() < 1e-8);
}

#[test]
fn solves_are_scale_invariant() {
    // The singularity threshold is relative to max|A|, so a scaled system
    // is neither rejected nor less accurate.
    let a = Matrix3::new(4.0, 1.0, -0.5, 0.3, 3.0, 0.8, 1.2, -0.7, 5.0);
    let b = Vector3::new(1.0, -2.0, 0.5);
    let x = solve(&a, &b).unwrap();
    for scale in [1e-300, 1e-150, 1e150, 1e300] {
        let scaled = solve(&(a * scale), &(b * scale)).unwrap();
        assert!((scaled - x).err() < 1e-15, "{scale:e}");
    }
}

/// Huge entries whose elimination would overflow unscaled: with a tie
/// for the first pivot, the second pivot of the unscaled matrix is
/// `-h - h = -∞`.
#[test]
fn elimination_never_overflows() {
    let h = 1e308;
    let a = Matrix3::new(h, h, 0.0, h, -h, 0.0, h, 0.0, h / 2.0);
    let x = solve(&a, &Vector3::new(h, 0.0, 0.0)).unwrap();
    assert!((x - Vector3::new(0.5, 0.5, -1.0)).err() < 1e-15, "{x}");
    let tiny = f64::from_bits(1) * 4.0;
    let x = solve(&(a / h * tiny), &(Vector3::new(1.0, 0.0, 0.0) * tiny)).unwrap();
    assert!((x - Vector3::new(0.5, 0.5, -1.0)).err() < 1e-15, "{x}");
}

/// Without row exchanges the first pivot, `1e-20`, would wipe out the
/// second row: `1 - 1e20` rounds to `-1e20` and the answer to `[0, 1]`.
#[test]
fn elimination_pivots_on_the_largest_entry() {
    let x = solve(&Matrix2::new(1e-20, 1.0, 1.0, 1.0), &Vector2::new(1.0, 2.0)).unwrap();
    assert_eq!(x, Vector2::new(1.0, 1.0));
}

/// The exact bits of one pivoting-sensitive solve and determinant (a zero
/// leading pivot and a tiny one, two right-hand sides), so a rewrite of
/// the `f64` kernels that changes the order of operations shows up here.
/// The residual is at rounding level, so these are the answers, not
/// merely stable ones.
#[test]
fn solve_and_det_bits_are_pinned() {
    #[rustfmt::skip]
    let a = SMatrix::<f64, 4, 4>::new(
        0.0, 2.0, 1.0, -3.0,
        1e-3, 1.0, 1.0, 0.5,
        2.0, 1.0, 0.0, 7.0,
        -4.0, 0.25, 3.0, 1.0,
    );
    let b = SMatrix::<f64, 4, 2>::new(1.0, 0.1, 2.0, -0.3, 3.0, 0.7, 4.0, 1e-3);
    let x = solve(&a, &b).unwrap();
    assert!((a * x - b).amax() < 1e-15);
    let bits: [u64; 8] = [
        0x3fdb_85ca_6f33_3fcc,
        0x3fa8_06b1_894b_c978,
        0x3ffc_d9ae_012e_1f9c,
        0x3fd3_22cc_2259_259a,
        0xbff1_a653_1f6a_58ee,
        0x3ff3_c134_49a8_9e8e,
        0xbffa_7288_318e_ce6f,
        0x3fce_90bc_c06c_e2de,
    ];
    // Column-major, as nalgebra stores it.
    for (got, want) in x.iter().zip(bits) {
        assert_eq!(got.to_bits(), want, "{x}");
    }
    assert_eq!(det(&a).to_bits(), 0x4035_ccdd_2f1a_9fc0);
}

/// Entries of `B` far apart in magnitude all survive: `B` is scaled with
/// `A`, not to its own largest entry, which would flush `1e-100` to zero
/// next to `1e308`.
#[test]
fn mixed_magnitude_right_hand_sides_are_kept() {
    let b = Vector2::new(1e308, 1e-100);
    assert_eq!(solve(&Matrix2::identity(), &b).unwrap(), b);
    let wide = SMatrix::<f64, 2, 2>::new(1e308, -1e-300, 1e-200, 3.0);
    let x = solve(&(Matrix2::identity() * 2.0), &wide).unwrap();
    assert_eq!(x, wide / 2.0);
    // Triangular, so the small entry decides its own component.
    let x = solve(&Matrix2::new(4.0, 1.0, 0.0, 3.0), &b).unwrap();
    assert_eq!(x, Vector2::new(0.25e308, 1e-100 / 3.0));
}

/// A solution near `f64::MAX` whose scaled right-hand side `2^-ea B`
/// overflows: the second pass, with `B` scaled on its own, returns it.
#[test]
fn solutions_near_the_top_of_the_range_are_returned() {
    let a = Matrix2::new(0.3, 0.3, 0.3, -0.3);
    let b = Vector2::new(0.55 * f64::MAX, 0.0);
    let x = solve(&a, &b).unwrap();
    let expected = 0.55 / 0.6 * f64::MAX;
    for v in x.iter() {
        assert!((v / expected - 1.0).abs() < 1e-15, "{x}");
    }
}

#[test]
fn pinv_is_scale_invariant() {
    // Unscaled, the Gram matrix of these underflows to zero or overflows.
    let a = SMatrix::<f64, 3, 2>::new(1.0, 0.0, 1.0, 1.0, 1.0, 2.0);
    let base = pinv(&a).unwrap();
    for c in [1e-200, 1e-160, 1e160, 1e200] {
        let p = pinv(&(a * c)).unwrap();
        assert!((p * c - base).err() < 1e-14, "{c:e}: {p}");
        let p = pinv(&(a.transpose() * c)).unwrap();
        assert!((p * c - base.transpose()).err() < 1e-14, "{c:e}: {p}");
    }
    assert_eq!(pinv(&SMatrix::<f64, 1, 1>::new(1e-200)).unwrap()[0], 1e200);
    assert_eq!(
        pinv(&SMatrix::<f64, 3, 2>::zeros()),
        Err(LinalgError::Singular)
    );
}

#[test]
fn singular_and_non_finite_input_are_errors() {
    let singular = Matrix2::new(1.0, 1.0, 2.0, 2.0);
    assert_eq!(
        solve(&singular, &Vector2::new(1.0, 2.0)),
        Err(LinalgError::Singular)
    );
    assert_eq!(inv(&singular), Err(LinalgError::Singular));
    assert_eq!(pinv(&singular), Err(LinalgError::Singular));
    let rank_one = SMatrix::<f64, 3, 2>::new(1.0, 2.0, 2.0, 4.0, 3.0, 6.0);
    assert_eq!(pinv(&rank_one), Err(LinalgError::Singular));
    assert_eq!(inv(&Matrix3::<f64>::zeros()), Err(LinalgError::Singular));
    assert_eq!(det(&singular), 0.0);
    // The determinant itself is not scaled.
    assert_eq!(det(&(Matrix2::identity() * 1e200)), f64::INFINITY);
    // Full rank, but the Gram matrix squares the condition number to 1e20.
    let ill = Matrix2::new(1.0, 0.0, 0.0, 1e-10);
    assert!(inv(&ill).is_ok());
    assert_eq!(pinv(&ill), Err(LinalgError::Singular));
    // The pivot threshold is N · ε · max|A| = 2ε here: at it is singular,
    // just above it is not.
    let at_threshold = Matrix2::new(1.0, 0.0, 0.0, 2.0 * f64::EPSILON);
    assert_eq!(inv(&at_threshold), Err(LinalgError::Singular));
    let above = Matrix2::new(1.0, 0.0, 0.0, 4.0 * f64::EPSILON);
    assert!(inv(&above).is_ok());
    // A solution beyond f64 is reported, not returned as infinity; one
    // just inside it is returned.
    let small = SMatrix::<f64, 1, 1>::new(1e-300);
    assert_eq!(
        solve(&small, &SMatrix::<f64, 1, 1>::new(1e300)),
        Err(LinalgError::Overflow)
    );
    let x = solve(&small, &SMatrix::<f64, 1, 1>::new(1e7)).unwrap();
    close(x[0], 1e307, 1e292);

    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let a = Matrix2::new(1.0, bad, 0.0, 1.0);
        assert_eq!(solve(&a, &Vector2::zeros()), Err(LinalgError::NotFinite));
        let b = Vector2::new(1.0, bad);
        assert_eq!(solve(&Matrix2::identity(), &b), Err(LinalgError::NotFinite));
        assert!(det(&a).is_nan() || det(&a).is_infinite());
    }
}

#[test]
fn empty_matrices_are_well_defined() {
    let empty = SMatrix::<f64, 0, 0>::zeros();
    assert_eq!(det(&empty), 1.0);
    assert_eq!(inv(&empty), Ok(empty));
    let e = eig_symmetric(&empty).unwrap();
    assert_eq!((e.values.len(), e.vectors.len()), (0, 0));
}

/// Largest `|A v_i - λ_i v_i|` and `|VᵀV - I|`, relative to `max|A|`.
fn eigen_residuals<const N: usize>(
    a: &SMatrix<f64, N, N>,
    e: &EigenDecomposition<f64, N>,
) -> (f64, f64) {
    let scale = a.amax().max(f64::MIN_POSITIVE);
    let eigen = (a * e.vectors - e.vectors * SMatrix::from_diagonal(&e.values)).err() / scale;
    let ortho = (e.vectors.transpose() * e.vectors - SMatrix::<f64, N, N>::identity()).err();
    (eigen, ortho)
}

/// `Q diag(spectrum) Qᵀ` with `Q` a product of two Householder
/// reflections, so the eigenvectors are dense.
fn with_spectrum<const N: usize>(spectrum: [f64; N]) -> SMatrix<f64, N, N> {
    let reflect = |v: SVector<f64, N>| {
        SMatrix::<f64, N, N>::identity() - v * v.transpose() * (2.0 / v.dot(&v))
    };
    let q = reflect(SVector::from_fn(|i, _| {
        f64::from(u32::try_from(i).unwrap()) + 1.0
    })) * reflect(SVector::from_fn(|i, _| if i % 2 == 0 { 1.0 } else { -0.5 }));
    let a = q * SMatrix::from_diagonal(&SVector::from(spectrum)) * q.transpose();
    // Exactly symmetric, as a model's matrices are.
    (a + a.transpose()) * 0.5
}

#[test]
fn symmetric_eigenvalues_are_exact_to_rounding() {
    let e = eig_symmetric(&Matrix2::new(2.0, 1.0, 1.0, 2.0)).unwrap();
    assert!((e.values - Vector2::new(1.0, 3.0)).err() < 1e-15);

    // The second-difference matrix: eigenvalues 2 - 2 cos(kπ/7).
    let t = SMatrix::<f64, 6, 6>::from_fn(|i, j| match i.abs_diff(j) {
        0 => 2.0,
        1 => -1.0,
        _ => 0.0,
    });
    let e = eig_symmetric(&t).unwrap();
    for k in 0..6 {
        let angle = f64::from(u32::try_from(k + 1).unwrap()) * core::f64::consts::PI / 7.0;
        close(e.values[k], 2.0 - 2.0 * Float::cos(angle), 1e-14);
    }
    let (eigen, ortho) = eigen_residuals(&t, &e);
    assert!(eigen < 1e-15 && ortho < 1e-15, "{eigen:e} {ortho:e}");

    // Dense eigenvectors, a wide spread and a sign change.
    let spectrum = [-3.0, -1e-6, 0.5, 2.0, 7.5, 1e3];
    let a = with_spectrum(spectrum);
    let e = eig_symmetric(&a).unwrap();
    for (got, want) in e.values.iter().zip(spectrum) {
        close(*got, want, 1e-12);
    }
    let (eigen, ortho) = eigen_residuals(&a, &e);
    assert!(eigen < 1e-15 && ortho < 1e-14, "{eigen:e} {ortho:e}");
}

#[test]
fn repeated_eigenvalues_get_an_orthonormal_basis() {
    for spectrum in [[1.0, 1.0, 3.0, 5.0], [-2.0, 4.0, 4.0, 4.0], [2.5; 4]] {
        let a = with_spectrum(spectrum);
        let e = eig_symmetric(&a).unwrap();
        for (got, want) in e.values.iter().zip(spectrum) {
            close(*got, want, 1e-14);
        }
        let (eigen, ortho) = eigen_residuals(&a, &e);
        assert!(
            eigen < 1e-15 && ortho < 1e-15,
            "{spectrum:?}: {eigen:e} {ortho:e}"
        );
    }
    let e = eig_symmetric(&Matrix3::<f64>::zeros()).unwrap();
    assert_eq!(e.values, Vector3::zeros());
    assert_eq!(e.vectors, Matrix3::identity());
}

#[test]
fn eigenvalues_are_ascending_with_matching_vectors() {
    let a = with_spectrum([9.0, -4.0, 0.0, 2.0, -7.0]);
    let e = eig_symmetric(&a).unwrap();
    assert!(e.values.as_slice().windows(2).all(|w| w[0] <= w[1]));
    for i in 0..5 {
        let v = e.vectors.column(i);
        assert!((a * v - v * e.values[i]).err() < 1e-14);
    }
}

#[test]
fn symmetric_eigen_is_scale_invariant() {
    // The matrix is scaled by a power of two before rotating, so no
    // intermediate overflows or underflows and a power-of-two scale of
    // the input scales the answer exactly.
    let a = with_spectrum([-1.0, 0.25, 2.0]);
    let base = eig_symmetric(&a).unwrap();
    for exponent in [-1000, -500, 500, 1020] {
        let scale = Float::powi(2.0, exponent);
        let e = eig_symmetric(&(a * scale)).unwrap();
        assert_eq!(e.values, base.values * scale, "2^{exponent}");
        assert_eq!(e.vectors, base.vectors, "2^{exponent}");
    }
    // Subnormal entries, where squaring would flush to zero.
    let tiny = f64::from_bits(1);
    let e = eig_symmetric(&(Matrix2::new(2.0, 1.0, 1.0, 2.0) * tiny)).unwrap();
    assert_eq!(e.values, Vector2::new(tiny, 3.0 * tiny));
    let e = eig_symmetric(&(Matrix2::identity() * f64::MAX)).unwrap();
    assert_eq!(e.values, Vector2::new(f64::MAX, f64::MAX));
    // An eigenvalue beyond f64 (here 2 · f64::MAX) is reported.
    assert_eq!(
        eig_symmetric(&Matrix2::from_element(f64::MAX)),
        Err(LinalgError::Overflow)
    );
}

#[test]
fn only_symmetric_finite_matrices_are_decomposed() {
    assert_eq!(
        eig_symmetric(&Matrix2::new(1.0, 2.0, 0.0, 1.0)),
        Err(LinalgError::NotSymmetric)
    );
    // Within 1e-12 · max|A| of symmetric is accepted, and only the upper
    // triangle is read.
    let nearly = Matrix2::new(2.0, 1.0, 1.0 + 1e-13, 2.0);
    let exact = Matrix2::new(2.0, 1.0, 1.0, 2.0);
    assert_eq!(eig_symmetric(&nearly), eig_symmetric(&exact));
    for bad in [f64::NAN, f64::INFINITY] {
        assert_eq!(
            eig_symmetric(&Matrix2::new(1.0, bad, bad, 1.0)),
            Err(LinalgError::NotFinite)
        );
    }
}

/// Model code written once over `Float` can solve and decompose.
fn principal_axes<T: Float>(
    inertia: &Matrix3<T>,
    torque: &Vector3<T>,
) -> Result<(Vector3<T>, Vector3<T>), LinalgError> {
    let alpha = solve(inertia, torque)?;
    Ok((alpha, eig_symmetric(inertia)?.values))
}

#[test]
fn generic_code_solves_and_decomposes() {
    let inertia = Matrix3::from_diagonal(&Vector3::new(3.0, 1.0, 2.0));
    let (alpha, moments) = principal_axes(&inertia, &Vector3::new(3.0, 1.0, 4.0)).unwrap();
    assert_eq!(alpha, Vector3::new(1.0, 1.0, 2.0));
    assert_eq!(moments, Vector3::new(1.0, 2.0, 3.0));
}

// --- Matrix exponential ---

use atlas::linalg::{MAX_EXPM_SQUARINGS, expm, expm_squarings, expm_with_squarings};
use atlas::rotation::{dcm_from_axis_angle, skew};

use super::scipy_reference::{EXPM_A, EXPM_B, EXPM_EXP_A, EXPM_EXP_B};

#[test]
fn expm_closed_forms() {
    // Zero and diagonal.
    assert_eq!(expm(&Matrix3::<f64>::zeros()).unwrap(), Matrix3::identity());
    let d = expm(&Matrix3::from_diagonal(&Vector3::new(1.0, -2.0, 0.5))).unwrap();
    for (i, x) in [1.0_f64, -2.0, 0.5].into_iter().enumerate() {
        close(d[(i, i)], Float::exp(x), 4e-16 * Float::exp(x));
    }
    assert_eq!(d[(0, 1)], 0.0);
    // Nilpotent: exp(N) = I + N + N²/2 exactly.
    let n = Matrix3::new(0.0, 2.0, -1.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0);
    let exact = Matrix3::identity() + n + n * n * 0.5;
    assert!((expm(&n).unwrap() - exact).err() < 1e-15);
    // The rotation generator: exp(θ [k]×) is the rotation by θ about k.
    for theta in [0.1, 1.0, 3.0, 20.0] {
        let k = normalize(&Vector3::new(1.0, -2.0, 0.5));
        let r = expm(&(skew(&k) * theta)).unwrap();
        assert!(
            (r - dcm_from_axis_angle(&k, theta)).err() < 4e-15 * theta.max(1.0),
            "{theta}"
        );
    }
}

#[test]
fn expm_matches_scipy() {
    let a = SMatrix::<f64, 4, 4>::from_row_slice(&EXPM_A);
    let e = SMatrix::<f64, 4, 4>::from_row_slice(&EXPM_EXP_A);
    assert!((expm(&a).unwrap() - e).err() < 1e-15);
    let b = Matrix3::from_row_slice(&EXPM_B);
    let e = Matrix3::from_row_slice(&EXPM_EXP_B);
    assert!(expm_squarings(b.lp_norm(1).max(0.0)) > 0);
    assert!((expm(&b).unwrap() - e).err() < 1e-13 * e.amax());
}

#[test]
fn expm_squarings_and_errors() {
    assert_eq!(expm_squarings(0.0), 0);
    assert_eq!(expm_squarings(5.0), 0);
    assert_eq!(expm_squarings(6.0), 1);
    assert_eq!(expm_squarings(5.37 * 1024.0), 10);
    assert_eq!(expm_squarings(f64::NAN), 0);
    assert!(expm_squarings(f64::MAX) < MAX_EXPM_SQUARINGS);
    assert_eq!(expm_squarings(f64::INFINITY), MAX_EXPM_SQUARINGS);
    // The explicit count is the same computation.
    let b = Matrix3::from_row_slice(&EXPM_B);
    let s = expm_squarings(21.0);
    assert_eq!(expm_with_squarings(&b, s).unwrap(), expm(&b).unwrap());
    let mut bad = b;
    bad[(1, 1)] = f64::NAN;
    assert_eq!(expm(&bad), Err(LinalgError::NotFinite));
    assert_eq!(
        expm(&(Matrix3::<f64>::identity() * 800.0)),
        Err(LinalgError::Overflow)
    );
    // Past the cap the scale would underflow to zero and give the identity.
    assert_eq!(
        expm_with_squarings(&b, MAX_EXPM_SQUARINGS + 1),
        Err(LinalgError::TooManySquarings {
            max: MAX_EXPM_SQUARINGS
        })
    );
    assert!(expm_with_squarings(&Matrix3::<f64>::zeros(), MAX_EXPM_SQUARINGS).is_ok());
}

#[test]
fn expm_of_a_huge_nilpotent_matrix_is_exact() {
    // A² = 0, so exp(A) = I + A, though A's column sum overflows f64.
    let a = Matrix3::new(0.0, 0.0, 1e308, 0.0, 0.0, 1e308, 0.0, 0.0, 0.0);
    let e = expm(&a).unwrap();
    let want = Matrix3::identity() + a;
    assert!((e - want).amax() <= 1e-15 * 1e308, "{e}");
}
