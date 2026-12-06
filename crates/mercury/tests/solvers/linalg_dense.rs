//! Dense linear algebra over `Scalar`: `solve`, `inv`, `det`, `pinv` and
//! `norm_with`, native against traced, with residual and derivative checks.

#![allow(clippy::float_cmp)] // Exact answers on small integer matrices.

use mercury::linalg::{
    LinalgError, Matrix2, Matrix3, NormType, SMatrix, Vector2, Vector3, det, inv, norm_with, pinv,
    solve,
};
use mercury::testing::{Options, Tolerance, assert_differentiable, assert_dual_mode};
use mercury::{Error, Function, Scalar, model};

fn m3<T: Scalar>(x: &[T]) -> Matrix3<T> {
    Matrix3::from_column_slice(&x[..9])
}

/// 12 inputs: a well-conditioned 3x3 matrix, then a 3-vector.
const POINTS: [&[f64]; 3] = [
    &[
        4.0, 1.0, -0.5, 0.3, 3.0, 0.8, 1.2, -0.7, 5.0, 1.0, -2.0, 0.5,
    ],
    // Zero leading diagonal: needs pivoting on the native lane.
    &[
        0.0, 2.0, 1.0, 1.0, 0.5, -1.0, 3.0, 1.0, 2.0, 0.25, 3.0, -1.5,
    ],
    &[
        -2.0, 0.4, 0.9, 1.3, -3.1, 0.2, 0.05, 2.4, 1.7, -0.3, 0.7, -1.9,
    ],
];

fn check(m: &impl mercury::testing::Model) {
    let options = Options {
        values: Tolerance {
            abs: 1e-12,
            rel: 1e-11,
        },
        ..Options::default()
    };
    assert_dual_mode(m, &POINTS, &options);
    assert_differentiable(m, &POINTS, &options);
}

#[test]
fn native_and_traced_agree_with_finite_difference_derivatives() {
    check(&model!(|x| solve(
        &m3(x),
        &Vector3::from_column_slice(&x[9..12])
    )
    .unwrap()
    .as_slice()
    .to_vec()));
    check(&model!(|x| solve(&m3(x), &m3(x).transpose())
        .unwrap()
        .as_slice()
        .to_vec()));
    check(&model!(|x| inv(&m3(x)).unwrap().as_slice().to_vec()));
    check(&model!(|x| vec![det(&m3(x))]));
    check(&model!(|x| pinv(&SMatrix::<T, 4, 2>::from_column_slice(
        &x[..8]
    ))
    .unwrap()
    .as_slice()
    .to_vec()));
    check(&model!(|x| pinv(&SMatrix::<T, 2, 4>::from_column_slice(
        &x[..8]
    ))
    .unwrap()
    .as_slice()
    .to_vec()));
    check(&model!(|x| {
        let a = m3(x);
        let v = Vector3::from_column_slice(&x[9..12]);
        vec![
            norm_with(&a, NormType::L1).unwrap(),
            norm_with(&a, NormType::Inf).unwrap(),
            norm_with(&a, NormType::Frobenius).unwrap(),
            norm_with(&v, NormType::L2).unwrap(),
        ]
    }));
}

/// The Metis cases: solve, inv, det, pinv and norms of small matrices.
#[test]
fn metis_values() {
    let a = Matrix2::new(2.0, 1.0, 1.0, 2.0);
    let x = solve(&a, &Vector2::new(3.0, 3.0)).unwrap();
    assert!((x - Vector2::new(1.0, 1.0)).abs().max() < 1e-15);
    assert!((det(&a) - 3.0).abs() < 1e-15);
    let a_inv = inv(&a).unwrap();
    assert!(
        (a_inv - Matrix2::new(2.0, -1.0, -1.0, 2.0) / 3.0)
            .abs()
            .max()
            < 1e-15
    );
    // pinv of a nonsingular matrix is its inverse.
    assert!((pinv(&a).unwrap() - a_inv).abs().max() < 1e-14);
    let v = Vector3::new(-1.0, 2.0, -3.0);
    assert_eq!(norm_with(&v, NormType::L1).unwrap(), 6.0);
    assert_eq!(norm_with(&v, NormType::Inf).unwrap(), 3.0);
    assert_eq!(
        norm_with(&Vector2::new(3.0, 4.0), NormType::L2).unwrap(),
        5.0
    );
    assert_eq!(
        norm_with(&Vector2::new(3.0, 4.0), NormType::Frobenius).unwrap(),
        5.0
    );
    assert_eq!(
        norm_with(&SMatrix::<f64, 0, 0>::zeros(), NormType::Inf).unwrap(),
        0.0
    );
    assert_eq!(det(&SMatrix::<f64, 0, 0>::zeros()), 1.0);
    // A permutation needs pivoting; its determinant is its sign.
    let p = Matrix3::new(0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0);
    assert_eq!(det(&p), 1.0);
    assert_eq!(det(&Matrix2::new(0.0, 1.0, 1.0, 0.0)), -1.0);
    assert_eq!(inv(&p).unwrap(), p.transpose());
}

/// Hilbert matrices: residuals stay at rounding level as the condition
/// number grows to about 1e10.
#[test]
fn residuals_on_well_and_ill_conditioned_matrices() {
    fn hilbert<const N: usize>() -> SMatrix<f64, N, N> {
        SMatrix::from_fn(|i, j| 1.0 / f64::from(u32::try_from(i + j + 1).unwrap()))
    }
    fn residual<const N: usize>(a: &SMatrix<f64, N, N>) -> f64 {
        let b = SMatrix::<f64, N, 1>::from_fn(|i, _| f64::from(u32::try_from(i).unwrap()) - 1.5);
        let x = solve(a, &b).unwrap();
        (a * x - b).abs().max() / (a.abs().max() * x.abs().max())
    }
    assert!(residual(&Matrix3::new(4.0, 1.0, 0.0, 1.0, 4.0, 1.0, 0.0, 1.0, 4.0)) < 1e-16);
    assert!(residual(&hilbert::<4>()) < 1e-15);
    assert!(residual(&hilbert::<8>()) < 1e-15);
    // det(H4) = 1 / 6048000.
    assert!((det(&hilbert::<4>()) * 6_048_000.0 - 1.0).abs() < 1e-9);
    let h = hilbert::<6>();
    let identity = h * inv(&h).unwrap();
    assert!((identity - SMatrix::<f64, 6, 6>::identity()).abs().max() < 1e-8);
}

#[test]
fn singular_input_is_an_error_natively() {
    let singular = Matrix2::new(1.0, 1.0, 2.0, 2.0);
    for result in [
        solve(&singular, &Vector2::new(1.0, 2.0)).map(|_| ()),
        inv(&singular).map(|_| ()),
        pinv(&singular).map(|_| ()),
        pinv(&SMatrix::<f64, 3, 2>::new(1.0, 2.0, 2.0, 4.0, 3.0, 6.0)).map(|_| ()),
    ] {
        assert_eq!(result, Err(LinalgError::Singular));
    }
    assert_eq!(det(&singular), 0.0);
    // Below the relative pivot threshold counts as singular too.
    let nearly = Matrix2::new(1.0, 1.0, 1.0, 1.0 + 1e-17);
    assert!(inv(&nearly).is_err());
}

#[test]
fn traced_singular_input_evaluates_to_non_finite() {
    let f = Function::trace("inv", &[("a", 4)], &["inv"], |x| {
        vec![
            inv(&Matrix2::from_column_slice(&x[0]))
                .unwrap()
                .as_slice()
                .to_vec(),
        ]
    })
    .unwrap();
    let ok = f.eval(&[&[2.0, 1.0, 1.0, 2.0]]).unwrap().remove(0);
    assert!((ok.as_slice()[0] - 2.0 / 3.0).abs() < 1e-15);
    let bad = f.eval(&[&[1.0, 2.0, 1.0, 2.0]]).unwrap().remove(0);
    assert!(bad.as_slice().iter().any(|v| !v.is_finite()), "{bad:?}");
}

#[test]
fn spectral_norm_of_a_matrix_is_unsupported() {
    let m = Matrix2::new(1.0, 2.0, 3.0, 4.0);
    assert!(
        matches!(norm_with(&m, NormType::L2), Err(Error::Invalid(m)) if m.contains("spectral"))
    );
}

/// `dx/db = A⁻¹` and `dx/dA_ij = -A⁻¹ e_i x_j`, against finite
/// differences of the native solve, through the traced Jacobian.
#[test]
fn solve_derivative_matches_finite_differences() {
    let f = Function::trace("solve", &[("a", 9), ("b", 3)], &["x"], |x| {
        vec![
            solve(&m3(&x[0]), &Vector3::from_column_slice(&x[1]))
                .unwrap()
                .as_slice()
                .to_vec(),
        ]
    })
    .unwrap();
    let a = POINTS[1][..9].to_vec();
    let b = POINTS[1][9..].to_vec();
    let native = |a: &[f64], b: &[f64]| {
        solve(
            &Matrix3::from_column_slice(a),
            &Vector3::from_column_slice(b),
        )
        .unwrap()
    };
    let ja = f.jacobian(0, 0).unwrap().eval(&[&a, &b]).unwrap().remove(0);
    let jb = f.jacobian(0, 1).unwrap().eval(&[&a, &b]).unwrap().remove(0);
    let h = 1e-6;
    for k in 0..9 {
        let (mut up, mut down) = (a.clone(), a.clone());
        up[k] += h;
        down[k] -= h;
        let fd = (native(&up, &b) - native(&down, &b)) / (2.0 * h);
        for i in 0..3 {
            assert!((ja[(i, k)] - fd[i]).abs() < 1e-7, "dA {i} {k}");
        }
    }
    let a_inv = inv(&Matrix3::from_column_slice(&a)).unwrap();
    for i in 0..3 {
        for k in 0..3 {
            assert!((jb[(i, k)] - a_inv[(i, k)]).abs() < 1e-14);
        }
    }
}

/// Empty systems trace to empty results, and the empty determinant is 1.
#[test]
fn traced_empty_systems() {
    let f = Function::trace("empty", &[("a", 4)], &["det", "x"], |x| {
        let a = Matrix2::from_column_slice(&x[0]);
        let none = solve(&a, &SMatrix::<_, 2, 0>::zeros()).unwrap();
        let empty = SMatrix::<mercury::Sym, 0, 0>::zeros();
        assert_eq!(inv(&empty).unwrap().len(), 0);
        vec![vec![det(&empty)], none.as_slice().to_vec()]
    })
    .unwrap();
    let out = f.eval(&[&[1.0, 2.0, 3.0, 4.0]]).unwrap();
    assert_eq!(out[0].as_slice(), [1.0]);
    assert!(out[1].as_slice().is_empty());
}

/// `?` turns a linear algebra failure into `Error::Linalg`, and every
/// failure says what went wrong.
#[test]
fn linalg_errors_convert_and_display() {
    fn inverse(a: &Matrix2<f64>) -> mercury::Result<Matrix2<f64>> {
        Ok(inv(a)?)
    }
    let e = inverse(&Matrix2::zeros()).unwrap_err();
    assert_eq!(e, Error::Linalg(LinalgError::Singular));
    assert_eq!(e.to_string(), "linear algebra: the matrix is singular");
    for (error, text) in [
        (LinalgError::Overflow, "too large"),
        (LinalgError::NotSymmetric, "not symmetric"),
        (LinalgError::NotFinite, "not finite"),
        (LinalgError::NotConverged, "did not converge"),
        (LinalgError::TooLarge { max: 3 }, "3x3"),
    ] {
        assert!(error.to_string().contains(text), "{error}");
    }
}
