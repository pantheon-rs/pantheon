//! Eigen-decomposition: numeric `eig` and `eig_symmetric`, and the traced
//! closed forms for symmetric 2x2 and 3x3 matrices, by residuals,
//! orthonormality and agreement with the numeric path.

#![allow(clippy::many_single_char_names)] // Math names: A, S, D, e, v.

use mercury::linalg::{Matrix2, Matrix3, SMatrix, SVector, eig, eig_symmetric};
use mercury::{Error, Function};

/// Largest `|A v_i - λ_i v_i|` and `|VᵀV - I|`.
fn residuals<const N: usize>(
    a: &SMatrix<f64, N, N>,
    values: &SVector<f64, N>,
    vectors: &SMatrix<f64, N, N>,
) -> (f64, f64) {
    let eigen = (a * vectors - vectors * SMatrix::from_diagonal(values))
        .abs()
        .max();
    let unit = vectors
        .column_iter()
        .map(|c| (c.norm() - 1.0).abs())
        .fold(0.0, f64::max);
    let ortho = (vectors.transpose() * vectors - SMatrix::<f64, N, N>::identity())
        .abs()
        .max();
    (eigen, unit.max(ortho))
}

/// The traced closed form, evaluated at `a`.
fn traced<const N: usize>(a: &SMatrix<f64, N, N>) -> (SVector<f64, N>, SMatrix<f64, N, N>) {
    let f = Function::trace("eig", &[("a", N * N)], &["values", "vectors"], |x| {
        let e = eig_symmetric(&SMatrix::<_, N, N>::from_column_slice(&x[0])).unwrap();
        vec![e.values.as_slice().to_vec(), e.vectors.as_slice().to_vec()]
    })
    .unwrap();
    let out = f.eval(&[a.as_slice()]).unwrap();
    (
        SVector::from_column_slice(out[0].as_slice()),
        SMatrix::from_column_slice(out[1].as_slice()),
    )
}

/// A rotation by angles about z then x, to hide structure.
fn rotation(alpha: f64, beta: f64) -> Matrix3<f64> {
    let (s, c) = alpha.sin_cos();
    let (t, d) = beta.sin_cos();
    Matrix3::new(c, -s, 0.0, s, c, 0.0, 0.0, 0.0, 1.0)
        * Matrix3::new(1.0, 0.0, 0.0, 0.0, d, -t, 0.0, t, d)
}

fn symmetric_cases() -> Vec<(Matrix3<f64>, f64)> {
    let r = rotation(0.7, -1.1);
    let spectrum = |a: f64, b: f64, c: f64| {
        r * Matrix3::from_diagonal(&SVector::from([a, b, c])) * r.transpose()
    };
    vec![
        // The Metis case.
        (
            Matrix3::new(4.0, 0.5, 0.0, 0.5, 2.0, 0.0, 0.0, 0.0, 1.0),
            1e-12,
        ),
        (
            Matrix3::new(2.0, -1.0, 0.3, -1.0, 3.0, 0.7, 0.3, 0.7, -1.5),
            1e-12,
        ),
        (spectrum(-2.0, 0.5, 4.0), 1e-12),
        // Repeated eigenvalues: low pair, high pair, and all three. A
        // double eigenvalue sits where acos is singular, so the closed
        // form resolves it to about sqrt(ε).
        (spectrum(1.0, 1.0, 3.0), 1e-7),
        (spectrum(-1.0, 2.0, 2.0), 1e-7),
        (
            Matrix3::from_diagonal(&SVector::from([1.0, 1.0, 2.0])),
            1e-7,
        ),
        (Matrix3::identity() * 2.5, 1e-12),
        (Matrix3::zeros(), 1e-12),
    ]
}

#[test]
fn numeric_symmetric_metis_cases() {
    let a = Matrix2::new(2.0, 1.0, 1.0, 2.0);
    let e = eig_symmetric(&a).unwrap();
    assert!((e.values[0] - 1.0).abs() < 1e-12 && (e.values[1] - 3.0).abs() < 1e-12);
    let (eigen, ortho) = residuals(&a, &e.values, &e.vectors);
    assert!(eigen < 1e-12 && ortho < 1e-12);
    assert!(matches!(
        eig_symmetric(&Matrix2::new(1.0, 2.0, 0.0, 1.0)),
        Err(Error::Invalid(m)) if m.contains("symmetric")
    ));
}

#[test]
fn numeric_symmetric_residuals_including_repeated_eigenvalues() {
    for (a, _) in symmetric_cases() {
        let e = eig_symmetric(&a).unwrap();
        let (eigen, ortho) = residuals(&a, &e.values, &e.vectors);
        assert!(eigen < 1e-13 && ortho < 1e-13, "{a}: {eigen} {ortho}");
        assert!(e.values.as_slice().windows(2).all(|w| w[0] <= w[1]));
    }
    // A larger matrix: the 6x6 second-difference matrix, eigenvalues
    // 2 - 2 cos(kπ/7).
    let t = SMatrix::<f64, 6, 6>::from_fn(|i, j| match i.abs_diff(j) {
        0 => 2.0,
        1 => -1.0,
        _ => 0.0,
    });
    let e = eig_symmetric(&t).unwrap();
    for k in 0..6 {
        let exact = 2.0
            - 2.0 * (f64::from(u32::try_from(k + 1).unwrap()) * std::f64::consts::PI / 7.0).cos();
        assert!((e.values[k] - exact).abs() < 1e-14);
    }
}

#[test]
fn traced_closed_forms_agree_with_the_numeric_path() {
    for (a, tol) in symmetric_cases() {
        let numeric = eig_symmetric(&a).unwrap();
        let (values, vectors) = traced(&a);
        assert!((values - numeric.values).abs().max() < tol, "{a}");
        let (eigen, ortho) = residuals(&a, &values, &vectors);
        assert!(eigen < tol && ortho < tol, "{a}: {eigen} {ortho}");
    }
    // The Metis expectations for the 3x3 case.
    let (values, _) = traced(&Matrix3::new(4.0, 0.5, 0.0, 0.5, 2.0, 0.0, 0.0, 0.0, 1.0));
    let root = 0.5 * 5.0_f64.sqrt();
    assert!(
        (values - SVector::from([1.0, 3.0 - root, 3.0 + root]))
            .abs()
            .max()
            < 1e-12
    );

    for a in [
        Matrix2::new(2.0, 1.0, 1.0, 2.0),
        Matrix2::new(-1.0, 0.3, 0.3, 4.0),
        Matrix2::new(1.0, 0.0, 0.0, 1.0),
        Matrix2::new(3.0, 0.0, 0.0, -2.0),
    ] {
        let numeric = eig_symmetric(&a).unwrap();
        let (values, vectors) = traced(&a);
        assert!((values - numeric.values).abs().max() < 1e-14, "{a}");
        let (eigen, ortho) = residuals(&a, &values, &vectors);
        assert!(eigen < 1e-14 && ortho < 1e-14, "{a}: {eigen} {ortho}");
    }
    let (values, vectors) = traced(&SMatrix::<f64, 1, 1>::new(-3.0));
    assert_eq!((values[0], vectors[0]), (-3.0, 1.0));
}

#[test]
fn traced_eigenvalue_gradient_matches_finite_differences() {
    // dλ_i/dA = v_i v_iᵀ for a simple eigenvalue.
    let f = Function::trace("eig", &[("a", 9)], &["values"], |x| {
        vec![
            eig_symmetric(&Matrix3::from_column_slice(&x[0]))
                .unwrap()
                .values
                .as_slice()
                .to_vec(),
        ]
    })
    .unwrap();
    let (a, _) = &symmetric_cases()[1];
    let jac = f
        .jacobian(0, 0)
        .unwrap()
        .eval(&[a.as_slice()])
        .unwrap()
        .remove(0);
    let e = eig_symmetric(a).unwrap();
    for i in 0..3 {
        let v = e.vectors.column(i);
        // Only the upper triangle is read, so the off-diagonal sensitivity
        // lands on (r, c) with r <= c, doubled.
        for c in 0..3 {
            for r in 0..3 {
                let expected = match r.cmp(&c) {
                    std::cmp::Ordering::Less => 2.0 * v[r] * v[c],
                    std::cmp::Ordering::Equal => v[r] * v[r],
                    std::cmp::Ordering::Greater => 0.0,
                };
                assert!((jac[(i, r + 3 * c)] - expected).abs() < 1e-9, "{i} {r} {c}");
            }
        }
    }
}

#[test]
fn numeric_general_eig() {
    // The Metis case: upper triangular, eigenvalues 1 and 2.
    let a = Matrix2::new(1.0, 1.0, 0.0, 2.0);
    let e = eig(&a).unwrap();
    assert!((e.values - SVector::from([1.0, 2.0])).abs().max() < 1e-12);
    let (eigen, _) = residuals(&a, &e.values, &e.vectors);
    assert!(eigen < 1e-12);

    // Non-symmetric with a repeated eigenvalue and a full eigenspace:
    // S diag(2, 2, 5) S⁻¹.
    let s = Matrix3::new(1.0, 2.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 3.0);
    let d = Matrix3::from_diagonal(&SVector::from([2.0, 2.0, 5.0]));
    let a = s * d * s.try_inverse().unwrap();
    let e = eig(&a).unwrap();
    assert!((e.values - SVector::from([2.0, 2.0, 5.0])).abs().max() < 1e-12);
    let (eigen, _) = residuals(&a, &e.values, &e.vectors);
    assert!(eigen < 1e-12, "{eigen}");
    // The two vectors for λ = 2 span its eigenspace.
    assert!(e.vectors.fixed_columns::<2>(0).rank(1e-8) == 2);

    assert!(matches!(
        eig(&Matrix2::new(2.0, 1.0, 0.0, 2.0)),
        Err(Error::Invalid(m)) if m.contains("defective")
    ));
    assert!(matches!(
        eig(&Matrix2::new(0.0, 1.0, -1.0, 0.0)),
        Err(Error::Invalid(m)) if m.contains("complex")
    ));
}

/// Tolerances follow the matrix's scale: tiny matrices are neither merged
/// into one eigenvalue nor accepted when defective, and huge repeated
/// eigenvalues do not overflow.
#[test]
fn general_eig_is_scale_invariant() {
    let tiny = Matrix2::new(0.0, 1e-9, 2e-9, 0.0);
    let e = eig(&tiny).unwrap();
    let root = 2.0_f64.sqrt() * 1e-9;
    assert!((e.values - SVector::from([-root, root])).abs().max() < 1e-22);
    let (eigen, _) = residuals(&tiny, &e.values, &e.vectors);
    assert!(eigen < 1e-12 * 2e-9, "{eigen}");

    for scale in [1e-7, 1.0, 1e7] {
        assert!(matches!(
            eig(&(Matrix2::new(2.0, 1.0, 0.0, 2.0) * scale)),
            Err(Error::Invalid(m)) if m.contains("defective")
        ));
        assert!(matches!(
            eig(&(Matrix2::new(0.0, 1.0, 0.0, 0.0) * scale)),
            Err(Error::Invalid(m)) if m.contains("defective")
        ));
    }

    let huge = Matrix2::new(1e308, 0.0, 0.0, 1e308);
    let e = eig(&huge).unwrap();
    assert!(
        e.values
            .iter()
            .chain(e.vectors.iter())
            .all(|v| v.is_finite())
    );
    assert_eq!(e.values, SVector::from([1e308, 1e308]));

    // Triple eigenvalues at both ends of the range: the cluster mean must
    // stay finite at f64::MAX and nonzero at the smallest subnormal.
    for x in [f64::MAX, f64::from_bits(1)] {
        let e = eig(&(Matrix3::identity() * x)).unwrap();
        assert_eq!(e.values, SVector::from([x; 3]), "{x:e}");
        assert!(e.vectors.iter().all(|v| v.is_finite()), "{x:e}");
    }

    // Rotations by ±i·s are complex at every scale.
    for s in [1e-12, 1.0, 1e12] {
        assert!(matches!(
            eig(&(Matrix2::new(0.0, 1.0, -1.0, 0.0) * s)),
            Err(Error::Invalid(m)) if m.contains("complex")
        ));
    }

    let e = eig(&Matrix2::<f64>::zeros()).unwrap();
    assert_eq!(e.vectors, Matrix2::identity());
}

/// A matrix known while tracing is checked as on the native lane.
#[test]
fn traced_constant_input_gets_the_native_checks() {
    let r = Function::trace("eig", &[("a", 1)], &["v"], |x| {
        let asymmetric = Matrix2::new(1.0, 2.0, 0.0, 1.0).map(mercury::Sym::from);
        assert!(matches!(
            eig_symmetric(&asymmetric).map(|_| ()),
            Err(Error::Invalid(m)) if m.contains("symmetric")
        ));
        let infinite = SMatrix::<_, 1, 1>::new(mercury::Sym::from(f64::INFINITY));
        assert!(matches!(
            eig_symmetric(&infinite).map(|_| ()),
            Err(Error::Invalid(m)) if m.contains("finite")
        ));
        // Symbolic entries are not checked: the upper triangle is read.
        let symbolic = Matrix2::new(x[0][0], x[0][0], x[0][0] * 0.0, x[0][0]);
        assert!(eig_symmetric(&symbolic).is_ok());
        vec![vec![x[0][0]]]
    });
    assert!(r.is_ok());
}

#[test]
fn unsupported_traced_requests_are_errors() {
    let r = Function::trace("eig", &[("a", 16)], &["v"], |x| {
        let a = SMatrix::<_, 4, 4>::from_column_slice(&x[0]);
        let big = eig_symmetric(&a).map(|_| ()).unwrap_err();
        let general = eig(&Matrix2::from_column_slice(&x[0][..4]))
            .map(|_| ())
            .unwrap_err();
        assert!(matches!(big, Error::Invalid(m) if m.contains("3x3")));
        assert!(matches!(general, Error::Invalid(m) if m.contains("eig_symmetric")));
        vec![vec![x[0][0]]]
    });
    assert!(r.is_ok());
}
