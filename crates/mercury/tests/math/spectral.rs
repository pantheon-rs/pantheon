//! Spectral setup: ports of Metis `tests/math/test_orthogonal_polynomials.cpp`
//! plus exactness to the stated polynomial degree for node counts up to 64.

// Exact comparisons are intended: symmetry by construction, 1/0 at nodes.
#![allow(clippy::float_cmp)]

use mercury::spectral::{
    barycentric_basis_eval, barycentric_weights, birkhoff_integration_matrix, cgl_nodes, cgl_rule,
    gauss_legendre_rule, legendre_poly, lgl_nodes, lgl_rule, spectral_diff_matrix,
};
use mercury::{Error, Matrix};

/// Tolerance for N ≤ 64, relative to the size of the exact answer. The
/// differentiation matrix's entries grow like N², so its rounding does too.
const QUADRATURE_TOL: f64 = 1e-13;

fn monomial_integral(k: i32) -> f64 {
    if k % 2 == 1 {
        0.0
    } else {
        2.0 / f64::from(k + 1)
    }
}

fn mat_vec(m: &Matrix, v: &[f64]) -> Vec<f64> {
    (0..m.rows())
        .map(|i| (0..m.cols()).map(|j| m[(i, j)] * v[j]).sum())
        .collect()
}

fn max_abs_diff(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f64::max)
}

/// `Σ w_i x_i^k` against `∫ x^k` over `[-1, 1]`, for `k = 0..=degree`.
fn assert_exact(name: &str, nodes: &[f64], weights: &[f64], degree: i32) {
    for k in 0..=degree {
        let approx: f64 = nodes.iter().zip(weights).map(|(x, w)| w * x.powi(k)).sum();
        let err = (approx - monomial_integral(k)).abs();
        assert!(
            err < QUADRATURE_TOL,
            "{name} with {} nodes, x^{k}: error {err}",
            nodes.len()
        );
    }
}

fn count(n: usize) -> i32 {
    i32::try_from(n).unwrap()
}

// ---- Metis ports ---------------------------------------------------------

#[test]
fn legendre_known_values_and_endpoint_derivatives() {
    let x = 0.3_f64;
    let expected = [
        1.0,
        x,
        0.5 * (3.0 * x * x - 1.0),
        0.5 * (5.0 * x.powi(3) - 3.0 * x),
        (35.0 * x.powi(4) - 30.0 * x * x + 3.0) / 8.0,
        (63.0 * x.powi(5) - 70.0 * x.powi(3) + 15.0 * x) / 8.0,
    ];
    for (n, p) in expected.into_iter().enumerate() {
        assert!((legendre_poly(n, x).0 - p).abs() < 1e-14, "P_{n}");
    }
    assert!((legendre_poly(6, 1.0).1 - 21.0).abs() < 1e-12);
    assert!((legendre_poly(6, -1.0).1 + 21.0).abs() < 1e-12);
    assert!((legendre_poly(5, -1.0).1 - 15.0).abs() < 1e-12);
    // P'_n against a central difference away from the endpoints.
    for n in [3, 10, 40] {
        let h = 1e-6;
        let fd = (legendre_poly(n, 0.4 + h).0 - legendre_poly(n, 0.4 - h).0) / (2.0 * h);
        let dp = legendre_poly(n, 0.4).1;
        assert!((dp - fd).abs() < 1e-6 * dp.abs().max(1.0), "P'_{n}");
    }
}

#[test]
fn lgl_nodes_known_values() {
    assert_eq!(lgl_nodes(2).unwrap(), vec![-1.0, 1.0]);
    let n5 = lgl_nodes(5).unwrap();
    let r = (3.0_f64 / 7.0).sqrt();
    assert!(max_abs_diff(&n5, &[-1.0, -r, 0.0, r, 1.0]) < 1e-15);
    let reference = [
        -1.0,
        -0.919_533_908_166_458_9,
        -0.738_773_865_105_505_1,
        -0.477_924_949_810_444_5,
        -0.165_278_957_666_387,
        0.165_278_957_666_387,
        0.477_924_949_810_444_5,
        0.738_773_865_105_505_1,
        0.919_533_908_166_458_9,
        1.0,
    ];
    let n10 = lgl_nodes(10).unwrap();
    assert!(max_abs_diff(&n10, &reference) < 1e-15);
    for &x in &n10[1..9] {
        assert!(legendre_poly(9, x).1.abs() < 1e-12);
    }
}

#[test]
fn cgl_nodes_match_closed_form() {
    let nodes = cgl_nodes(7).unwrap();
    for (j, &x) in nodes.iter().enumerate() {
        let expected = -(std::f64::consts::PI * f64::from(count(j)) / 6.0).cos();
        assert!((x - expected).abs() < 1e-15);
    }
    assert_eq!((nodes[0], nodes[3], nodes[6]), (-1.0, 0.0, 1.0));
}

#[test]
fn spectral_diff_matrix_differentiates() {
    let n = 18;
    for nodes in [lgl_nodes(n).unwrap(), cgl_nodes(n).unwrap()] {
        let d = spectral_diff_matrix(&nodes).unwrap();
        assert!(mat_vec(&d, &vec![1.0; n]).iter().all(|v| v.abs() < 1e-11));
        assert!(max_abs_diff(&mat_vec(&d, &nodes), &vec![1.0; n]) < 1e-11);
        let f: Vec<f64> = nodes.iter().map(|x| x.sin()).collect();
        let df: Vec<f64> = nodes.iter().map(|x| x.cos()).collect();
        assert!(max_abs_diff(&mat_vec(&d, &f), &df) < 1e-8);
    }
}

#[test]
fn birkhoff_matrix_integrates_and_its_last_row_is_the_quadrature() {
    let n = 15;
    for (nodes, weights) in [lgl_rule(n).unwrap(), cgl_rule(n).unwrap()] {
        let b = birkhoff_integration_matrix(&nodes).unwrap();
        assert!((0..n).all(|j| b[(0, j)] == 0.0));
        let integral_of_one = mat_vec(&b, &vec![1.0; n]);
        let expected: Vec<f64> = nodes.iter().map(|x| x - nodes[0]).collect();
        assert!(max_abs_diff(&integral_of_one, &expected) < 1e-14);
        let last_row: Vec<f64> = (0..n).map(|j| b[(n - 1, j)]).collect();
        assert!(max_abs_diff(&last_row, &weights) < 1e-14);
    }
}

#[test]
fn birkhoff_matrix_reproduces_an_antiderivative() {
    let nodes = lgl_nodes(21).unwrap();
    let b = birkhoff_integration_matrix(&nodes).unwrap();
    let p = |t: f64| t.powi(4) - 0.5 * t.powi(3) + 2.0 * t * t + 0.1 * t - 1.0;
    let dp: Vec<f64> = nodes
        .iter()
        .map(|&t| 4.0 * t.powi(3) - 1.5 * t * t + 4.0 * t + 0.1)
        .collect();
    let expected: Vec<f64> = nodes.iter().map(|&t| p(t) - p(nodes[0])).collect();
    assert!(max_abs_diff(&mat_vec(&b, &dp), &expected) < 1e-14);
}

// ---- Exactness to the stated degree, N up to 64 ---------------------------

#[test]
fn quadrature_rules_are_exact_to_their_degree() {
    for n in [1, 2, 3, 7, 16, 33, 64] {
        let (x, w) = gauss_legendre_rule(n).unwrap();
        assert!(x.windows(2).all(|p| p[0] < p[1]));
        assert_exact("Gauss-Legendre", &x, &w, 2 * count(n) - 1);
        if n >= 2 {
            let (x, w) = lgl_rule(n).unwrap();
            assert!(x.windows(2).all(|p| p[0] < p[1]));
            assert_exact("LGL", &x, &w, 2 * count(n) - 3);
            let (x, w) = cgl_rule(n).unwrap();
            assert_exact("CGL", &x, &w, count(n) - 1);
        }
    }
}

#[test]
fn quadrature_rules_are_symmetric() {
    for n in [5, 64] {
        for (x, w) in [
            gauss_legendre_rule(n).unwrap(),
            lgl_rule(n).unwrap(),
            cgl_rule(n).unwrap(),
        ] {
            for i in 0..n {
                assert_eq!(x[i], -x[n - 1 - i]);
                assert_eq!(w[i], w[n - 1 - i]);
            }
        }
    }
}

/// Chebyshev polynomials `T_k` and their derivatives at `x`, for `k < m`:
/// a well-conditioned basis for degree `m - 1`.
fn chebyshev(m: usize, x: f64) -> (Vec<f64>, Vec<f64>) {
    let theta = x.clamp(-1.0, 1.0).acos();
    let t = (0..m)
        .map(|k| (f64::from(count(k)) * theta).cos())
        .collect();
    let dt = (0..m)
        .map(|k| {
            let kf = f64::from(count(k));
            if (1.0 - x.abs()) < 1e-15 {
                // T_k'(±1) = (±1)^(k+1) k².
                let s = if x > 0.0 || k % 2 == 1 { 1.0 } else { -1.0 };
                s * kf * kf
            } else {
                kf * (kf * theta).sin() / theta.sin()
            }
        })
        .collect();
    (t, dt)
}

/// Accuracy of `D` on polynomials of degree below N, for N ≤ 64, relative
/// to the largest exact derivative. `D`'s entries grow like N², so rounding
/// in `D f` does too.
const DIFF_TOL: f64 = 1e-12;
/// Accuracy of `B` on polynomials of degree below N, for N ≤ 64.
const INTEGRATION_TOL: f64 = 2e-12;

#[test]
fn operators_are_exact_on_polynomials_up_to_degree_n_minus_1() {
    for n in [2, 4, 16, 32, 64] {
        for nodes in [lgl_nodes(n).unwrap(), cgl_nodes(n).unwrap()] {
            let d = spectral_diff_matrix(&nodes).unwrap();
            let b = birkhoff_integration_matrix(&nodes).unwrap();
            let samples: Vec<_> = nodes.iter().map(|&x| chebyshev(n, x)).collect();
            for k in 0..n {
                let f: Vec<f64> = samples.iter().map(|s| s.0[k]).collect();
                let df: Vec<f64> = samples.iter().map(|s| s.1[k]).collect();
                let scale = df.iter().fold(1.0, |m: f64, v| m.max(v.abs()));
                let err = max_abs_diff(&mat_vec(&d, &f), &df) / scale;
                assert!(err < DIFF_TOL, "D, N = {n}, T_{k}: relative error {err}");
                // B integrates T_k' back to T_k - T_k(x_0).
                let expected: Vec<f64> = f.iter().map(|v| v - f[0]).collect();
                let err = max_abs_diff(&mat_vec(&b, &df), &expected);
                assert!(err < INTEGRATION_TOL, "B, N = {n}, T_{k}: error {err}");
            }
        }
    }
}

// ---- Barycentric evaluation and validation --------------------------------

#[test]
fn barycentric_basis_is_lagrange() {
    let nodes = cgl_nodes(9).unwrap();
    let w = barycentric_weights(&nodes).unwrap();
    for j in 0..9 {
        for (k, &x) in nodes.iter().enumerate() {
            let value = barycentric_basis_eval(&nodes, &w, j, x).unwrap();
            assert_eq!(value, if j == k { 1.0 } else { 0.0 });
        }
    }
    // The basis sums to one and reproduces x³ between nodes.
    for s in [-0.93, -0.1, 0.377, 0.999] {
        let basis: Vec<f64> = (0..9)
            .map(|j| barycentric_basis_eval(&nodes, &w, j, s).unwrap())
            .collect();
        assert!((basis.iter().sum::<f64>() - 1.0).abs() < 1e-14);
        let cubic: f64 = basis.iter().zip(&nodes).map(|(l, x)| l * x.powi(3)).sum();
        assert!((cubic - s.powi(3)).abs() < 1e-14);
    }
}

#[test]
fn barycentric_weights_stay_finite_on_wide_intervals() {
    // Unscaled weights 1/Π(x_j - x_k) overflow here; the scaled ones do not,
    // and the derivative of a line is still exact.
    let nodes: Vec<f64> = cgl_nodes(200)
        .unwrap()
        .iter()
        .map(|x| 5e3 * (x + 1.0))
        .collect();
    let w = barycentric_weights(&nodes).unwrap();
    assert!(w.iter().all(|v| v.is_finite() && *v != 0.0));
    let d = spectral_diff_matrix(&nodes).unwrap();
    let slope = mat_vec(&d, &nodes);
    assert!(slope.iter().all(|s| (s - 1.0).abs() < 1e-9), "{slope:?}");
}

#[test]
fn invalid_inputs_are_errors() {
    assert!(matches!(gauss_legendre_rule(0), Err(Error::Invalid(_))));
    for n in [0, 1] {
        assert!(matches!(lgl_nodes(n), Err(Error::Invalid(_))));
        assert!(matches!(cgl_nodes(n), Err(Error::Invalid(_))));
        assert!(matches!(lgl_rule(n), Err(Error::Invalid(_))));
        assert!(matches!(cgl_rule(n), Err(Error::Invalid(_))));
    }
    for nodes in [
        &[0.0][..],
        &[0.0, 0.5, 0.0],
        &[-0.0, 0.5, 0.0],
        &[0.0, f64::NAN],
        &[0.0, f64::INFINITY],
    ] {
        assert!(matches!(barycentric_weights(nodes), Err(Error::Invalid(_))));
        assert!(matches!(
            spectral_diff_matrix(nodes),
            Err(Error::Invalid(_))
        ));
        assert!(matches!(
            birkhoff_integration_matrix(nodes),
            Err(Error::Invalid(_))
        ));
    }
    let nodes = [0.0, 1.0];
    assert!(matches!(
        barycentric_basis_eval(&nodes, &[1.0], 0, 0.5),
        Err(Error::Shape { .. })
    ));
    assert!(matches!(
        barycentric_basis_eval(&nodes, &[1.0, -1.0], 2, 0.5),
        Err(Error::Invalid(_))
    ));
}
