//! Polynomial chaos, after Metis `test_polynomial_chaos.cpp`: bases are
//! orthonormal under an independent quadrature, projection and regression
//! recover polynomial models exactly, mean and variance match closed
//! forms, and traced sample values give the native coefficients.

use mercury::Error;
use mercury::Scalar;
use mercury::pce::{PceBasis, PceOptions, Truncation, polynomial, polynomial_squared_norm};
use mercury::quadrature::{
    Distribution, QuadratureGrid, RuleFamily, stochastic_quadrature_rule, tensor_product_quadrature,
};
use mercury::testing::{Model, Options, assert_differentiable, assert_dual_mode};

const FAMILIES: [Distribution; 6] = [
    Distribution::Normal,
    Distribution::Uniform,
    Distribution::Beta {
        alpha: 1.0,
        beta: 2.0,
    },
    // alpha + beta = -1: Chebyshev of the first kind.
    Distribution::Beta {
        alpha: -0.5,
        beta: -0.5,
    },
    Distribution::Gamma { alpha: 0.0 },
    Distribution::Gamma { alpha: 1.5 },
];

fn gauss_grid(dims: &[Distribution], points: usize) -> QuadratureGrid {
    let rules: Vec<_> = dims
        .iter()
        .map(|&d| stochastic_quadrature_rule(d, points, RuleFamily::Gauss).unwrap())
        .collect();
    tensor_product_quadrature(&rules).unwrap()
}

fn close(a: f64, b: f64, tol: f64) -> bool {
    (a - b).abs() <= tol * b.abs().max(1.0)
}

#[test]
fn univariate_bases_are_orthogonal_with_the_stated_norms() {
    let order = 6;
    for dist in FAMILIES {
        // Exact for degree 2 * order.
        let grid = gauss_grid(&[dist], order + 1);
        for normalized in [true, false] {
            for i in 0..=order {
                for j in 0..=order {
                    let inner: f64 = grid
                        .points
                        .iter()
                        .zip(&grid.weights)
                        .map(|(p, w)| {
                            w * polynomial(dist, i, p[0], normalized).unwrap()
                                * polynomial(dist, j, p[0], normalized).unwrap()
                        })
                        .sum();
                    let want = match (i == j, normalized) {
                        (false, _) => 0.0,
                        (true, true) => 1.0,
                        (true, false) => polynomial_squared_norm(dist, i).unwrap(),
                    };
                    assert!(
                        close(inner, want, 1e-10),
                        "{dist:?} ({i}, {j}) normalized {normalized}: {inner} vs {want}"
                    );
                }
            }
        }
    }
}

#[test]
fn known_polynomials_and_norms() {
    // He_3 = x³ - 3x, P_2 = (3x² - 1)/2, L_2 = (x² - 4x + 2)/2.
    let x = 0.7_f64;
    let he3 = polynomial(Distribution::Normal, 3, x, false).unwrap();
    assert!(close(he3, x.powi(3) - 3.0 * x, 1e-15));
    let p2 = polynomial(Distribution::Uniform, 2, x, false).unwrap();
    assert!(close(p2, 1.5f64.mul_add(x * x, -0.5), 1e-15));
    let l2 = polynomial(Distribution::Gamma { alpha: 0.0 }, 2, x, false).unwrap();
    assert!(close(l2, x.mul_add(x, -4.0 * x) * 0.5 + 1.0, 1e-15));
    // Jacobi(0, 0) is Legendre.
    let j2 = polynomial(
        Distribution::Beta {
            alpha: 0.0,
            beta: 0.0,
        },
        2,
        x,
        false,
    )
    .unwrap();
    assert!(close(j2, p2, 1e-15));
    assert!(close(
        polynomial_squared_norm(Distribution::Normal, 4).unwrap(),
        24.0,
        1e-15
    ));
    assert!(close(
        polynomial_squared_norm(Distribution::Uniform, 2).unwrap(),
        0.2,
        1e-15
    ));
}

#[test]
fn truncations_have_the_expected_terms_in_order() {
    let dims = [
        Distribution::Normal,
        Distribution::Uniform,
        Distribution::Normal,
    ];
    let total = PceBasis::new(&dims, 3, PceOptions::default()).unwrap();
    // C(3 + 3, 3).
    assert_eq!(total.terms().len(), 20);
    assert!(
        total
            .terms()
            .iter()
            .all(|t| t.multi_index.iter().sum::<usize>() <= 3)
    );
    assert_eq!(total.terms()[0].multi_index, [0, 0, 0]);
    assert_eq!(total.terms()[1].multi_index, [0, 0, 1]);
    assert_eq!(total.terms()[3].multi_index, [1, 0, 0]);
    let degrees: Vec<usize> = total
        .terms()
        .iter()
        .map(|t| t.multi_index.iter().sum())
        .collect();
    assert!(degrees.windows(2).all(|w| w[0] <= w[1]));

    let tensor = PceBasis::new(
        &dims,
        2,
        PceOptions {
            truncation: Truncation::TensorProduct,
            normalized: false,
        },
    )
    .unwrap();
    assert_eq!(tensor.terms().len(), 27);
    let last = tensor.terms().last().unwrap();
    assert_eq!(last.multi_index, [2, 2, 2]);
    // E[He_2²] E[P_2²] E[He_2²] = 2 · 1/5 · 2.
    assert!(close(last.squared_norm, 0.8, 1e-15));
}

/// `y = a + 2 ξ₀ + ξ₀ ξ₁ + 3 ξ₁²` for `ξ₀ ~ N(0, 1)`, `ξ₁ ~ U(-1, 1)`.
fn model_value<T: Scalar>(a: T, xi: &[f64]) -> T {
    a + 2.0 * xi[0] + xi[0] * xi[1] + 3.0 * xi[1] * xi[1]
}

const DIMS: [Distribution; 2] = [Distribution::Normal, Distribution::Uniform];
// Mean a + 3 E[ξ₁²] = a + 1; variance 4 + E[ξ₀²ξ₁²] + 9 Var(ξ₁²) = 4 + 1/3 + 4/5.
const MEAN_OFFSET: f64 = 1.0;
const VARIANCE: f64 = 4.0 + 1.0 / 3.0 + 0.8;

#[test]
fn projection_and_regression_recover_a_polynomial_model() {
    for normalized in [true, false] {
        let options = PceOptions {
            normalized,
            ..PceOptions::default()
        };
        let basis = PceBasis::new(&DIMS, 3, options).unwrap();
        let grid = gauss_grid(&DIMS, 4);
        let y: Vec<f64> = grid.points.iter().map(|p| model_value(0.5, p)).collect();
        let projected = basis
            .projection_coefficients(&grid.points, &grid.weights, &y)
            .unwrap();
        assert!(close(
            basis.mean(&projected).unwrap(),
            0.5 + MEAN_OFFSET,
            1e-13
        ));
        assert!(close(basis.variance(&projected).unwrap(), VARIANCE, 1e-13));

        // Pseudo-random samples on the supports: least squares interpolates
        // an exactly representable model.
        let mut state = 12_345_u64;
        let mut uniform = || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            f64::from(u32::try_from(state >> 40).unwrap()) / f64::from(1u32 << 24) * 2.0 - 1.0
        };
        let samples: Vec<[f64; 2]> = (0..40).map(|_| [3.0 * uniform(), uniform()]).collect();
        let y: Vec<f64> = samples.iter().map(|p| model_value(0.5, p)).collect();
        for ridge in [0.0, 1e-12] {
            let fitted = basis.regression_coefficients(&samples, &y, ridge).unwrap();
            for (f, p) in fitted.iter().zip(&projected) {
                assert!(close(*f, *p, 1e-9), "ridge {ridge}: {f} vs {p}");
            }
        }
    }
}

#[test]
fn nonlinear_model_converges_to_closed_form_statistics() {
    // y = exp(ξ₀ + ξ₁) with independent standard normals: mean e,
    // variance e² (e² - 1).
    let dims = [Distribution::Normal; 2];
    let basis = PceBasis::new(&dims, 12, PceOptions::default()).unwrap();
    let grid = gauss_grid(&dims, 20);
    let y: Vec<f64> = grid.points.iter().map(|p| (p[0] + p[1]).exp()).collect();
    let c = basis
        .projection_coefficients(&grid.points, &grid.weights, &y)
        .unwrap();
    let e = std::f64::consts::E;
    assert!(close(basis.mean(&c).unwrap(), e, 1e-12));
    assert!(close(
        basis.variance(&c).unwrap(),
        e * e * (e * e - 1.0),
        1e-6
    ));
}

/// The model of `projection_and_regression…` with `a = x[0]` traced; the
/// outputs are the projected and regressed coefficients, mean and variance.
struct Statistics(PceBasis, QuadratureGrid);

impl Model for Statistics {
    fn eval<T: Scalar>(&self, x: &[T]) -> Vec<T> {
        let Self(basis, grid) = self;
        let y: Vec<T> = grid
            .points
            .iter()
            .map(|p| model_value(x[0] * x[1], p))
            .collect();
        let mut out = basis
            .projection_coefficients(&grid.points, &grid.weights, &y)
            .unwrap();
        out.extend(
            basis
                .regression_coefficients(&grid.points, &y, 0.0)
                .unwrap(),
        );
        out.push(basis.mean(&out[..basis.terms().len()]).unwrap());
        out.push(basis.variance(&out[..basis.terms().len()]).unwrap());
        out
    }
}

/// Every basis term at `x`.
struct Eval(PceBasis);

impl Model for Eval {
    fn eval<T: Scalar>(&self, x: &[T]) -> Vec<T> {
        self.0.evaluate(x).unwrap()
    }
}

#[test]
fn native_and_traced_agree() {
    let basis = PceBasis::new(&DIMS, 2, PceOptions::default()).unwrap();
    let m = Statistics(basis, gauss_grid(&DIMS, 3));
    let points: [&[f64]; 2] = [&[0.5, 2.0], &[-1.2, 0.3]];
    assert_dual_mode(&m, &points, &Options::default());
    assert_differentiable(&m, &points, &Options::default());
    // Evaluating the basis itself at a traced point.
    let basis = PceBasis::new(&FAMILIES[..3], 3, PceOptions::default()).unwrap();
    let points: [&[f64]; 2] = [&[0.3, -0.4, 0.1], &[-1.1, 0.9, -0.7]];
    let m = Eval(basis);
    assert_dual_mode(&m, &points, &Options::default());
    assert_differentiable(&m, &points, &Options::default());
}

#[allow(clippy::needless_pass_by_value)] // Takes each call's result inline.
fn invalid<T>(r: Result<T, Error>) -> bool {
    matches!(r, Err(Error::Invalid(_)))
}

#[test]
fn invalid_requests_are_errors() {
    let options = PceOptions::default();
    assert!(invalid(PceBasis::new(&[], 2, options)));
    assert!(invalid(PceBasis::new(
        &[Distribution::Gamma { alpha: -1.0 }],
        2,
        options
    )));
    assert!(invalid(PceBasis::new(
        &[Distribution::Normal; 64],
        1 << 20,
        options
    )));
    assert!(invalid(polynomial(
        Distribution::Beta {
            alpha: -2.0,
            beta: 0.0
        },
        1,
        0.0,
        true
    )));

    let basis = PceBasis::new(&DIMS, 2, options).unwrap();
    let grid = gauss_grid(&DIMS, 3);
    let y = vec![1.0; grid.points.len()];
    assert!(invalid(basis.evaluate(&[0.0])));
    assert!(invalid(basis.design_matrix::<Vec<f64>>(&[])));
    assert!(invalid(basis.design_matrix(&[[0.0, f64::NAN]])));
    assert!(invalid(basis.projection_coefficients(
        &grid.points,
        &grid.weights[1..],
        &y
    )));
    assert!(invalid(basis.projection_coefficients(
        &grid.points,
        &grid.weights,
        &y[1..]
    )));
    assert!(invalid(basis.regression_coefficients(
        &grid.points[..3],
        &y[..3],
        0.0
    )));
    assert!(invalid(basis.regression_coefficients(
        &grid.points,
        &y,
        -1.0
    )));
    assert!(invalid(basis.regression_coefficients(
        &grid.points,
        &y,
        f64::NAN
    )));
    // Every sample repeated: rank 1.
    let repeated = vec![[0.3, 0.2]; 10];
    assert!(invalid(
        basis.regression_coefficients(&repeated, &[1.0; 10], 0.0)
    ));
    assert!(invalid(basis.mean(&[1.0])));
    assert!(invalid(basis.variance(&y)));
}
