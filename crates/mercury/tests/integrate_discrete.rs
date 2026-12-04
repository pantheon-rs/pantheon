//! Discrete integration, ported from Metis
//! `tests/math/test_integrate_discrete.cpp`.

#![allow(clippy::float_cmp)] // Exact results are the property under test.

use mercury::testing::{Model, Options, assert_differentiable};
use mercury::{
    CurvatureMethod, DiscreteMethod, Endpoints, Error, Grid, Result, Scalar,
    integrate_discrete_intervals, integrate_discrete_squared_curvature,
};

use DiscreteMethod::{
    BackwardEuler, BackwardSimpson, Cubic, ForwardEuler, ForwardSimpson, Simpson, Trapezoidal,
};

/// A nonuniform grid.
const X: [f64; 7] = [-1.0, -0.6, 0.1, 0.3, 1.0, 1.4, 2.5];

fn assert_close(got: &[f64], want: &[f64]) {
    assert_eq!(got.len(), want.len(), "{got:?} vs {want:?}");
    for (g, w) in got.iter().zip(want) {
        assert!(
            (g - w).abs() <= 1e-12 * w.abs().max(1.0),
            "{got:?} vs {want:?}"
        );
    }
}

/// Exact integrals of the polynomial with antiderivative `big_f` over the
/// intervals of `X` from `first` to `last` inclusive.
fn exact(big_f: impl Fn(f64) -> f64, first: usize, last: usize) -> Vec<f64> {
    (first..=last)
        .map(|j| big_f(X[j + 1]) - big_f(X[j]))
        .collect()
}

fn intervals(f: impl Fn(f64) -> f64, method: DiscreteMethod, endpoints: Endpoints) -> Vec<f64> {
    integrate_discrete_intervals(&X.map(f), Grid::Points(&X), true, method, endpoints).unwrap()
}

#[test]
fn each_method_is_exact_on_its_polynomial_degree() {
    use Endpoints::{Ignore, LowerOrder};
    let constant = |_: f64| -2.0;
    for method in [ForwardEuler, BackwardEuler, Trapezoidal] {
        assert_close(
            &intervals(constant, method, LowerOrder),
            &exact(|x| -2.0 * x, 0, 5),
        );
    }
    let line = |x: f64| 3.0 * x - 1.0;
    let line_int = |x: f64| 1.5 * x * x - x;
    assert_close(
        &intervals(line, Trapezoidal, LowerOrder),
        &exact(line_int, 0, 5),
    );

    let quad = |x: f64| -(x * x) + 0.5 * x - 2.0;
    let quad_int = |x: f64| -x.powi(3) / 3.0 + 0.25 * x * x - 2.0 * x;
    assert_close(
        &intervals(quad, Simpson, LowerOrder),
        &exact(quad_int, 0, 5),
    );
    assert_close(
        &intervals(quad, ForwardSimpson, Ignore),
        &exact(quad_int, 0, 4),
    );
    assert_close(
        &intervals(quad, BackwardSimpson, Ignore),
        &exact(quad_int, 1, 5),
    );
    // Cubic's Simpson ends keep it exact on quadratics.
    assert_close(&intervals(quad, Cubic, LowerOrder), &exact(quad_int, 0, 5));

    let cubic = |x: f64| x.powi(3) - 2.0 * x + 0.5;
    let cubic_int = |x: f64| 0.25 * x.powi(4) - x * x + 0.5 * x;
    assert_close(&intervals(cubic, Cubic, Ignore), &exact(cubic_int, 1, 4));
}

#[test]
fn lower_order_endpoints_and_means() {
    let f = X.map(|x| x * x);
    let grid = Grid::Points(&X);
    // Forward Simpson's last interval falls back to the trapezoid.
    let fwd = integrate_discrete_intervals(&f, grid, true, ForwardSimpson, Endpoints::LowerOrder)
        .unwrap();
    let trap =
        integrate_discrete_intervals(&f, grid, true, Trapezoidal, Endpoints::LowerOrder).unwrap();
    assert_eq!(fwd.len(), 6);
    assert_eq!(fwd[5], trap[5]);
    // Without dx the result is the mean value on each interval.
    let means = integrate_discrete_intervals(&f, grid, false, Simpson, Endpoints::Ignore).unwrap();
    let integrals =
        integrate_discrete_intervals(&f, grid, true, Simpson, Endpoints::Ignore).unwrap();
    for j in 0..6 {
        assert!((means[j] * (X[j + 1] - X[j]) - integrals[j]).abs() < 1e-14);
    }
    // Metis fused Simpson by root mean square, which loses the sign of a
    // negative integrand.
    let negative = integrate_discrete_intervals(
        &X.map(|x| -(x * x) - 1.0),
        grid,
        true,
        Simpson,
        Endpoints::LowerOrder,
    )
    .unwrap();
    assert!(negative.iter().all(|&v| v < 0.0), "{negative:?}");
}

#[test]
fn squared_curvature_is_exact_on_quadratics() {
    // f = a·x² has f'' = 2a, so each interval holds 4a²·h.
    let a = 1.5;
    let f = X.map(|x| a * x * x - x + 3.0);
    let want: Vec<f64> = X.windows(2).map(|w| 4.0 * a * a * (w[1] - w[0])).collect();
    for method in [
        CurvatureMethod::Simpson,
        CurvatureMethod::HybridSimpsonCubic,
    ] {
        let got = integrate_discrete_squared_curvature(&f, Grid::Points(&X), method).unwrap();
        assert_close(&got, &want);
    }
    // A line has no curvature.
    let line = integrate_discrete_squared_curvature(
        &[1.0, 2.0, 3.0, 4.0],
        Grid::Uniform(1.0),
        CurvatureMethod::HybridSimpsonCubic,
    )
    .unwrap();
    assert_close(&line, &[0.0; 3]);
}

fn invalid<T: std::fmt::Debug>(r: Result<T>) {
    match r {
        Err(Error::Invalid(_)) => {}
        other => panic!("expected Error::Invalid, got {other:?}"),
    }
}

#[test]
fn rejects_too_few_samples() {
    let g = Grid::Uniform(1.0);
    let lo = Endpoints::LowerOrder;
    invalid(integrate_discrete_intervals(
        &[1.0],
        g,
        true,
        Trapezoidal,
        lo,
    ));
    invalid(integrate_discrete_intervals(
        &[1.0, 2.0],
        g,
        true,
        Simpson,
        lo,
    ));
    invalid(integrate_discrete_intervals(
        &[1.0, 2.0, 3.0],
        g,
        true,
        Cubic,
        lo,
    ));
    invalid(integrate_discrete_squared_curvature(
        &[1.0, 2.0],
        g,
        CurvatureMethod::Simpson,
    ));
    assert!(matches!(
        integrate_discrete_intervals(
            &[1.0, 2.0, 3.0],
            Grid::Points(&[0.0, 1.0]),
            true,
            Simpson,
            lo
        ),
        Err(Error::Shape { .. })
    ));
}

/// Every method on `n` samples and their `n` grid points, all inputs.
struct Discrete {
    n: usize,
}

impl Model for Discrete {
    fn eval<T: Scalar>(&self, v: &[T]) -> Vec<T> {
        let (f, x) = v.split_at(self.n);
        let grid = Grid::Points(x);
        let mut out = Vec::new();
        for method in [
            ForwardEuler,
            BackwardEuler,
            Trapezoidal,
            ForwardSimpson,
            BackwardSimpson,
            Simpson,
            Cubic,
        ] {
            for endpoints in [Endpoints::LowerOrder, Endpoints::Ignore] {
                for by_dx in [true, false] {
                    out.extend(
                        integrate_discrete_intervals(f, grid, by_dx, method, endpoints).unwrap(),
                    );
                }
            }
        }
        for method in [
            CurvatureMethod::Simpson,
            CurvatureMethod::HybridSimpsonCubic,
        ] {
            out.extend(integrate_discrete_squared_curvature(f, grid, method).unwrap());
        }
        out
    }
}

#[test]
fn native_and_traced_agree_with_exact_derivatives() {
    assert_differentiable(
        &Discrete { n: 5 },
        &[
            &[0.3, -1.0, 2.0, 0.5, 1.1, 0.0, 0.4, 1.0, 1.3, 2.2],
            &[1.0, 2.0, 0.0, -0.5, 3.0, -1.0, -0.2, 0.3, 1.5, 1.7],
        ],
        &Options::default(),
    );
}
