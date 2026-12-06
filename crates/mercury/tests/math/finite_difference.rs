//! Finite differences and collocation defects, ported from Metis
//! `tests/math/test_finite_diff.cpp`.

use mercury::testing::{Model, Options, assert_differentiable};
use mercury::{
    Error, Function, Grid, IntegrationMethod, Result, Scalar, Sym, backward_difference,
    central_difference, finite_difference_coefficients, forward_difference, integration_defects,
};

fn assert_close(got: &[f64], want: &[f64]) {
    assert_eq!(got.len(), want.len(), "{got:?} vs {want:?}");
    for (g, w) in got.iter().zip(want) {
        assert!(
            (g - w).abs() <= 1e-12 * w.abs().max(1.0),
            "{got:?} vs {want:?}"
        );
    }
}

#[test]
fn fornberg_matches_published_tables() {
    let c = |x: &[f64], x0: f64, d: usize| finite_difference_coefficients(x, x0, d).unwrap();
    // Central, uniform (Fornberg 1988, table 1).
    assert_close(&c(&[-1.0, 0.0, 1.0], 0.0, 1), &[-0.5, 0.0, 0.5]);
    assert_close(&c(&[-1.0, 0.0, 1.0], 0.0, 2), &[1.0, -2.0, 1.0]);
    assert_close(
        &c(&[-2.0, -1.0, 0.0, 1.0, 2.0], 0.0, 1),
        &[1.0 / 12.0, -2.0 / 3.0, 0.0, 2.0 / 3.0, -1.0 / 12.0],
    );
    assert_close(
        &c(&[-2.0, -1.0, 0.0, 1.0, 2.0], 0.0, 2),
        &[-1.0 / 12.0, 4.0 / 3.0, -2.5, 4.0 / 3.0, -1.0 / 12.0],
    );
    assert_close(
        &c(&[-2.0, -1.0, 0.0, 1.0, 2.0], 0.0, 4),
        &[1.0, -4.0, 6.0, -4.0, 1.0],
    );
    // One-sided (table 3).
    assert_close(&c(&[0.0, 1.0, 2.0], 0.0, 1), &[-1.5, 2.0, -0.5]);
    assert_close(
        &c(&[0.0, 1.0, 2.0, 3.0], 0.0, 1),
        &[-11.0 / 6.0, 3.0, -1.5, 1.0 / 3.0],
    );
    assert_close(&c(&[0.0, 1.0, 2.0, 3.0], 0.0, 2), &[2.0, -5.0, 4.0, -1.0]);
    // Metis's nonuniform case, and interpolation (derivative 0) between
    // points.
    assert_close(&c(&[0.0, 1.0, 3.0], 0.0, 1), &[-4.0 / 3.0, 1.5, -1.0 / 6.0]);
    assert_close(&c(&[0.0, 1.0], 0.25, 0), &[0.75, 0.25]);
}

#[test]
fn fornberg_is_exact_for_polynomials_below_the_stencil_size() {
    let x = [-0.4, 0.1, 0.35, 0.9, 1.6];
    let p = |t: f64| 2.0 - t + 0.5 * t.powi(2) - 1.5 * t.powi(3) + 0.25 * t.powi(4);
    let derivatives = |t: f64| {
        [
            p(t),
            -1.0 + t - 4.5 * t * t + t.powi(3),
            1.0 - 9.0 * t + 3.0 * t * t,
            -9.0 + 6.0 * t,
            6.0,
        ]
    };
    let x0 = 0.6;
    for (d, want) in derivatives(x0).into_iter().enumerate() {
        let w = finite_difference_coefficients(&x, x0, d).unwrap();
        let got: f64 = w.iter().zip(&x).map(|(w, &x)| w * p(x)).sum();
        assert!(
            (got - want).abs() < 1e-10,
            "derivative {d}: {got} vs {want}"
        );
    }
}

#[test]
fn differences_of_samples() {
    let x = [0.0, 1.0, 2.0, 3.0, 4.0];
    let f = [0.0, 1.0, 4.0, 9.0, 16.0];
    assert_eq!(forward_difference(&f, &x).unwrap(), [1.0, 3.0, 5.0, 7.0]);
    // Central differences of x² are exact: 2x at the interior points.
    assert_eq!(central_difference(&f, &x).unwrap(), [2.0, 4.0, 6.0]);
    assert_eq!(
        backward_difference(&[1.0, 2.0, 5.0], &[0.0, 1.0, 3.0]).unwrap(),
        [1.0, 1.5]
    );
}

#[test]
fn defects_vanish_on_exact_trajectories() {
    use IntegrationMethod::{BackwardEuler, ForwardEuler, Trapezoidal};
    let t = [0.0, 0.3, 0.5, 1.2, 2.0];
    let map = |f: fn(f64) -> f64| t.map(f);
    // A line under Euler: both rules integrate a constant derivative.
    for method in [ForwardEuler, BackwardEuler, Trapezoidal] {
        let d = integration_defects(&map(|t| 2.0 * t - 1.0), &[2.0; 5], Grid::Points(&t), method)
            .unwrap();
        assert_close(&d, &[0.0; 4]);
    }
    // A quadratic under trapezoidal: the rule is exact for a linear ẋ.
    let x = map(|t| t * t - t);
    let xdot = map(|t| 2.0 * t - 1.0);
    let d = integration_defects(&x, &xdot, Grid::Points(&t), Trapezoidal).unwrap();
    assert_close(&d, &[0.0; 4]);
    // Euler's first-order error is the interval's h²: x = t², ẋ = 2t.
    let x = map(|t| t * t);
    let xdot = map(|t| 2.0 * t);
    let fwd = integration_defects(&x, &xdot, Grid::Points(&t), ForwardEuler).unwrap();
    let bwd = integration_defects(&x, &xdot, Grid::Points(&t), BackwardEuler).unwrap();
    let h2: Vec<f64> = t.windows(2).map(|w| (w[1] - w[0]).powi(2)).collect();
    assert_close(&fwd, &h2);
    assert_close(&bwd, &h2.iter().map(|h| -h).collect::<Vec<_>>());
    // A uniform grid is the same as its points.
    let u = [0.0, 0.5, 1.0];
    assert_eq!(
        integration_defects(
            &[0.0, 1.0, 3.0],
            &[1.0, 2.0, 3.0],
            Grid::Uniform(0.5),
            Trapezoidal
        ),
        integration_defects(
            &[0.0, 1.0, 3.0],
            &[1.0, 2.0, 3.0],
            Grid::Points(&u),
            Trapezoidal
        ),
    );
}

fn invalid<T: std::fmt::Debug>(r: Result<T>) {
    match r {
        Err(Error::Invalid(_)) => {}
        other => panic!("expected Error::Invalid, got {other:?}"),
    }
}

fn shape<T: std::fmt::Debug>(r: Result<T>) {
    match r {
        Err(Error::Shape { .. }) => {}
        other => panic!("expected Error::Shape, got {other:?}"),
    }
}

#[test]
fn rejects_bad_requests() {
    shape(forward_difference(&[0.0, 1.0, 4.0], &[0.0, 1.0, 2.0, 3.0]));
    invalid(forward_difference(&[0.0], &[0.0]));
    invalid(backward_difference(&[0.0], &[0.0]));
    shape(central_difference(
        &[0.0, 1.0, 4.0],
        &[0.0, 1.0, 2.0, 3.0, 4.0],
    ));
    invalid(central_difference(&[0.0, 1.0], &[0.0, 1.0]));
    invalid(finite_difference_coefficients(&[0.0, 1.0], 0.0, 2));
    invalid(finite_difference_coefficients(&[0.0, 1.0, 0.0], 0.0, 1));
    shape(integration_defects(
        &[0.0, 1.0],
        &[0.0, 1.0, 2.0],
        Grid::Uniform(1.0),
        IntegrationMethod::Trapezoidal,
    ));
    shape(integration_defects(
        &[0.0, 1.0],
        &[0.0, 1.0],
        Grid::Points(&[0.0]),
        IntegrationMethod::Trapezoidal,
    ));
    invalid(integration_defects(
        &[0.0],
        &[0.0],
        Grid::Uniform(1.0),
        IntegrationMethod::Trapezoidal,
    ));
    Function::trace("c", &[("x", 1)], &["w"], |x| {
        let x = x[0][0];
        invalid(finite_difference_coefficients(
            &[Sym::from(1.0), x, Sym::from(1.0)],
            x,
            1,
        ));
        vec![finite_difference_coefficients(&[Sym::from(0.0), x], x, 1).unwrap()]
    })
    .unwrap();
}

/// Every operation on three samples `f`, their derivatives `ẋ` and points
/// `x`, all inputs.
struct FiniteDifferences;

impl Model for FiniteDifferences {
    fn eval<T: Scalar>(&self, v: &[T]) -> Vec<T> {
        let (f, rest) = v.split_at(3);
        let (xdot, x) = rest.split_at(3);
        let mut out = forward_difference(f, x).unwrap();
        out.extend(backward_difference(f, x).unwrap());
        out.extend(central_difference(f, x).unwrap());
        for d in 0..3 {
            out.extend(finite_difference_coefficients(x, f[0], d).unwrap());
        }
        for method in [
            IntegrationMethod::ForwardEuler,
            IntegrationMethod::BackwardEuler,
            IntegrationMethod::Trapezoidal,
        ] {
            out.extend(integration_defects(f, xdot, Grid::Points(x), method).unwrap());
        }
        out
    }
}

#[test]
fn native_and_traced_agree_with_exact_derivatives() {
    assert_differentiable(
        &FiniteDifferences,
        &[
            &[0.3, -1.0, 2.0, 0.5, 1.1, 0.0, 0.0, 0.4, 1.0],
            &[1.0, 2.0, 0.0, -0.5, 3.0, -1.0, -1.0, 0.3, 1.5],
        ],
        &Options::default(),
    );
}
