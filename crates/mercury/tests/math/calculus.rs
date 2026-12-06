//! Calculus on samples, ported from Metis `tests/math/test_calculus.cpp` and
//! `tests/math/test_calculus_diff.cpp`.

#![allow(clippy::float_cmp)] // Exact results are the property under test.

use std::f64::consts::{FRAC_PI_2, PI, TAU};

use mercury::testing::{Model, Options, Tolerance, assert_differentiable};
use mercury::{
    Error, Function, Grid, Order, Result, Scalar, Sym, cumtrapz, diff, gradient, gradient_periodic,
    trapz,
};

fn assert_close(got: &[f64], want: &[f64], tol: f64) {
    assert_eq!(got.len(), want.len(), "{got:?} vs {want:?}");
    for (g, w) in got.iter().zip(want) {
        assert!(
            (g - w).abs() <= tol * w.abs().max(1.0),
            "{got:?} vs {want:?}"
        );
    }
}

fn map(x: &[f64], f: impl Fn(f64) -> f64) -> Vec<f64> {
    x.iter().copied().map(f).collect()
}

/// A nonuniform grid.
const X: [f64; 6] = [-1.0, -0.7, 0.1, 0.4, 1.2, 2.0];

#[test]
fn diff_trapz_and_cumtrapz() {
    assert_eq!(diff(&[0.0, 1.0, 4.0]), [1.0, 3.0]);
    assert!(diff::<f64>(&[2.0]).is_empty());
    // Lines integrate exactly on any grid.
    let line = map(&X, |x| 3.0 * x - 1.0);
    let exact = |a: f64, b: f64| 1.5 * (b * b - a * a) - (b - a);
    let total = trapz(&line, Grid::Points(&X)).unwrap();
    assert!((total - exact(-1.0, 2.0)).abs() < 1e-14);
    let running = cumtrapz(&line, Grid::Points(&X)).unwrap();
    assert_close(&running, &map(&X, |b| exact(-1.0, b)), 1e-14);
    // Metis's nonuniform and uniform cases.
    assert_eq!(
        cumtrapz(&[0.0, 1.0, 2.0], Grid::Points(&[0.0, 1.0, 8.0])).unwrap(),
        [0.0, 0.5, 11.0]
    );
    assert_eq!(
        cumtrapz(&[0.0, 1.0, 2.0], Grid::Uniform(2.0)).unwrap(),
        [0.0, 1.0, 4.0]
    );
    assert_eq!(trapz(&[1.0, 3.0, 5.0], Grid::Uniform(0.5)).unwrap(), 3.0);
    assert_eq!(trapz(&[4.0], Grid::Uniform(1.0)).unwrap(), 0.0);
    assert!(cumtrapz::<f64>(&[], Grid::Uniform(1.0)).unwrap().is_empty());
}

#[test]
fn gradient_is_exact_on_polynomials_of_its_order() {
    use Order::{First, Second};
    let quad = |x: f64| 2.0 * x * x - x + 0.5;
    let cubic = |x: f64| x * x * x - 2.0 * x * x + x;
    let f = map(&X, quad);
    // First derivative, second-order edges: exact for quadratics.
    let g = gradient(&f, Grid::Points(&X), Second, First).unwrap();
    assert_close(&g, &map(&X, |x| 4.0 * x - 1.0), 1e-12);
    // First-order edges: interior still exact for quadratics, edges for lines.
    let g = gradient(&f, Grid::Points(&X), First, First).unwrap();
    assert_close(&g[1..5], &map(&X[1..5], |x| 4.0 * x - 1.0), 1e-12);
    let line = map(&X, |x| 3.0 * x);
    let g = gradient(&line, Grid::Points(&X), First, First).unwrap();
    assert_close(&g, &[3.0; 6], 1e-12);
    // Second derivative of a quadratic is exact everywhere on any grid.
    let g = gradient(&f, Grid::Points(&X), First, Second).unwrap();
    assert_close(&g, &[4.0; 6], 1e-12);
    // On a uniform grid the second derivative of a cubic is exact inside,
    // and at the edges with second-order edges.
    let u: Vec<f64> = (0..7).map(|i| f64::from(i) * 0.5 - 1.0).collect();
    let g = gradient(&map(&u, cubic), Grid::Uniform(0.5), Second, Second).unwrap();
    assert_close(&g, &map(&u, |x| 6.0 * x - 4.0), 1e-12);
    // Metis: x³ on a unit grid has interior error exactly h²·f'''/6 = 1.
    let u: Vec<f64> = (-4..=4).map(f64::from).collect();
    let g = gradient(&map(&u, |x| x * x * x), Grid::Uniform(1.0), First, First).unwrap();
    for i in 1..8 {
        assert!((g[i] - 3.0 * u[i] * u[i] - 1.0).abs() < 1e-12);
    }
    // Two samples are enough for a first derivative with first-order edges.
    let g = gradient(&[0.0, 3.0], Grid::Uniform(1.0), First, First).unwrap();
    assert_eq!(g, [3.0, 3.0]);
}

#[test]
fn periodic_gradient_wraps_around() {
    // Metis: sin at quarter turns.
    let g = gradient_periodic(
        &[0.0, 1.0, 0.0, -1.0],
        Grid::Uniform(FRAC_PI_2),
        TAU,
        Order::First,
    )
    .unwrap();
    let e = 2.0 / PI;
    assert_close(&g, &[e, 0.0, -e, 0.0], 1e-12);

    // Second order on uniform and nonuniform grids: doubling the samples
    // quarters the error.
    let error = |n: u32, jitter: f64, order: Order| {
        let x: Vec<f64> = (0..n)
            .map(|i| {
                let s = TAU * f64::from(i) / f64::from(n);
                s + jitter * (s * 3.0).sin() / f64::from(n)
            })
            .collect();
        let g = gradient_periodic(&map(&x, f64::sin), Grid::Points(&x), TAU, order).unwrap();
        let want = map(
            &x,
            if order == Order::First {
                f64::cos
            } else {
                |x: f64| -x.sin()
            },
        );
        g.iter()
            .zip(&want)
            .map(|(g, w)| (g - w).abs())
            .fold(0.0, f64::max)
    };
    for (jitter, order) in [
        (0.0, Order::First),
        (0.0, Order::Second),
        (0.5, Order::First),
    ] {
        let ratio = error(32, jitter, order) / error(64, jitter, order);
        assert!((3.5..4.5).contains(&ratio), "{jitter} {order:?}: {ratio}");
    }
}

fn invalid<T: std::fmt::Debug>(r: Result<T>) {
    match r {
        Err(Error::Invalid(_)) => {}
        other => panic!("expected Error::Invalid, got {other:?}"),
    }
}

#[test]
fn rejects_bad_requests() {
    use Order::{First, Second};
    let y = [0.0, 1.0, 0.0, -1.0, 0.0];
    // Metis: repeating the first sample leaves no wrap interval.
    invalid(gradient_periodic(&y, Grid::Uniform(FRAC_PI_2), TAU, First));
    invalid(gradient_periodic(&[1.0], Grid::Uniform(1.0), 5.0, First));
    assert!(matches!(
        gradient(&y, Grid::Points(&[0.0, 1.0]), First, First),
        Err(Error::Shape { .. })
    ));
    assert!(matches!(
        cumtrapz(&y, Grid::Points(&[0.0; 4])),
        Err(Error::Shape { .. })
    ));
    invalid(gradient(&[1.0], Grid::Uniform(1.0), First, First));
    invalid(gradient(&[1.0, 2.0], Grid::Uniform(1.0), Second, First));
    invalid(gradient(&[1.0, 2.0], Grid::Uniform(1.0), First, Second));
    invalid(gradient(
        &[1.0, 2.0, 3.0],
        Grid::Uniform(1.0),
        Second,
        Second,
    ));
    Function::trace("p", &[("y", 4)], &["g"], |x| {
        let period = Sym::from(2.0);
        invalid(gradient_periodic(
            &x[0],
            Grid::Uniform(Sym::from(1.0)),
            period,
            First,
        ));
        vec![x[0].clone()]
    })
    .unwrap();
}

/// Every operation on `n` samples followed by their `n` grid points, all
/// inputs.
struct Calculus {
    n: usize,
}

impl Model for Calculus {
    fn eval<T: Scalar>(&self, v: &[T]) -> Vec<T> {
        let (f, x) = v.split_at(self.n);
        let grid = Grid::Points(x);
        let mut out = diff(f);
        out.push(trapz(f, grid).unwrap());
        out.extend(cumtrapz(f, grid).unwrap());
        for edge in [Order::First, Order::Second] {
            for d in [Order::First, Order::Second] {
                out.extend(gradient(f, grid, edge, d).unwrap());
            }
        }
        let period = x[self.n - 1] - x[0] + 0.9;
        for d in [Order::First, Order::Second] {
            out.extend(gradient_periodic(f, grid, period, d).unwrap());
        }
        out
    }
}

#[test]
fn native_and_traced_agree_with_exact_derivatives() {
    let model = Calculus { n: 5 };
    assert_differentiable(
        &model,
        &[
            &[0.3, -1.0, 2.0, 0.5, 1.1, 0.0, 0.4, 1.0, 1.3, 2.2],
            &[1.0, 2.0, 0.0, -0.5, 3.0, -1.0, -0.2, 0.3, 1.5, 1.7],
        ],
        // Second derivatives on close points reach 10², so finite-difference
        // rounding on exact zeros is about 1e-8.
        &Options {
            jacobian: Tolerance {
                abs: 1e-6,
                rel: 1e-5,
            },
            ..Options::default()
        },
    );
}
