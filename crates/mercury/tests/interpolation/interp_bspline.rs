//! Cubic B-spline interpolation: exact for cubics, the same spline as
//! CasADi's `bspline` interpolant, lanes in agreement, and C² across knots.

use mercury::casadi;
use mercury::interp::{Extrapolation, Interpolator, Method};
use mercury::{Error, Function};

/// Values of `f` on the tensor grid, first index fastest.
fn tabulate(grids: &[Vec<f64>], f: impl Fn(&[f64]) -> f64) -> Vec<f64> {
    let sizes: Vec<usize> = grids.iter().map(Vec::len).collect();
    let total: usize = sizes.iter().product();
    (0..total)
        .map(|mut flat| {
            let x: Vec<f64> = grids
                .iter()
                .map(|g| {
                    let i = flat % g.len();
                    flat /= g.len();
                    g[i]
                })
                .collect();
            f(&x)
        })
        .collect()
}

fn spline(grids: Vec<Vec<f64>>, f: impl Fn(&[f64]) -> f64) -> Interpolator {
    let values = tabulate(&grids, f);
    Interpolator::new(grids, values, Method::BSpline).unwrap()
}

fn traced(table: &Interpolator) -> Function {
    let dims = table.dims();
    Function::trace("s", &[("x", dims)], &["y"], |a| {
        vec![vec![table.eval(&a[0]).unwrap()]]
    })
    .unwrap()
}

/// Points spread over (and just past) the grid, hitting grid points too.
fn probes(lo: f64, hi: f64, n: u32) -> Vec<f64> {
    (0..=n)
        .map(|i| lo + (hi - lo) * f64::from(i) / f64::from(n))
        .collect()
}

fn cubic(x: f64) -> f64 {
    ((x - 2.0) * x + 1.0).mul_add(x, -1.0)
}

#[test]
fn cubics_are_reproduced_exactly() {
    let grid = vec![-1.0, -0.3, 0.2, 0.9, 1.4, 2.5, 3.0];
    let s = spline(vec![grid], |x| cubic(x[0]));
    for x in probes(-1.0, 3.0, 97) {
        let got = s.eval(&[x]).unwrap();
        assert!((got - cubic(x)).abs() < 1e-12, "{x}: {got} vs {}", cubic(x));
    }
    // Tensor products of cubics in 2-D, on the minimum 4 x 5 grid.
    let f = |x: &[f64]| cubic(x[0]) * (x[1] * x[1]).mul_add(x[1], -x[1]);
    let s2 = spline(
        vec![vec![0.0, 0.5, 1.5, 2.0], vec![-1.0, -0.2, 0.4, 1.0, 1.3]],
        f,
    );
    for &x in &probes(0.0, 2.0, 13) {
        for &y in &probes(-1.0, 1.3, 11) {
            let got = s2.eval(&[x, y]).unwrap();
            assert!((got - f(&[x, y])).abs() < 1e-11, "({x}, {y})");
        }
    }
}

#[test]
fn matches_casadi_bspline_and_both_lanes_agree() {
    let grids = vec![
        vec![0.0, 0.4, 1.1, 1.5, 2.3, 3.0],
        vec![-1.0, 0.0, 0.5, 1.5, 2.0],
    ];
    let f = |x: &[f64]| (1.3 * x[0]).sin() * (0.7 * x[1]).cos() + 0.1 * x[0] * x[1];
    let values = tabulate(&grids, f);
    let ours = Interpolator::new(grids.clone(), values.clone(), Method::BSpline).unwrap();
    let theirs = casadi::interpolant_with("ref", "bspline", grids, values, casadi::Dict::new());
    let lane = traced(&ours);
    for &x in &probes(0.0, 3.0, 17) {
        for &y in &probes(-1.0, 2.0, 13) {
            let native = ours.eval(&[x, y]).unwrap();
            let point = casadi::DM::from(vec![x, y]);
            let reference: Vec<casadi::DM> = theirs.call(vec![point]).unwrap();
            let reference = casadi::densify(&reference[0]).nonzeros()[0];
            assert!((native - reference).abs() < 1e-12, "CasADi ({x}, {y})");
            let sym = lane.eval(&[&[x, y]]).unwrap()[0][0];
            assert!((native - sym).abs() < 1e-12, "lanes ({x}, {y})");
        }
    }
}

#[test]
fn second_derivative_is_continuous_across_knots() {
    let grid = vec![0.0, 0.3, 0.8, 1.0, 1.7, 2.2, 3.0];
    let s = spline(vec![grid.clone()], |x| (2.0 * x[0]).sin() + x[0].exp());
    let f = traced(&s);
    let d1 = f.jacobian(0, 0).unwrap();
    let d2 = f.hessian(0, 0).unwrap();
    // The interior knots of a not-a-knot cubic are grid[2..n-2].
    for &knot in &grid[2..grid.len() - 2] {
        let at = |x: f64, g: &Function| g.eval(&[&[x]]).unwrap()[0][0];
        let h = 1e-9;
        for g in [&f, &d1, &d2] {
            let (left, right) = (at(knot - h, g), at(knot + h, g));
            assert!(
                (left - right).abs() < 1e-6,
                "jump {} at {knot}",
                right - left
            );
        }
        // The third derivative does jump there (it is a knot): finite
        // differences of the second derivative on each side differ.
        let third_left = (at(knot - h, &d2) - at(knot - 1e-3, &d2)) / (1e-3 - h);
        let third_right = (at(knot + 1e-3, &d2) - at(knot + h, &d2)) / (1e-3 - h);
        assert!((third_left - third_right).abs() > 1e-6);
    }
    // At grid points that are not knots the spline is smooth to all orders,
    // and it interpolates every grid value.
    for &g in &grid {
        let want = (2.0 * g).sin() + g.exp();
        assert!((s.eval(&[g]).unwrap() - want).abs() < 1e-12);
    }
}

#[test]
fn outside_the_grid_and_bad_tables() {
    let s = spline(vec![vec![0.0, 1.0, 2.0, 3.0]], |x| cubic(x[0]));
    // Clamped by default.
    assert!((s.eval(&[-5.0]).unwrap() - cubic(0.0)).abs() < 1e-12);
    assert!((s.eval(&[7.0]).unwrap() - cubic(3.0)).abs() < 1e-12);
    let filled = s
        .clone()
        .with_extrapolation(Extrapolation::Fill(-9.0))
        .unwrap();
    assert!((filled.eval(&[3.5]).unwrap() + 9.0).abs() < f64::EPSILON);
    assert!(s.eval(&[f64::NAN]).unwrap().is_nan());
    assert!(matches!(
        s.with_extrapolation(Extrapolation::Linear),
        Err(Error::Invalid(_))
    ));
    assert!(matches!(
        Interpolator::new(vec![vec![0.0, 1.0, 2.0]], vec![0.0; 3], Method::BSpline),
        Err(Error::Invalid(_))
    ));
    // Derivative through the traced lane matches a central difference.
    let f = traced(&spline(vec![vec![0.0, 0.5, 1.0, 2.0, 2.5]], |x| x[0].sin()));
    let d = f.jacobian(0, 0).unwrap().eval(&[&[1.3]]).unwrap()[0][0];
    let at = |x: f64| f.eval(&[&[x]]).unwrap()[0][0];
    assert!((d - (at(1.3 + 1e-6) - at(1.3 - 1e-6)) / 2e-6).abs() < 1e-7);
}
