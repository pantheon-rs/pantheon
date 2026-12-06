//! Parametric tables, after Metis `make_parametric_interpolant`: table
//! values as inputs, for every method. Lanes agree with an ordinary table
//! over the same values, gradients with respect to the values match finite
//! differences, and a least-squares table fit converges.

#![allow(clippy::many_single_char_names)] // Names as in the math.

use mercury::interp::{Extrapolation, Interpolator, Method};
use mercury::{Error, Function, Sym};

const METHODS: [Method; 4] = [
    Method::Linear,
    Method::Nearest,
    Method::Hermite,
    Method::BSpline,
];

fn grids() -> Vec<Vec<f64>> {
    vec![vec![0.0, 0.6, 1.1, 2.0, 2.4], vec![-1.0, -0.2, 0.5, 1.0]]
}

fn values() -> Vec<f64> {
    (0..20)
        .map(|i| (f64::from(i) * 0.37).sin() + 0.05 * f64::from(i))
        .collect()
}

/// `(values, x) -> y` for a parametric table.
fn traced(table: &Interpolator) -> Function {
    let size = table.values().len();
    Function::trace("p", &[("v", size), ("x", table.dims())], &["y"], |a| {
        vec![vec![table.eval_with_values(&a[0], &a[1]).unwrap()]]
    })
    .unwrap()
}

fn probes() -> Vec<[f64; 2]> {
    let mut out = Vec::new();
    for i in 0..=12 {
        for j in 0..=9 {
            out.push([
                -0.2 + 2.8 * f64::from(i) / 12.0,
                -1.2 + 2.4 * f64::from(j) / 9.0,
            ]);
        }
    }
    out
}

#[test]
fn every_method_matches_a_fixed_table_on_both_lanes() {
    let v = values();
    for method in METHODS {
        let fixed = Interpolator::new(grids(), v.clone(), method).unwrap();
        let param = Interpolator::parametric(grids(), method).unwrap();
        let f = traced(&param);
        for x in probes() {
            let want = fixed.eval(&x).unwrap();
            let native = param.eval_with_values(&v, &x).unwrap();
            assert!((native - want).abs() < 1e-14, "{method:?} native at {x:?}");
            let sym = f.eval(&[&v, &x]).unwrap()[0][0];
            assert!((sym - want).abs() < 1e-11, "{method:?} traced at {x:?}");
        }
    }
}

#[test]
fn gradients_with_respect_to_values_match_finite_differences() {
    let v = values();
    for method in METHODS {
        let param = Interpolator::parametric(grids(), method)
            .unwrap()
            .with_extrapolation(Extrapolation::Clamp)
            .unwrap();
        let grad = traced(&param).jacobian(0, 0).unwrap();
        for x in [[0.3, 0.1], [1.7, -0.6], [2.4, 1.0], [3.0, -2.0]] {
            let g = grad.eval(&[&v, &x]).unwrap().remove(0);
            for i in 0..v.len() {
                let shifted = |d: f64| {
                    let mut w = v.clone();
                    w[i] += d;
                    param.eval_with_values(&w, &x).unwrap()
                };
                let fd = (shifted(1e-6) - shifted(-1e-6)) / 2e-6;
                assert!((g[i] - fd).abs() < 1e-8, "{method:?} value {i} at {x:?}");
            }
        }
    }
}

/// Solves the symmetric positive definite `a x = b` (row-major) by
/// Gaussian elimination, for the normal equations.
fn solve(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Vec<f64> {
    let n = b.len();
    for k in 0..n {
        let pivot_row = a[k].clone();
        for i in k + 1..n {
            let f = a[i][k] / pivot_row[k];
            for (aij, akj) in a[i][k..].iter_mut().zip(&pivot_row[k..]) {
                *aij -= f * akj;
            }
            b[i] -= f * b[k];
        }
    }
    for k in (0..n).rev() {
        let tail: f64 = (k + 1..n).map(|j| a[k][j] * b[j]).sum();
        b[k] = (b[k] - tail) / a[k][k];
    }
    b
}

#[test]
fn least_squares_table_fit_converges() {
    // Fit a 1-D B-spline table to noisy-free samples of a smooth function by
    // Gauss-Newton on the residuals, differentiated through the table.
    let grid = vec![0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0];
    let truth = |x: f64| (1.4 * x).sin() + 0.2 * x * x;
    let samples: Vec<f64> = (0..60).map(|i| 3.0 * f64::from(i) / 59.0).collect();
    let data: Vec<f64> = samples.iter().map(|&x| truth(x)).collect();
    let table = Interpolator::parametric(vec![grid.clone()], Method::BSpline).unwrap();
    let residual = Function::trace("r", &[("v", grid.len())], &["r"], |a| {
        vec![
            samples
                .iter()
                .zip(&data)
                .map(|(&x, &d)| table.eval_with_values(&a[0], &[Sym::from(x)]).unwrap() - d)
                .collect(),
        ]
    })
    .unwrap();
    let jacobian = residual.jacobian(0, 0).unwrap();
    let loss = |v: &[f64]| -> f64 {
        residual.eval(&[v]).unwrap()[0]
            .as_slice()
            .iter()
            .map(|r| r * r)
            .sum()
    };

    let mut v = vec![0.0; grid.len()];
    let mut losses = vec![loss(&v)];
    for _ in 0..3 {
        let r = residual.eval(&[&v]).unwrap().remove(0).into_vec();
        let j = jacobian.eval(&[&v]).unwrap().remove(0);
        let n = v.len();
        let jtj: Vec<Vec<f64>> = (0..n)
            .map(|a| {
                (0..n)
                    .map(|b| (0..r.len()).map(|k| j[(k, a)] * j[(k, b)]).sum())
                    .collect()
            })
            .collect();
        let jtr: Vec<f64> = (0..n)
            .map(|a| -(0..r.len()).map(|k| j[(k, a)] * r[k]).sum::<f64>())
            .collect();
        let step = solve(jtj, jtr);
        for (vi, si) in v.iter_mut().zip(&step) {
            *vi += si;
        }
        losses.push(loss(&v));
    }
    // The residual is linear in the values: one step reaches the minimum,
    // and further steps stay there.
    assert!(losses[1] < 1e-2 * losses[0], "{losses:?}");
    assert!((losses[2] - losses[1]).abs() < 1e-12, "{losses:?}");
    // The fitted table is close to the truth at its grid points.
    for (g, vi) in grid.iter().zip(&v) {
        assert!((vi - truth(*g)).abs() < 0.02, "{g}: {vi} vs {}", truth(*g));
    }
}

#[test]
fn sizes_and_values_are_checked() {
    let param = Interpolator::parametric(grids(), Method::Linear).unwrap();
    assert!(matches!(
        param.eval_with_values(&[0.0; 3], &[0.0, 0.0]),
        Err(Error::Shape { .. })
    ));
    assert!(matches!(
        param.eval_with_values(&values(), &[0.0]),
        Err(Error::Shape { .. })
    ));
    let mut bad = values();
    bad[3] = f64::NAN;
    assert!(matches!(
        param.eval_with_values(&bad, &[0.0, 0.0]),
        Err(Error::Invalid(_))
    ));
}
