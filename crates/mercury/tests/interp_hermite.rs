//! Cubic Hermite (Catmull-Rom) interpolation on both lanes: Metis'
//! numeric-only `hermite_interp_1d_numeric` as reference, lane agreement,
//! C¹ continuity at grid points, and monotone data staying monotone.

#![allow(clippy::many_single_char_names, clippy::similar_names)] // Names as in the math.

use mercury::interp::{Extrapolation, Interpolator, Method};
use mercury::{Error, Function};

/// Metis' 1-D Catmull-Rom, transcribed as the reference.
fn metis_hermite(x: &[f64], y: &[f64], q: f64) -> f64 {
    let n = x.len();
    let q = q.clamp(x[0], x[n - 1]);
    let idx = x.partition_point(|&g| g <= q).clamp(1, n - 1) - 1;
    let slope = |i: usize| {
        if i == 0 {
            (y[1] - y[0]) / (x[1] - x[0])
        } else if i == n - 1 {
            (y[n - 1] - y[n - 2]) / (x[n - 1] - x[n - 2])
        } else {
            (y[i + 1] - y[i - 1]) / (x[i + 1] - x[i - 1])
        }
    };
    let h = x[idx + 1] - x[idx];
    let t = (q - x[idx]) / h;
    let (t2, t3) = (t * t, t * t * t);
    let h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
    let h10 = t3 - 2.0 * t2 + t;
    let h01 = -2.0 * t3 + 3.0 * t2;
    let h11 = t3 - t2;
    h00 * y[idx] + h10 * slope(idx) * h + h01 * y[idx + 1] + h11 * slope(idx + 1) * h
}

fn traced(table: &Interpolator) -> Function {
    Function::trace("h", &[("x", table.dims())], &["y"], |a| {
        vec![vec![table.eval(&a[0]).unwrap()]]
    })
    .unwrap()
}

fn probes(lo: f64, hi: f64, n: u32) -> Vec<f64> {
    (0..=n)
        .map(|i| lo + (hi - lo) * f64::from(i) / f64::from(n))
        .collect()
}

#[test]
fn matches_metis_and_both_lanes_agree() {
    let x = vec![0.0, 0.5, 1.2, 2.0, 2.4, 3.5];
    let y: Vec<f64> = x.iter().map(|v: &f64| (1.7 * v).sin() + 0.3 * v).collect();
    let table = Interpolator::new(vec![x.clone()], y.clone(), Method::Hermite).unwrap();
    let f = traced(&table);
    for q in probes(-0.5, 4.0, 181) {
        let native = table.eval(&[q]).unwrap();
        let reference = metis_hermite(&x, &y, q);
        assert!(
            (native - reference).abs() < 1e-14,
            "{q}: {native} vs {reference}"
        );
        let sym = f.eval(&[&[q]]).unwrap()[0][0];
        assert!((native - sym).abs() < 1e-14, "lanes at {q}");
    }
    // Interpolates the table, and 2 points give the straight line.
    for (xi, yi) in x.iter().zip(&y) {
        assert!((table.eval(&[*xi]).unwrap() - yi).abs() < 1e-15);
    }
    let line = Interpolator::new(vec![vec![1.0, 3.0]], vec![2.0, 6.0], Method::Hermite).unwrap();
    assert!((line.eval(&[2.5]).unwrap() - 5.0).abs() < 1e-15);
}

#[test]
fn tensor_product_matches_metis_dimension_by_dimension() {
    let gx = vec![0.0, 1.0, 2.5, 3.0];
    let gy = vec![-1.0, 0.0, 0.7, 1.5, 2.0];
    let f = |x: f64, y: f64| (x * y).cos() + x * x - y;
    let values: Vec<f64> = gy
        .iter()
        .flat_map(|&y| gx.iter().map(move |&x| f(x, y)))
        .collect();
    let table = Interpolator::new(vec![gx.clone(), gy.clone()], values, Method::Hermite).unwrap();
    let lane = traced(&table);
    for &qx in &probes(-0.2, 3.2, 11) {
        for &qy in &probes(-1.2, 2.2, 9) {
            // Metis: along x for every y line, then along y.
            let along_x: Vec<f64> = gy
                .iter()
                .map(|&y| {
                    let line: Vec<f64> = gx.iter().map(|&x| f(x, y)).collect();
                    metis_hermite(&gx, &line, qx)
                })
                .collect();
            let want = metis_hermite(&gy, &along_x, qy);
            let native = table.eval(&[qx, qy]).unwrap();
            assert!((native - want).abs() < 1e-13, "({qx}, {qy})");
            let sym = lane.eval(&[&[qx, qy]]).unwrap()[0][0];
            assert!((native - sym).abs() < 1e-13);
        }
    }
}

#[test]
fn first_derivative_is_continuous_at_grid_points() {
    let x = vec![0.0, 0.4, 1.0, 1.3, 2.0, 3.0];
    let y: Vec<f64> = x.iter().map(|v: &f64| v.exp().sin()).collect();
    let table = Interpolator::new(vec![x.clone()], y, Method::Hermite).unwrap();
    let f = traced(&table);
    let d = f.jacobian(0, 0).unwrap();
    let at = |q: f64, g: &Function| g.eval(&[&[q]]).unwrap()[0][0];
    let h = 1e-9;
    for &knot in &x[1..x.len() - 1] {
        for g in [&f, &d] {
            let jump = at(knot + h, g) - at(knot - h, g);
            assert!(jump.abs() < 1e-6, "jump {jump} at {knot}");
        }
    }
    let d_at_1 = at(1.0, &d);
    let slope = (x[3].exp().sin() - x[1].exp().sin()) / (x[3] - x[1]);
    assert!((d_at_1 - slope).abs() < 1e-12, "{d_at_1} vs {slope}");
}

#[test]
fn monotone_data_stays_monotone_and_in_range() {
    // Uniform grid, increasing data with consecutive secant ratios within
    // [1/5, 5]: Fritsch-Carlson's condition holds for Catmull-Rom slopes.
    let x: Vec<f64> = (0..8).map(f64::from).collect();
    let y = vec![0.0, 0.2, 1.0, 1.5, 3.0, 3.4, 5.0, 5.5];
    let table = Interpolator::new(vec![x], y, Method::Hermite).unwrap();
    let samples: Vec<f64> = probes(0.0, 7.0, 700)
        .iter()
        .map(|&q| table.eval(&[q]).unwrap())
        .collect();
    assert!(samples.windows(2).all(|w| w[1] >= w[0] - 1e-15));
    assert!(samples.iter().all(|&v| (0.0..=5.5).contains(&v)));
}

#[test]
fn unsupported_configurations_are_errors() {
    let table = Interpolator::new(
        vec![vec![0.0, 1.0, 2.0]],
        vec![0.0, 1.0, 0.0],
        Method::Hermite,
    )
    .unwrap();
    assert!(matches!(
        table.clone().with_extrapolation(Extrapolation::Linear),
        Err(Error::Invalid(_))
    ));
    let filled = table.with_extrapolation(Extrapolation::Fill(7.0)).unwrap();
    assert!((filled.eval(&[2.5]).unwrap() - 7.0).abs() < f64::EPSILON);
    assert!(filled.eval(&[f64::NAN]).unwrap().is_nan());
}
