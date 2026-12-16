//! Atlas's gridded tables traced through Mercury: native-vs-traced
//! agreement on, between and outside the grid and at NaN, Jacobians
//! against finite differences, and agreement with Mercury's own linear
//! `Interpolator`. Their `f64` behavior is tested in
//! `crates/atlas/tests/interpolation/table.rs`.

use mercury::Float;
use mercury::atlas::table::{Extrapolation, Table1, Table2, Table3};
use mercury::interp::{self, Interpolator, Method};
use mercury::testing::{Model, Options, Tolerance, assert_differentiable, assert_dual_mode};

const X1: [f64; 4] = [0.0, 1.1, 2.4, 3.9];
const X2: [f64; 3] = [-1.0, 0.5, 3.0];
const X3: [f64; 5] = [0.0, 0.2, 0.7, 1.5, 2.0];

/// A smooth, non-multilinear function to tabulate.
fn f(a: f64, b: f64, c: f64) -> f64 {
    Float::sin(a) * b + Float::exp(0.3 * c) - 0.5 * a * c
}

fn table1(mode: Extrapolation) -> Table1<4> {
    Table1::new(X1, X1.map(|a| f(a, 1.0, 0.0)))
        .unwrap()
        .with_extrapolation(mode)
}

fn table2(mode: Extrapolation) -> Table2<4, 3> {
    let v = core::array::from_fn(|i| core::array::from_fn(|k| f(X1[i], X2[k], 0.0)));
    Table2::new(X1, X2, v).unwrap().with_extrapolation(mode)
}

fn table3(mode: Extrapolation) -> Table3<4, 3, 5> {
    let v = core::array::from_fn(|i| {
        core::array::from_fn(|j| core::array::from_fn(|k| f(X1[i], X2[j], X3[k])))
    });
    Table3::new(X1, X2, X3, v).unwrap().with_extrapolation(mode)
}

/// The three tables evaluated at the first one, two and three coordinates.
struct Tables(Extrapolation);

impl Model for Tables {
    fn eval<T: Float>(&self, x: &[T]) -> Vec<T> {
        vec![
            table1(self.0).eval(x[0]),
            table2(self.0).eval(x[0], x[1]),
            table3(self.0).eval(x[0], x[1], x[2]),
        ]
    }
}

/// Mercury's linear interpolator over the same data (column-major).
fn mercury_table(dims: usize, mode: Extrapolation) -> Interpolator {
    let grids: Vec<Vec<f64>> = [X1.to_vec(), X2.to_vec(), X3.to_vec()]
        .into_iter()
        .take(dims)
        .collect();
    // Axes past `dims` are pinned to the value `f` is tabulated at there.
    let x2: &[f64] = if dims > 1 { &X2 } else { &[1.0] };
    let x3: &[f64] = if dims > 2 { &X3 } else { &[0.0] };
    let mut values = Vec::new();
    for &c in x3 {
        for &b in x2 {
            for &a in &X1 {
                values.push(f(a, b, c));
            }
        }
    }
    let extrapolation = match mode {
        Extrapolation::Clamp => interp::Extrapolation::Clamp,
        Extrapolation::Linear => interp::Extrapolation::Linear,
    };
    Interpolator::new(grids, values, Method::Linear)
        .unwrap()
        .with_extrapolation(extrapolation)
        .unwrap()
}

/// Deterministic points in `[lo, hi]³`.
fn points(count: usize, lo: f64, hi: f64, seed: u64) -> Vec<[f64; 3]> {
    let mut state = seed;
    let mut next = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let bits = u32::try_from(state >> 43).unwrap();
        lo + (hi - lo) * f64::from(bits) / f64::from(1_u32 << 21)
    };
    (0..count).map(|_| [next(), next(), next()]).collect()
}

/// Inside every cell and beyond every edge, but at least `margin` from any
/// grid line, where the derivative jumps.
fn smooth_points(margin: f64) -> Vec<[f64; 3]> {
    let near = |v: f64, grid: &[f64]| grid.iter().any(|g| (v - g).abs() < margin);
    points(400, -2.0, 5.0, 7)
        .into_iter()
        .filter(|p| !near(p[0], &X1) && !near(p[1], &X2) && !near(p[2], &X3))
        .collect()
}

fn refs(points: &[[f64; 3]]) -> Vec<&[f64]> {
    points.iter().map(<[f64; 3]>::as_slice).collect()
}

#[test]
fn native_and_traced_agree_on_between_and_outside_the_grid() {
    let mut probe = points(100, -2.0, 5.0, 3);
    // Every grid node, exactly.
    for &a in &X1 {
        for &b in &X2 {
            for &c in &X3 {
                probe.push([a, b, c]);
            }
        }
    }
    probe.push([f64::NAN, 0.0, 0.0]);
    probe.push([0.0, f64::NAN, 0.0]);
    probe.push([0.0, 0.0, f64::NAN]);
    for mode in [Extrapolation::Clamp, Extrapolation::Linear] {
        assert_dual_mode(&Tables(mode), &refs(&probe), &Options::default());
    }
}

#[test]
fn jacobians_match_finite_differences_away_from_grid_lines() {
    let probe = smooth_points(1e-3);
    assert!(probe.len() > 300);
    for mode in [Extrapolation::Clamp, Extrapolation::Linear] {
        assert_differentiable(&Tables(mode), &refs(&probe), &Options::default());
    }
}

#[test]
fn agrees_with_mercurys_linear_interpolator() {
    let options = Options {
        values: Tolerance {
            abs: 1e-14,
            rel: 1e-14,
        },
        ..Options::default()
    };
    for mode in [Extrapolation::Clamp, Extrapolation::Linear] {
        let tables = [
            mercury_table(1, mode),
            mercury_table(2, mode),
            mercury_table(3, mode),
        ];
        for p in points(300, -2.0, 5.0, 11) {
            let atlas = Tables(mode).eval(&p);
            for (d, (table, want)) in tables.iter().zip(atlas).enumerate() {
                let got = table.eval(&p[..=d]).unwrap();
                let tol = options.values.abs + options.values.rel * want.abs();
                assert!(
                    (got - want).abs() <= tol,
                    "{d}-D {mode:?} at {p:?}: {got} vs {want}"
                );
            }
        }
    }
}

// --- The symbolic cases of the C++ Vulcan's test_table_interpolator.cpp ---

struct Temperature;

impl Model for Temperature {
    fn eval<T: Float>(&self, x: &[T]) -> Vec<T> {
        let t = Table1::new([0.0, 5.0, 10.0], [288.0, 256.0, 223.0]).unwrap();
        vec![t.eval(x[0])]
    }
}

struct Ramp;

impl Model for Ramp {
    fn eval<T: Float>(&self, x: &[T]) -> Vec<T> {
        let t = Table1::new([0.0, 1.0, 2.0], [0.0, 10.0, 20.0]).unwrap();
        let s = Table2::new([0.0, 10.0], [0.0, 10.0], [[0.0, 10.0], [10.0, 20.0]]).unwrap();
        vec![t.eval(x[0]), s.eval(x[0], x[1])]
    }
}

#[test]
fn ported_symbolic_values_and_derivatives() {
    assert_dual_mode(&Temperature, &[&[2.5]], &Options::default());
    let temperature: Vec<f64> = Temperature.eval(&[2.5]);
    assert!((temperature[0] - 272.0).abs() < 1e-12);

    // dy/dx = 10 for the ramp; z = x + y has gradient (1, 1).
    let report = assert_differentiable(&Ramp, &[&[0.5, 5.0]], &Options::default());
    assert!(report.jacobian.max_abs_error < 1e-6);
    let ramp: Vec<f64> = Ramp.eval(&[0.5, 5.0]);
    assert!((ramp[0] - 5.0).abs() < 1e-14 && (ramp[1] - 5.5).abs() < 1e-14);
}
