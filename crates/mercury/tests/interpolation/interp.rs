//! Gridded interpolation: ports of Metis `tests/math/test_interpolate.cpp`
//! and `test_interpolate_diff.cpp` for linear and nearest lookups, plus
//! native-vs-traced agreement inside, on and outside the grid.

#![allow(clippy::float_cmp)] // Exact table values and bit-for-bit lanes are the property under test.

use mercury::interp::{Extrapolation, Interpolator, Method, interpn};
use mercury::testing::{Model, Options, assert_differentiable, assert_dual_mode};
use mercury::{Error, Function, Scalar};

/// Evaluates a table at one point, for the test harness.
struct Lookup(Interpolator);

impl Model for Lookup {
    fn eval<T: Scalar>(&self, x: &[T]) -> Vec<T> {
        vec![self.0.eval(x).unwrap()]
    }
}

fn table(grids: Vec<Vec<f64>>, f: impl Fn(&[f64]) -> f64, method: Method) -> Interpolator {
    let mut values = Vec::new();
    let mut index = vec![0; grids.len()];
    loop {
        let x: Vec<f64> = index.iter().zip(&grids).map(|(&i, g)| g[i]).collect();
        values.push(f(&x));
        // Column-major: the first index varies fastest.
        let mut d = 0;
        loop {
            if d == grids.len() {
                return Interpolator::new(grids, values, method).unwrap();
            }
            index[d] += 1;
            if index[d] < grids[d].len() {
                break;
            }
            index[d] = 0;
            d += 1;
        }
    }
}

/// Deterministic points uniform in `[lo, hi]` per coordinate.
fn points(dims: usize, count: usize, lo: f64, hi: f64, seed: u64) -> Vec<Vec<f64>> {
    let mut state = seed;
    let mut next = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        // 53 random bits to [0, 1).
        let bits = u32::try_from(state >> 43).unwrap();
        f64::from(bits) / f64::from(1_u32 << 21)
    };
    (0..count)
        .map(|_| (0..dims).map(|_| lo + (hi - lo) * next()).collect())
        .collect()
}

fn refs(points: &[Vec<f64>]) -> Vec<&[f64]> {
    points.iter().map(Vec::as_slice).collect()
}

/// A multilinear function: linear interpolation reproduces it exactly, and
/// linear extrapolation continues it exactly.
fn multilinear(x: &[f64]) -> f64 {
    let sum: f64 = x
        .iter()
        .enumerate()
        .map(|(d, v)| v * (1.0 + 0.5 * f64::from(u8::try_from(d).unwrap())))
        .sum();
    sum + 0.25 * x.iter().take(2).product::<f64>() - 3.0
}

fn nonuniform(n: usize) -> Vec<f64> {
    (0..n)
        .map(|i| {
            let i = f64::from(u8::try_from(i).unwrap());
            i + 0.1 * i * i
        })
        .collect()
}

// ---- Metis ports ---------------------------------------------------------

#[test]
fn linear_1d_with_clamping() {
    let t = Interpolator::new(
        vec![vec![0.0, 1.0, 2.0]],
        vec![0.0, 10.0, 0.0],
        Method::Linear,
    )
    .unwrap();
    for (x, y) in [(0.5, 5.0), (1.5, 5.0), (2.0, 0.0), (-1.0, 0.0), (3.0, 0.0)] {
        assert_eq!(t.eval(&[x]).unwrap(), y, "x = {x}");
    }
    let f = Function::trace("lookup", &[("x", 1)], &["y"], |x| {
        vec![vec![t.eval(&x[0]).unwrap()]]
    })
    .unwrap();
    for (x, y) in [(0.5, 5.0), (1.5, 5.0), (2.0, 0.0)] {
        assert_eq!(f.eval(&[&[x]]).unwrap()[0][0], y);
    }
}

#[test]
fn nearest_1d() {
    let t = Interpolator::new(
        vec![vec![0.0, 1.0, 2.0]],
        vec![0.0, 10.0, 20.0],
        Method::Nearest,
    )
    .unwrap();
    for (x, y) in [
        (0.4, 0.0),
        (0.6, 10.0),
        (1.4, 10.0),
        (1.6, 20.0),
        (0.5, 10.0),
        (9.0, 20.0),
    ] {
        assert_eq!(t.eval(&[x]).unwrap(), y, "x = {x}");
    }
}

#[test]
fn values_are_column_major() {
    // f = x + 10 y on x = [0, 1, 2], y = [0, 1].
    let t = Interpolator::new(
        vec![vec![0.0, 1.0, 2.0], vec![0.0, 1.0]],
        vec![0.0, 1.0, 2.0, 10.0, 11.0, 12.0],
        Method::Linear,
    )
    .unwrap();
    assert!((t.eval(&[0.5, 0.5]).unwrap() - 5.5).abs() < 1e-14);
    assert!((t.eval(&[2.0, 0.0]).unwrap() - 2.0).abs() < 1e-14);
    assert!((t.eval(&[0.0, 1.0]).unwrap() - 10.0).abs() < 1e-14);
}

#[test]
fn linear_reproduces_multilinear_data_in_one_to_seven_dimensions() {
    // Metis Numeric3D..Numeric7D, NonUniformGrid2D/3D, BatchQuery100Points3D.
    for dims in 1..=7 {
        let n = if dims > 4 { 3 } else { 4 };
        let grids = vec![nonuniform(n); dims];
        let hi = grids[0][n - 1];
        let t = table(grids, multilinear, Method::Linear);
        for p in points(dims, 100, 0.0, hi, 7) {
            let err = (t.eval(&p).unwrap() - multilinear(&p)).abs();
            assert!(err < 1e-12, "{dims}-D at {p:?}: error {err}");
        }
    }
}

#[test]
fn grid_points_edges_and_corners_return_table_values() {
    // Metis QueryAtGridPoints2D, QueryAtEdges2D, QueryAtCorners2D.
    let grids = vec![vec![0.0, 1.0, 3.0], vec![-1.0, 0.0, 2.0, 5.0]];
    let f = |x: &[f64]| x[0] * x[0] - 2.0 * x[1] + x[0] * x[1];
    for method in [Method::Linear, Method::Nearest] {
        let t = table(grids.clone(), f, method);
        for &x in &grids[0] {
            for &y in &grids[1] {
                assert!((t.eval(&[x, y]).unwrap() - f(&[x, y])).abs() < 1e-14);
            }
        }
    }
}

#[test]
fn linear_extrapolation_continues_the_boundary_cells() {
    // Metis LinearExtrap1D_*: slope of the end segment.
    let t = Interpolator::new(
        vec![vec![0.0, 1.0, 3.0]],
        vec![1.0, 3.0, 4.0],
        Method::Linear,
    )
    .unwrap()
    .with_extrapolation(Extrapolation::Linear)
    .unwrap();
    assert!((t.eval(&[-1.0]).unwrap() + 1.0).abs() < 1e-14);
    assert!((t.eval(&[5.0]).unwrap() - 5.0).abs() < 1e-14);

    // Metis LinearExtrap2D_*, which allowed 0.1 and 0.2 for its finite-
    // difference slopes; continuing the boundary cell is exact here.
    let z = table(
        vec![vec![0.0, 1.0, 2.0]; 2],
        |x| x[0] + x[1],
        Method::Linear,
    )
    .with_extrapolation(Extrapolation::Linear)
    .unwrap();
    assert!((z.eval(&[3.0, 1.0]).unwrap() - 4.0).abs() < 1e-14);
    assert!((z.eval(&[1.0, 3.0]).unwrap() - 4.0).abs() < 1e-14);
    assert!((z.eval(&[3.0, 3.0]).unwrap() - 6.0).abs() < 1e-14);
    assert!((z.eval(&[-2.0, -1.0]).unwrap() + 3.0).abs() < 1e-14);

    // N-D, including the x0·x1 term Metis's per-dimension slopes miss.
    for dims in 1..=4 {
        let grids = vec![nonuniform(4); dims];
        let t = table(grids, multilinear, Method::Linear)
            .with_extrapolation(Extrapolation::Linear)
            .unwrap();
        for p in points(dims, 50, -5.0, 10.0, 11) {
            let err = (t.eval(&p).unwrap() - multilinear(&p)).abs();
            assert!(err < 1e-11, "{dims}-D at {p:?}: error {err}");
        }
    }
}

#[test]
fn fill_value_and_output_bounds() {
    // Metis FillValueAllDirections2D and LinearExtrap*_WithBounds.
    let grids = vec![vec![0.0, 1.0, 2.0]; 2];
    let filled = table(grids.clone(), |x| x[0] + x[1], Method::Linear)
        .with_extrapolation(Extrapolation::Fill(-99.0))
        .unwrap()
        .with_output_bounds(Some(0.5), Some(3.0))
        .unwrap();
    for p in [[-0.1, 1.0], [2.1, 1.0], [1.0, -0.1], [1.0, 2.1], [3.0, 3.0]] {
        assert_eq!(filled.eval(&p).unwrap(), -99.0, "{p:?}");
    }
    assert_eq!(filled.eval(&[0.0, 0.0]).unwrap(), 0.5);
    assert_eq!(filled.eval(&[2.0, 2.0]).unwrap(), 3.0);
    assert_eq!(filled.eval(&[1.0, 0.5]).unwrap(), 1.5);

    let bounded = table(grids, |x| x[0] + x[1], Method::Linear)
        .with_extrapolation(Extrapolation::Linear)
        .unwrap()
        .with_output_bounds(Some(-1.0), None)
        .unwrap();
    assert_eq!(bounded.eval(&[-5.0, -5.0]).unwrap(), -1.0);
    assert_eq!(bounded.eval(&[5.0, 5.0]).unwrap(), 10.0);
}

#[test]
fn nearest_is_nearest_in_every_dimension() {
    // Metis computed linear for N-D nearest. Each value encodes its index.
    let grids = vec![vec![0.0, 1.0, 4.0], vec![0.0, 2.0], vec![-1.0, 0.0, 1.0]];
    let t = table(
        grids.clone(),
        |x| {
            let index = |g: &[f64], v: f64| g.iter().position(|&p| p == v).unwrap();
            let i = index(&grids[0], x[0]);
            let j = index(&grids[1], x[1]);
            let k = index(&grids[2], x[2]);
            f64::from(u8::try_from(100 * i + 10 * j + k).unwrap())
        },
        Method::Nearest,
    );
    assert_eq!(t.eval(&[2.4, 0.9, 0.6]).unwrap(), 102.0);
    assert_eq!(t.eval(&[2.6, 1.1, -0.6]).unwrap(), 210.0);
    assert_eq!(t.eval(&[0.49, 1.0, -0.5]).unwrap(), 11.0); // ties go up
    assert_eq!(t.eval(&[-7.0, 9.0, 9.0]).unwrap(), 12.0); // clamped
}

#[test]
fn interpn_evaluates_every_point() {
    let grids = vec![vec![0.0, 1.0], vec![0.0, 1.0]];
    let values = vec![0.0, 1.0, 1.0, 2.0];
    let out = interpn(
        grids.clone(),
        values.clone(),
        &[&[0.5, 0.5][..], &[0.25, 0.75], &[2.0, 0.0]],
        Method::Linear,
        Extrapolation::Fill(f64::NAN),
    )
    .unwrap();
    assert_eq!(out[..2], [1.0, 1.0]);
    assert!(out[2].is_nan());
    assert!(matches!(
        interpn(
            grids,
            values,
            &[&[0.5, 0.5][..], &[0.5]],
            Method::Linear,
            Extrapolation::Clamp
        ),
        Err(Error::Shape { .. })
    ));
}

// ---- Native against traced -----------------------------------------------

/// Every method and extrapolation mode, 1-3 dimensions, non-uniform grids.
fn configurations() -> Vec<(usize, Interpolator)> {
    let f = |x: &[f64]| x.iter().map(|v| (0.7 * v).sin() * 3.0).sum::<f64>() + x[0] * 0.2;
    let mut out = Vec::new();
    for dims in 1..=3 {
        let grids = vec![nonuniform(5); dims];
        for (method, extrapolation) in [
            (Method::Linear, Extrapolation::Clamp),
            (Method::Linear, Extrapolation::Linear),
            (Method::Linear, Extrapolation::Fill(-7.5)),
            (Method::Nearest, Extrapolation::Clamp),
            (Method::Nearest, Extrapolation::Fill(f64::NAN)),
        ] {
            let t = table(grids.clone(), f, method)
                .with_extrapolation(extrapolation)
                .unwrap();
            out.push((dims, t.clone()));
            out.push((dims, t.with_output_bounds(Some(-2.0), Some(4.0)).unwrap()));
        }
    }
    out
}

#[test]
fn native_and_traced_agree_inside_on_and_outside_the_grid() {
    let grid = nonuniform(5);
    for (dims, t) in configurations() {
        let mut probe = points(dims, 40, -2.0, 8.0, 3);
        // Grid points, midpoints and the exact grid ends in every coordinate.
        for &g in grid.iter().chain(&[0.55, 2.0, 7.6]) {
            probe.push(vec![g; dims]);
        }
        probe.push(vec![f64::INFINITY; dims]);
        probe.push(vec![f64::NEG_INFINITY; dims]);
        probe.push(vec![f64::NAN; dims]);
        let agreement = assert_dual_mode(&Lookup(t), &refs(&probe), &Options::default());
        assert_eq!(agreement.max_abs_error, 0.0, "{dims}-D");
    }
}

#[test]
fn jacobians_match_finite_differences_away_from_grid_lines() {
    for (dims, t) in configurations() {
        if t.method() == Method::Nearest {
            continue;
        }
        // Away from grid lines (0, 1.1, 2.4, 3.9, 5.6), bounds and the
        // range ends, where the derivative jumps.
        let probe: Vec<Vec<f64>> = [-1.0, 0.4, 1.7, 3.1, 4.4, 6.5]
            .iter()
            .map(|&v| {
                (0..dims)
                    .map(|d| v + 0.05 * f64::from(u8::try_from(d).unwrap()))
                    .collect::<Vec<f64>>()
            })
            .filter(|p| {
                let y = t.eval(p).unwrap();
                (y + 2.0).abs() > 1e-3 && (y - 4.0).abs() > 1e-3
            })
            .collect();
        assert_differentiable(&Lookup(t), &refs(&probe), &Options::default());
    }
}

// ---- Errors --------------------------------------------------------------

#[test]
fn invalid_tables_and_queries_are_errors() {
    let invalid = |r: Result<Interpolator, Error>| matches!(r, Err(Error::Invalid(_)));
    assert!(invalid(Interpolator::new(vec![], vec![], Method::Linear)));
    assert!(invalid(Interpolator::new(
        vec![vec![0.0]],
        vec![1.0],
        Method::Linear
    )));
    assert!(invalid(Interpolator::new(
        vec![vec![0.0, 2.0, 1.0]],
        vec![0.0; 3],
        Method::Linear
    )));
    assert!(invalid(Interpolator::new(
        vec![vec![0.0, 1.0, 1.0]],
        vec![0.0; 3],
        Method::Linear
    )));
    assert!(invalid(Interpolator::new(
        vec![vec![0.0, f64::INFINITY]],
        vec![0.0; 2],
        Method::Linear
    )));
    assert!(invalid(Interpolator::new(
        vec![vec![0.0, 1.0]],
        vec![0.0, f64::NAN],
        Method::Linear
    )));
    assert!(matches!(
        Interpolator::new(vec![vec![0.0, 1.0]; 2], vec![0.0; 3], Method::Linear),
        Err(Error::Shape {
            expected: 4,
            got: 3,
            ..
        })
    ));

    let t = Interpolator::new(vec![vec![0.0, 1.0]], vec![0.0, 1.0], Method::Nearest).unwrap();
    assert!(invalid(t.clone().with_extrapolation(Extrapolation::Linear)));
    assert!(invalid(t.clone().with_output_bounds(Some(1.0), Some(0.0))));
    assert!(invalid(t.clone().with_output_bounds(Some(f64::NAN), None)));
    assert!(matches!(t.eval(&[0.5, 0.5]), Err(Error::Shape { .. })));
}
