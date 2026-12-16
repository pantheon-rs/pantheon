//! Gridded tables on `f64`: the gridded cases of the C++ Vulcan's
//! `tests/core/test_table_interpolator.cpp`, plus extrapolation, NaN,
//! validation and an independent reference on random grids. The traced
//! lane is checked in Mercury's `tests/interpolation/atlas_table.rs`.

#![allow(clippy::float_cmp)] // Exact values on the grid are the property under test.

use atlas::table::{Extrapolation, Table1, Table2, Table3, TableError};

/// A deterministic stream of numbers in `[0, 1)`.
fn uniform_stream(seed: u64) -> impl FnMut() -> f64 {
    let mut state = seed;
    move || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let bits = u32::try_from(state >> 43).unwrap();
        f64::from(bits) / f64::from(1_u32 << 21)
    }
}

/// A strictly increasing grid of `N` points with random gaps.
fn random_grid<const N: usize>(next: &mut impl FnMut() -> f64) -> [f64; N] {
    let mut g = [0.0; N];
    let mut x = next() * 2.0 - 1.0;
    for p in &mut g {
        *p = x;
        x += 0.1 + next();
    }
    g
}

/// Linear interpolation the textbook way: search for the cell, then lerp.
fn lerp_reference(grid: &[f64], values: &[f64], x: f64, extrapolation: Extrapolation) -> f64 {
    let n = grid.len();
    let x = match extrapolation {
        Extrapolation::Clamp => x.clamp(grid[0], grid[n - 1]),
        Extrapolation::Linear => x,
    };
    let j = (0..n - 1)
        .rev()
        .find(|&j| x >= grid[j])
        .unwrap_or(0)
        .min(n - 2);
    let t = (x - grid[j]) / (grid[j + 1] - grid[j]);
    values[j] + t * (values[j + 1] - values[j])
}

fn close(a: f64, b: f64, tol: f64) -> bool {
    (a - b).abs() <= tol * b.abs().max(1.0)
}

// --- Ported from test_table_interpolator.cpp ---

#[test]
fn linear_interpolation() {
    let table = Table1::new([0.0, 1.0, 2.0, 3.0, 4.0], [0.0, 1.0, 4.0, 9.0, 16.0]).unwrap();
    assert_eq!(table.eval(0.0), 0.0);
    assert_eq!(table.eval(2.0), 4.0);
    assert_eq!(table.eval(4.0), 16.0);
    assert!(close(table.eval(0.5), 0.5, 1e-15));
    assert!(close(table.eval(1.5), 2.5, 1e-15));
}

#[test]
fn bounds_clamping() {
    let table = Table1::new([0.0, 1.0, 2.0], [10.0, 20.0, 30.0]).unwrap();
    assert_eq!(table.extrapolation(), Extrapolation::Clamp);
    assert_eq!(table.eval(-1.0), 10.0);
    assert_eq!(table.eval(5.0), 30.0);
    assert_eq!(table.eval(f64::NEG_INFINITY), 10.0);
    assert_eq!(table.eval(f64::INFINITY), 30.0);
}

#[test]
fn batch_query() {
    let table = Table1::new([0.0, 1.0, 2.0], [0.0, 10.0, 20.0]).unwrap();
    for (x, want) in [(0.0, 0.0), (0.5, 5.0), (1.0, 10.0), (1.5, 15.0)] {
        assert!(close(table.eval(x), want, 1e-15), "{x}");
    }
}

#[test]
fn two_dimensional() {
    // z = x + y.
    let table = Table2::new([0.0, 1.0], [0.0, 1.0], [[0.0, 1.0], [1.0, 2.0]]).unwrap();
    assert_eq!(table.eval(0.0, 0.0), 0.0);
    assert_eq!(table.eval(1.0, 1.0), 2.0);
    assert!(close(table.eval(0.5, 0.5), 1.0, 1e-15));
    // The C++ symbolic case, z = x + y on [0, 10]², at (5, 5).
    let table = Table2::new([0.0, 10.0], [0.0, 10.0], [[0.0, 10.0], [10.0, 20.0]]).unwrap();
    assert!(close(table.eval(5.0, 5.0), 10.0, 1e-15));
}

#[test]
fn three_dimensional() {
    // v = x + y + z.
    let values = [[[0.0, 1.0], [1.0, 2.0]], [[1.0, 2.0], [2.0, 3.0]]];
    let table = Table3::new([0.0, 1.0], [0.0, 1.0], [0.0, 1.0], values).unwrap();
    assert_eq!(table.eval(1.0, 1.0, 1.0), 3.0);
    assert!(close(table.eval(0.5, 0.5, 0.5), 1.5, 1e-15));
}

// --- Beyond the C++ tests ---

#[test]
fn every_grid_point_returns_its_value_exactly() {
    let mut next = uniform_stream(1);
    let x: [f64; 7] = random_grid(&mut next);
    let y: [f64; 7] = core::array::from_fn(|_| next() * 10.0 - 5.0);
    for mode in [Extrapolation::Clamp, Extrapolation::Linear] {
        let table = Table1::new(x, y).unwrap().with_extrapolation(mode);
        for (xi, yi) in x.iter().zip(&y) {
            assert_eq!(table.eval(*xi), *yi);
        }
    }
}

#[test]
fn one_dimensional_matches_a_searched_lerp() {
    let mut next = uniform_stream(2);
    for _ in 0..20 {
        let x: [f64; 6] = random_grid(&mut next);
        let y: [f64; 6] = core::array::from_fn(|_| next() * 4.0 - 2.0);
        for mode in [Extrapolation::Clamp, Extrapolation::Linear] {
            let table = Table1::new(x, y).unwrap().with_extrapolation(mode);
            for _ in 0..50 {
                // Queries over the grid and a margin on each side.
                let q = x[0] - 1.0 + (x[5] - x[0] + 2.0) * next();
                let want = lerp_reference(&x, &y, q, mode);
                assert!(close(table.eval(q), want, 1e-13), "{mode:?} at {q}");
            }
        }
    }
}

#[test]
fn linear_extrapolation_continues_the_end_segments() {
    let table = Table1::new([0.0, 1.0, 3.0], [1.0, 3.0, 4.0])
        .unwrap()
        .with_extrapolation(Extrapolation::Linear);
    assert!(close(table.eval(-2.0), -3.0, 1e-15)); // slope 2
    assert!(close(table.eval(5.0), 5.0, 1e-15)); // slope 1/2
    // Two points: one line everywhere.
    let line = Table1::new([1.0, 2.0], [0.0, 3.0])
        .unwrap()
        .with_extrapolation(Extrapolation::Linear);
    for x in [-10.0, 0.0, 1.5, 7.0] {
        assert!(close(line.eval(x), 3.0 * (x - 1.0), 1e-14), "{x}");
    }
}

#[test]
fn multilinear_data_is_reproduced_everywhere_with_linear_extrapolation() {
    // f is linear in each coordinate separately, so multilinear
    // interpolation and its extrapolation reproduce it exactly.
    let f = |a: f64, b: f64, c: f64| 1.0 + 2.0 * a - b + 0.5 * c + 0.25 * a * b - a * b * c;
    let mut next = uniform_stream(3);
    let x1: [f64; 4] = random_grid(&mut next);
    let x2: [f64; 3] = random_grid(&mut next);
    let x3: [f64; 5] = random_grid(&mut next);
    let v2: [[f64; 3]; 4] =
        core::array::from_fn(|i| core::array::from_fn(|k| f(x1[i], x2[k], 0.0)));
    let v3: [[[f64; 5]; 3]; 4] = core::array::from_fn(|i| {
        core::array::from_fn(|j| core::array::from_fn(|k| f(x1[i], x2[j], x3[k])))
    });
    let t2 = Table2::new(x1, x2, v2)
        .unwrap()
        .with_extrapolation(Extrapolation::Linear);
    let t3 = Table3::new(x1, x2, x3, v3)
        .unwrap()
        .with_extrapolation(Extrapolation::Linear);
    for _ in 0..200 {
        let a = next() * 12.0 - 4.0;
        let b = next() * 10.0 - 4.0;
        let c = next() * 14.0 - 4.0;
        assert!(close(t2.eval(a, b), f(a, b, 0.0), 1e-11), "({a}, {b})");
        assert!(
            close(t3.eval(a, b, c), f(a, b, c), 1e-11),
            "({a}, {b}, {c})"
        );
    }
}

#[test]
fn bilinear_matches_lerps_along_each_axis() {
    let mut next = uniform_stream(4);
    let x1: [f64; 5] = random_grid(&mut next);
    let x2: [f64; 4] = random_grid(&mut next);
    let v: [[f64; 4]; 5] = core::array::from_fn(|_| core::array::from_fn(|_| next() * 2.0 - 1.0));
    let table = Table2::new(x1, x2, v).unwrap();
    for _ in 0..200 {
        let a = x1[0] - 0.5 + (x1[4] - x1[0] + 1.0) * next();
        let b = x2[0] - 0.5 + (x2[3] - x2[0] + 1.0) * next();
        // Along axis 2 for every row, then along axis 1.
        let column: Vec<f64> = v
            .iter()
            .map(|row| lerp_reference(&x2, row, b, Extrapolation::Clamp))
            .collect();
        let want = lerp_reference(&x1, &column, a, Extrapolation::Clamp);
        assert!(close(table.eval(a, b), want, 1e-13), "({a}, {b})");
    }
}

#[test]
fn a_nan_coordinate_gives_nan_in_every_mode() {
    let t1 = Table1::new([0.0, 1.0], [2.0, 3.0]).unwrap();
    let t2 = Table2::new([0.0, 1.0], [0.0, 1.0], [[0.0, 1.0], [1.0, 2.0]]).unwrap();
    let t3 = Table3::new([0.0, 1.0], [0.0, 1.0], [0.0, 1.0], [[[0.0; 2]; 2]; 2]).unwrap();
    for mode in [Extrapolation::Clamp, Extrapolation::Linear] {
        assert!(t1.with_extrapolation(mode).eval(f64::NAN).is_nan());
        let t2 = t2.with_extrapolation(mode);
        assert!(t2.eval(f64::NAN, 0.5).is_nan());
        assert!(t2.eval(0.5, f64::NAN).is_nan());
        let t3 = t3.with_extrapolation(mode);
        assert!(t3.eval(0.5, 0.5, f64::NAN).is_nan());
        assert!(t3.eval(f64::NAN, 0.5, 0.5).is_nan());
    }
}

#[test]
fn an_infinite_coordinate_is_held_when_clamping_and_nan_when_extrapolating() {
    let t = Table2::new([0.0, 1.0], [0.0, 1.0], [[0.0, 1.0], [1.0, 2.0]]).unwrap();
    assert_eq!(t.eval(f64::INFINITY, 0.0), 1.0);
    assert_eq!(t.eval(0.0, f64::NEG_INFINITY), 0.0);
    let t = t.with_extrapolation(Extrapolation::Linear);
    assert!(t.eval(f64::INFINITY, 0.0).is_nan());
    assert!(t.eval(0.0, f64::NEG_INFINITY).is_nan());
}

#[test]
fn accessors_return_what_was_built() {
    let t = Table3::new([0.0, 1.0], [2.0, 3.0], [4.0, 5.0], [[[1.0; 2]; 2]; 2]).unwrap();
    assert_eq!(
        (t.grid1(), t.grid2(), t.grid3()),
        (&[0.0, 1.0], &[2.0, 3.0], &[4.0, 5.0])
    );
    assert_eq!(t.values(), &[[[1.0; 2]; 2]; 2]);
    let t = Table2::new([0.0, 1.0], [2.0, 3.0], [[1.0, 2.0], [3.0, 4.0]]).unwrap();
    assert_eq!((t.grid1(), t.grid2()), (&[0.0, 1.0], &[2.0, 3.0]));
    assert_eq!(t.values(), &[[1.0, 2.0], [3.0, 4.0]]);
    assert_eq!(t.extrapolation(), Extrapolation::Clamp);
    let t = Table1::new([0.0, 1.0], [5.0, 6.0]).unwrap();
    assert_eq!((t.grid(), t.values()), (&[0.0, 1.0], &[5.0, 6.0]));
    assert_eq!(
        t.with_extrapolation(Extrapolation::Linear).extrapolation(),
        Extrapolation::Linear
    );
}

#[test]
fn bad_tables_are_rejected_with_where() {
    assert_eq!(
        Table1::new([1.0], [1.0]),
        Err(TableError::TooFewPoints { axis: 0, got: 1 })
    );
    assert_eq!(
        Table1::new([0.0, f64::NAN, 2.0], [0.0; 3]),
        Err(TableError::NonFiniteGrid { axis: 0, index: 1 })
    );
    assert_eq!(
        Table1::new([0.0, 1.0, 1.0], [0.0; 3]),
        Err(TableError::NotIncreasing { axis: 0, index: 2 })
    );
    assert_eq!(
        Table1::new([-1e308, 1e308], [0.0, 1.0]),
        Err(TableError::SpanOverflow { axis: 0, index: 1 })
    );
    assert_eq!(
        Table2::new([0.0, 1.0], [-1.0, 0.0, f64::MAX], [[0.0; 3]; 2]).map(|t| t.eval(0.5, 0.5)),
        Ok(0.0)
    );
    assert_eq!(
        Table1::new([0.0, 1.0, 2.0], [0.0, f64::INFINITY, 0.0]),
        Err(TableError::NonFiniteValue { index: 1 })
    );
    assert_eq!(
        Table2::new([0.0, 1.0], [1.0, 0.0], [[0.0; 2]; 2]),
        Err(TableError::NotIncreasing { axis: 1, index: 1 })
    );
    assert_eq!(
        Table2::new(
            [0.0, 1.0],
            [0.0, 1.0, 2.0],
            [[0.0; 3], [0.0, 0.0, f64::NAN]]
        ),
        Err(TableError::NonFiniteValue { index: 5 })
    );
    let mut v = [[[0.0; 2]; 3]; 2];
    v[1][2][0] = f64::NAN;
    assert_eq!(
        Table3::new([0.0, 1.0], [0.0, 1.0, 2.0], [0.0, 1.0], v),
        Err(TableError::NonFiniteValue { index: 10 })
    );
    assert_eq!(
        Table3::new([0.0, 1.0], [0.0, 1.0], [0.0], [[[0.0; 1]; 2]; 2]),
        Err(TableError::TooFewPoints { axis: 2, got: 1 })
    );
}

#[test]
fn errors_say_what_is_wrong() {
    let cases = [
        (
            TableError::TooFewPoints { axis: 1, got: 1 },
            "axis 1 needs at least 2 grid points, got 1",
        ),
        (
            TableError::NonFiniteGrid { axis: 0, index: 3 },
            "axis 0: grid point 3 is not finite",
        ),
        (
            TableError::NotIncreasing { axis: 2, index: 1 },
            "axis 2: grid point 1 is not greater than the one before it",
        ),
        (
            TableError::SpanOverflow { axis: 1, index: 2 },
            "axis 1: grid points 1 and 2 are too far apart to subtract",
        ),
        (
            TableError::NonFiniteValue { index: 7 },
            "table value 7 (row-major) is not finite",
        ),
    ];
    for (error, text) in cases {
        assert_eq!(error.to_string(), text);
    }
}
