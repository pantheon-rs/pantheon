//! Branch-free logic on `f64`: truth tables, the empty reductions, `select`
//! order and the sigmoid blend's limits. Mercury's tests check that the
//! traced lane agrees.

#![allow(clippy::float_cmp)] // Selections return one of their inputs exactly.

use atlas::{
    all, and, any, clamp, eq, ge, gt, if_else, le, lt, ne, not, or, select, sigmoid_blend,
};

/// Conditions that are true (nonzero, NaN included) and false (either zero).
const TRUE: [f64; 4] = [1.0, -2.5, f64::INFINITY, f64::NAN];
const FALSE: [f64; 2] = [0.0, -0.0];

#[test]
fn comparisons_return_one_or_zero() {
    let cases = [(1.0, 2.0), (2.0, 2.0), (3.0, 2.0)];
    let want = [
        // lt, le, gt, ge, eq, ne
        [1.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        [0.0, 1.0, 0.0, 1.0, 1.0, 0.0],
        [0.0, 0.0, 1.0, 1.0, 0.0, 1.0],
    ];
    for ((a, b), w) in cases.into_iter().zip(want) {
        let got = [lt(a, b), le(a, b), gt(a, b), ge(a, b), eq(a, b), ne(a, b)];
        assert_eq!(got, w, "{a} vs {b}");
    }
    // NaN is unordered and unequal to everything, itself included.
    let nan = f64::NAN;
    assert_eq!(
        [lt(nan, 1.0), le(nan, 1.0), gt(nan, 1.0), ge(nan, 1.0)],
        [0.0; 4]
    );
    assert_eq!([eq(nan, nan), ne(nan, nan)], [0.0, 1.0]);
}

#[test]
fn connectives_follow_truthiness() {
    for t in TRUE {
        for f in FALSE {
            assert_eq!(
                [and(t, t), and(t, f), and(f, t), and(f, f)],
                [1.0, 0.0, 0.0, 0.0]
            );
            assert_eq!(
                [or(t, t), or(t, f), or(f, t), or(f, f)],
                [1.0, 1.0, 1.0, 0.0]
            );
            assert_eq!([not(t), not(f)], [0.0, 1.0]);
            assert_eq!(if_else(t, 10.0, 20.0), 10.0);
            assert_eq!(if_else(f, 10.0, 20.0), 20.0);
        }
    }
}

#[test]
fn reductions_of_nothing_are_the_identities() {
    assert_eq!(all::<f64>(&[]), 1.0);
    assert_eq!(any::<f64>(&[]), 0.0);
    assert_eq!(all(&[1.0, f64::NAN, -3.0]), 1.0);
    assert_eq!(all(&[1.0, 0.0, 1.0]), 0.0);
    assert_eq!(any(&[0.0, -0.0, 4.0]), 1.0);
    assert_eq!(any(&[0.0, -0.0]), 0.0);
}

#[test]
fn select_takes_the_first_true_condition() {
    let pick = |c: [f64; 3]| select(c, [1.0, 2.0, 3.0], 9.0);
    assert_eq!(pick([0.0, 0.0, 0.0]), 9.0);
    assert_eq!(pick([0.0, 1.0, 1.0]), 2.0, "first true wins");
    assert_eq!(pick([1.0, 1.0, 1.0]), 1.0);
    assert_eq!(pick([0.0, 0.0, f64::NAN]), 3.0);
    assert_eq!(select::<f64, 0>([], [], 7.0), 7.0);
}

#[test]
fn clamp_limits_and_skips_nan() {
    assert_eq!(clamp(5.0, 0.0, 1.0), 1.0);
    assert_eq!(clamp(-5.0, 0.0, 1.0), 0.0);
    assert_eq!(clamp(0.25, 0.0, 1.0), 0.25);
    // NaN-skipping max and min: a NaN input lands on the lower bound.
    assert_eq!(clamp(f64::NAN, 0.0, 1.0), 0.0);
    assert_eq!(clamp(0.5, 1.0, 0.0), 0.0, "inverted bounds give upper");
}

#[test]
fn sigmoid_blend_steps_smoothly_between_its_levels() {
    let blend = |x: f64, sharpness: f64| sigmoid_blend(x, 1.0, -2.0, 4.0, sharpness);
    assert_eq!(blend(1.0, 10.0), 1.0, "midpoint at the switch");
    assert_eq!(blend(-1e3, 10.0), -2.0);
    assert_eq!(blend(1e3, 10.0), 4.0);
    // Monotone, and steeper with more sharpness.
    let xs = [0.0, 0.5, 0.9, 1.1, 1.5, 2.0];
    for pair in xs.windows(2) {
        assert!(blend(pair[0], 3.0) < blend(pair[1], 3.0));
    }
    assert!(blend(1.2, 30.0) > blend(1.2, 3.0));
    // Finite for any argument.
    assert!(blend(f64::MAX, f64::MAX).is_finite());
}
