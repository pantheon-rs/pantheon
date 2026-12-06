//! Logic: reductions, element-wise and multi-way selection, and the smooth
//! sigmoid blend, native against traced and with derivatives where smooth.

#![allow(clippy::float_cmp)] // Selections return one of their inputs exactly.

use mercury::testing::{Options, Tolerance, assert_differentiable, assert_dual_mode};
use mercury::{Error, Scalar, model};

fn exact() -> Options {
    Options {
        values: Tolerance { abs: 0.0, rel: 0.0 },
        ..Options::default()
    }
}

/// Truth tables over three conditions with nonzero, zero, negative and NaN
/// entries: anything nonzero, NaN included, is true.
const CONDITIONS: [&[f64]; 8] = [
    &[1.0, 1.0, 1.0],
    &[2.0, -3.0, 0.5],
    &[1.0, 0.0, 1.0],
    &[0.0, 0.0, 0.0],
    &[0.0, -0.0, 4.0],
    &[f64::NAN, 1.0, 1.0],
    &[f64::NAN, 0.0, 0.0],
    &[-0.0, 0.0, 0.0],
];

#[test]
fn all_and_any_follow_truthiness() {
    let m = model!(|x| vec![mercury::all(x), mercury::any(x)]);
    assert_dual_mode(&m, &CONDITIONS, &exact());
    let want = [
        [1.0, 1.0],
        [1.0, 1.0],
        [0.0, 1.0],
        [0.0, 0.0],
        [0.0, 1.0],
        [1.0, 1.0],
        [0.0, 1.0],
        [0.0, 0.0],
    ];
    for (x, w) in CONDITIONS.iter().zip(want) {
        assert_eq!([mercury::all(x), mercury::any(x)], w, "at {x:?}");
    }
}

#[test]
fn all_and_any_of_nothing_are_the_identities() {
    assert_eq!(mercury::all::<f64>(&[]), 1.0);
    assert_eq!(mercury::any::<f64>(&[]), 0.0);
    let m = model!(|_x| vec![mercury::all::<T>(&[]), mercury::any::<T>(&[])]);
    assert_dual_mode(&m, &[&[0.0]], &exact());
}

#[test]
fn minimum_and_maximum_reduce_and_skip_nan() {
    let m = model!(|x| vec![mercury::minimum(x).unwrap(), mercury::maximum(x).unwrap()]);
    let points: [&[f64]; 6] = [
        &[3.0, -1.0, 2.0],
        &[-0.5, -0.5, 7.0],
        &[f64::NAN, 2.0, -4.0],
        &[f64::NAN, f64::NAN, f64::NAN],
        &[f64::NEG_INFINITY, 0.0, f64::INFINITY],
        &[5.0, 5.0, 5.0],
    ];
    assert_dual_mode(&m, &points, &exact());
    assert_eq!(mercury::minimum(&[3.0, -1.0, 2.0]), Ok(-1.0));
    assert_eq!(mercury::maximum(&[f64::NAN, 2.0, -4.0]), Ok(2.0));
    // Away from ties the reductions are smooth: the gradient picks one input.
    assert_differentiable(
        &m,
        &[&[3.0, -1.0, 2.0], &[0.2, 0.7, -0.9]],
        &Options::default(),
    );
}

#[test]
fn minimum_and_maximum_of_nothing_are_errors() {
    assert!(matches!(
        mercury::minimum::<f64>(&[]),
        Err(Error::Invalid(_))
    ));
    assert!(matches!(
        mercury::maximum::<f64>(&[]),
        Err(Error::Invalid(_))
    ));
}

#[test]
fn if_else_each_selects_per_element() {
    let m = model!(|x| mercury::if_else_each(&x[0..3], &x[3..6], &x[6..9]).unwrap());
    let points: [&[f64]; 3] = [
        &[1.0, 0.0, f64::NAN, 1.0, 2.0, 3.0, -1.0, -2.0, -3.0],
        &[0.0, 0.0, 0.0, 1.0, 2.0, 3.0, -1.0, -2.0, -3.0],
        &[
            -2.0,
            1.0,
            0.0,
            0.5,
            f64::INFINITY,
            3.0,
            -1.0,
            -2.0,
            f64::NAN,
        ],
    ];
    assert_dual_mode(&m, &points, &exact());
    assert_eq!(
        mercury::if_else_each(&[1.0, 0.0, f64::NAN], &[1.0, 2.0, 3.0], &[-1.0, -2.0, -3.0]),
        Ok(vec![1.0, -2.0, 3.0])
    );
    assert_differentiable(
        &m,
        &[
            points[1],
            &[1.0, 0.0, -2.0, 1.0, 2.0, 3.0, -1.0, -2.0, -3.0],
        ],
        &Options::default(),
    );
}

#[test]
fn if_else_each_rejects_mismatched_lengths() {
    let err = mercury::if_else_each(&[1.0, 0.0], &[1.0], &[2.0, 3.0]).unwrap_err();
    assert!(
        matches!(
            err,
            Error::Shape {
                expected: 2,
                got: 1,
                ..
            }
        ),
        "{err}"
    );
    let err = mercury::if_else_each(&[1.0], &[1.0], &[2.0, 3.0]).unwrap_err();
    assert!(
        matches!(
            err,
            Error::Shape {
                expected: 1,
                got: 2,
                ..
            }
        ),
        "{err}"
    );
}

/// Metis `test_select`: first true condition wins, default otherwise.
fn regime<T: Scalar>(x: T) -> T {
    mercury::select(
        &[
            mercury::lt(x, T::from(10.0)),
            mercury::lt(x, T::from(20.0)),
            mercury::lt(x, T::from(30.0)),
        ],
        &[x * 0.1, x * 0.2, x * 0.3],
        x * 0.4,
    )
    .unwrap()
}

#[test]
fn select_takes_the_first_true_condition() {
    let m = model!(|x| vec![regime(x[0])]);
    let points: [&[f64]; 7] = [
        &[5.0],
        &[10.0],
        &[15.0],
        &[25.0],
        &[30.0],
        &[100.0],
        &[f64::NAN],
    ];
    assert_dual_mode(&m, &points, &exact());
    let want = [0.5, 2.0, 3.0, 7.5, 12.0, 40.0];
    for (x, w) in points.iter().zip(want) {
        assert!((regime(x[0]) - w).abs() < 1e-12, "at {x:?}");
    }
    // Equivalent to nested if_else.
    let nested = |x: f64| {
        mercury::if_else(
            mercury::lt(x, 10.0),
            x * 0.1,
            mercury::if_else(
                mercury::lt(x, 20.0),
                x * 0.2,
                mercury::if_else(mercury::lt(x, 30.0), x * 0.3, x * 0.4),
            ),
        )
    };
    for x in [5.0, 15.0, 25.0, 35.0] {
        assert_eq!(regime(x), nested(x));
    }
    assert_differentiable(
        &m,
        &[&[5.0], &[15.0], &[25.0], &[35.0]],
        &Options::default(),
    );
    assert_eq!(mercury::select::<f64>(&[], &[], 7.0), Ok(7.0));
}

#[test]
fn select_rejects_mismatched_lengths() {
    let err = mercury::select(&[1.0, 0.0], &[1.0], 0.0).unwrap_err();
    assert!(
        matches!(
            err,
            Error::Shape {
                expected: 2,
                got: 1,
                ..
            }
        ),
        "{err}"
    );
}

#[test]
fn sigmoid_blend_values_and_derivatives() {
    let m = model!(|x| vec![mercury::sigmoid_blend(x[0], x[1], x[2], x[3], x[4])]);
    let points: [&[f64]; 6] = [
        &[-1.0, 0.0, 0.0, 1.0, 10.0],
        &[0.0, 0.0, 0.0, 1.0, 10.0],
        &[0.3, 0.5, -2.0, 3.0, 4.0],
        &[0.7, 0.5, -2.0, 3.0, 4.0],
        &[1.0, 0.2, 1.0, 0.0, 1.0],
        &[2.5, 2.0, -1.0, 1.0, 0.5],
    ];
    assert_dual_mode(&m, &points, &Options::default());
    assert_differentiable(&m, &points, &Options::default());
    // Midpoint at the switch, the limits far from it.
    assert_eq!(mercury::sigmoid_blend(0.5, 0.5, -2.0, 3.0, 4.0), 0.5);
    assert_eq!(mercury::sigmoid_blend(-1e3, 0.0, -2.0, 3.0, 50.0), -2.0);
    assert_eq!(mercury::sigmoid_blend(1e3, 0.0, -2.0, 3.0, 50.0), 3.0);
}

/// Metis's `1 / (1 + exp(-z))` has a NaN derivative once `exp(-z)`
/// overflows; the blend must stay finite with a zero slope there.
#[test]
fn sigmoid_blend_saturates_with_finite_derivatives() {
    let m = model!(|x| vec![mercury::sigmoid_blend(
        x[0],
        T::from(0.0),
        T::from(-1.0),
        T::from(1.0),
        T::from(1e3)
    )]);
    assert_differentiable(&m, &[&[-5.0], &[-1.0], &[1.0], &[5.0]], &Options::default());
}

/// Metis `SmoothAbsViaSigmoid`: blending `-x` into `x` at 0 is a smooth `|x|`.
#[test]
fn smooth_abs_via_sigmoid_blend() {
    let m = model!(|x| vec![mercury::sigmoid_blend(
        x[0],
        T::from(0.0),
        -x[0],
        x[0],
        T::from(50.0)
    )]);
    let points: [&[f64]; 4] = [&[-2.0], &[-0.5], &[0.5], &[2.0]];
    assert_differentiable(&m, &points, &Options::default());
    for x in [-2.0_f64, -0.5, 0.5, 2.0] {
        assert!((mercury::sigmoid_blend(x, 0.0, -x, x, 50.0) - x.abs()).abs() < 1e-10);
    }
}
