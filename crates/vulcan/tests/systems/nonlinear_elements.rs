//! Nonlinear elements against their definitions, with the C++ Vulcan's
//! cases ported, the smooth versions against the exact ones, and traced
//! through Mercury.

#![allow(clippy::float_cmp)] // The exact elements give exact values.

use mercury::model;
use mercury::testing::{Options, assert_differentiable};
use vulcan::nonlinear_elements::{
    deadband, hysteresis, rate_limit, saturate, smooth_deadband, smooth_saturate,
};

#[test]
fn exact_elements_follow_their_definitions() {
    assert_eq!(saturate(5.0, -1.0, 2.0), 2.0);
    assert_eq!(saturate(-5.0, -1.0, 2.0), -1.0);
    assert_eq!(saturate(0.5, -1.0, 2.0), 0.5);

    // 100/s for 0.01 s: steps of at most 1.
    assert_eq!(rate_limit(0.0, 10.0, 100.0, 0.01), 1.0);
    assert_eq!(rate_limit(0.0, -10.0, 100.0, 0.01), -1.0);
    assert_eq!(rate_limit(0.0, 0.5, 100.0, 0.01), 0.5);

    for (x, want) in [
        (0.0, 0.0),
        (0.4, 0.0),
        (-0.5, 0.0),
        (0.7, 0.2),
        (-2.0, -1.5),
    ] {
        assert!((deadband(x, 0.5) - want).abs() < 1e-15, "deadband({x})");
    }

    // Backlash: hold inside the play, follow at its width outside, in
    // both directions.
    let w = 0.25;
    let mut out = 0.0;
    let mut trace = vec![];
    for input in [0.1, 0.2, 0.5, 0.6, 0.4, 0.3, 0.0, -0.5] {
        out = hysteresis(input, out, w);
        trace.push(out);
    }
    let want = [0.0, 0.0, 0.25, 0.35, 0.35, 0.35, 0.25, -0.25];
    for (got, want) in trace.iter().zip(want) {
        assert!((got - want).abs() < 1e-15, "{trace:?}");
    }
}

#[test]
fn smooth_elements_approach_the_exact_ones() {
    for k in [10.0, 100.0, 1_000.0] {
        // Within ln 2 / k everywhere, and to rounding far from the limits.
        for i in -40..=40 {
            let x = f64::from(i) * 0.1;
            assert!(
                (smooth_saturate(x, -1.0, 2.0, k) - saturate(x, -1.0, 2.0)).abs()
                    <= 2f64.ln() / k + 1e-15
            );
            assert!((smooth_deadband(x, 0.5, k) - deadband(x, 0.5)).abs() <= 2f64.ln() / k + 1e-15);
        }
    }
    assert!((smooth_saturate(1e6, -1.0, 2.0, 50.0) - 2.0).abs() < 1e-15);
    assert!((smooth_saturate(-1e6, -1.0, 2.0, 50.0) + 1.0).abs() < 1e-15);
    // Monotone, with no overflow at extreme sharpness.
    assert!(smooth_saturate(0.3, -1.0, 2.0, 1e300).is_finite());
}

#[test]
fn traces_with_derivatives() {
    // Points away from the exact elements' corners, where they are not
    // differentiable; the smooth ones are checked across them.
    let m = model!(|x| {
        vec![
            saturate(x[0], x[1], x[2]),
            rate_limit(x[0], x[3], x[2], x[1] * -0.1),
            deadband(x[0], x[4]),
            hysteresis(x[0], x[3], x[4]),
            smooth_saturate(x[0], x[1], x[2], x[5]),
            smooth_deadband(x[0], x[4], x[5]),
            smooth_saturate(x[4], x[1], x[2], x[5]),
        ]
    });
    let points: [&[f64]; 3] = [
        &[0.7, -1.0, 2.0, 3.0, 0.3, 8.0],
        &[3.1, -1.0, 2.0, -0.4, 0.5, 4.0],
        &[-1.6, -1.2, 0.9, 0.1, 0.8, 20.0],
    ];
    assert_differentiable(&m, &points, &Options::default());
}
