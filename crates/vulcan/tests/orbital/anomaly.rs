//! Kepler's equation and the anomaly conversions.

use core::f64::consts::{PI, TAU};

use mercury::model;
use mercury::testing::{Options, assert_differentiable};
use vulcan::orbital::anomaly::{
    eccentric_to_mean, eccentric_to_true, mean_to_eccentric, mean_to_true, true_to_eccentric,
    true_to_mean,
};

use crate::mpmath_reference::KEPLER;

/// Within `1e-15` scaled by the conditioning of Kepler's equation,
/// `1 / (1 - e cos E)`: near periapsis of a near-parabolic orbit the
/// rounding of `E - e sin E` alone moves `E` by that much.
#[test]
fn kepler_matches_a_40_digit_solve() {
    for &(e, m, expected) in KEPLER {
        let got = mean_to_eccentric(m, e);
        assert!(
            (got - expected).abs() <= 1e-15 / (1.0 - e * expected.cos()),
            "e {e}, M {m}: {got} vs {expected}"
        );
    }
}

/// The residual `E - e sin E - M`, evaluated in `f64`, over a dense grid
/// to `e = 0.999`: within the round-off of evaluating it.
#[test]
fn kepler_residual_is_round_off_everywhere() {
    let mut worst = 0.0_f64;
    for i in 0..=1000 {
        let e = 0.999 * f64::from(i) / 1000.0;
        for j in 0..=2000 {
            let m = -PI + TAU * f64::from(j) / 2000.0;
            let ecc = mean_to_eccentric(m, e);
            let residual = (ecc - e * ecc.sin() - m).abs();
            // `f64::max` would skip a NaN.
            assert!(residual.is_finite(), "e {e}, M {m}: residual {residual}");
            worst = worst.max(residual);
        }
    }
    assert!(worst < 1e-15, "worst residual {worst}");
}

#[test]
fn anomalies_keep_the_revolution_count() {
    for e in [0.0, 0.3, 0.9] {
        for m in [-20.0, -7.0, 0.4, 7.0, 13.0, 100.0] {
            let ecc = mean_to_eccentric(m, e);
            assert!(
                (eccentric_to_mean(ecc, e) - m).abs() < 1e-13,
                "e {e}, M {m}"
            );
            let nu = mean_to_true(m, e);
            // ν, E and M pass through every multiple of π together.
            assert!(((nu - ecc) / PI).abs() < 1.0);
            assert!((true_to_mean(nu, e) - m).abs() < 1e-12, "e {e}, M {m}");
        }
    }
}

/// True from eccentric against the textbook half-angle form
/// `tan(ν/2) = sqrt((1+e)/(1-e)) tan(E/2)`, and back.
#[test]
fn true_and_eccentric_agree_with_the_half_angle_form() {
    for e in [0.0, 0.1, 0.5, 0.9, 0.99] {
        for x in [-3.0, -1.0, 0.2, 1.5, 3.0] {
            let nu = eccentric_to_true(x, e);
            let half = (((1.0 + e) / (1.0 - e)).sqrt() * (x / 2.0).tan()).atan() * 2.0;
            assert!((nu - half).abs() < 1e-14, "e {e}, E {x}");
            assert!((true_to_eccentric(nu, e) - x).abs() < 1e-14, "e {e}, E {x}");
        }
    }
}

/// The C++ Vulcan's cases: a circle has all three anomalies equal, and
/// periapsis and apoapsis are fixed points.
#[test]
fn cpp_vulcan_cases() {
    for x in [0.3, 1.0, 2.5] {
        assert!((mean_to_true(x, 0.0) - x).abs() < 1e-15);
    }
    for e in [0.1, 0.5, 0.9] {
        assert!(mean_to_true(0.0, e).abs() < 1e-15);
        assert!((mean_to_true(PI - 1e-12, e) - PI).abs() < 1e-9);
    }
}

/// The documented contract outside the ellipse: every conversion to or
/// from the true anomaly is NaN for `e > 1`.
#[test]
fn true_anomaly_conversions_are_nan_past_the_ellipse() {
    for e in [1.0 + 1e-12, 1.2, 1.5, 3.0] {
        for x in [-2.0, 0.0, 0.3, 3.0] {
            for (name, value) in [
                ("eccentric_to_true", eccentric_to_true(x, e)),
                ("true_to_eccentric", true_to_eccentric(x, e)),
                ("true_to_mean", true_to_mean(x, e)),
                ("mean_to_true", mean_to_true(x, e)),
            ] {
                assert!(value.is_nan(), "{name}({x}, {e}) = {value}");
            }
        }
    }
}

/// The solve's derivative at and around periapsis, `1 / (1 - e)` at
/// `M = 0`, where the sign symmetry of the solve meets.
#[test]
fn kepler_derivative_holds_through_periapsis() {
    let m = model!(|x| vec![mean_to_eccentric(x[0], x[1])]);
    let points: [&[f64]; 5] = [
        &[0.0, 0.5],
        &[1e-6, 0.5],
        &[-1e-6, 0.5],
        &[0.0, 0.9],
        &[-0.01, 0.9],
    ];
    assert_differentiable(&m, &points, &Options::default());
    // And exactly: E = 0 there, so dE/dM = 1 / (1 - e).
    let f = mercury::Function::trace("kepler", &[("m", 1), ("e", 1)], &["E"], |x| {
        vec![vec![mean_to_eccentric(x[0][0], x[1][0])]]
    })
    .unwrap();
    let jacobian = f.jacobian(0, 0).unwrap();
    for e in [0.0, 0.5, 0.9] {
        let got = jacobian.eval(&[&[0.0], &[e]]).unwrap()[0][0];
        assert!((got - 1.0 / (1.0 - e)).abs() < 1e-12, "e {e}: {got}");
    }
}

#[test]
fn anomalies_trace() {
    let m = model!(|x| {
        let (anomaly, e) = (x[0], x[1]);
        vec![
            mean_to_eccentric(anomaly, e),
            mean_to_true(anomaly, e),
            true_to_mean(anomaly, e),
            eccentric_to_true(anomaly, e),
            true_to_eccentric(anomaly, e),
        ]
    });
    let points: [&[f64]; 5] = [
        &[0.3, 0.1],
        &[-2.0, 0.5],
        &[3.0, 0.9],
        &[7.5, 0.3],
        &[0.05, 0.98],
    ];
    assert_differentiable(&m, &points, &Options::default());
}
