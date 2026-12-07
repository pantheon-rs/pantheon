//! Degrees and radians, and wrapping, with the traced lane. Ports the
//! angle cases of `tests/core/test_units.cpp`, plus the edges the C++ did
//! not test: values already in range, tiny negatives and exact multiples.

#![allow(clippy::float_cmp)] // Wrapping is exact where these compare exactly.

use core::f64::consts::{FRAC_PI_2, PI, TAU};

use mercury::model;
use mercury::testing::{Options, assert_differentiable};
use vulcan::angle::*;

#[test]
fn degrees_and_radians() {
    assert_eq!(deg_to_rad(180.0), PI);
    assert_eq!(rad_to_deg(PI), 180.0);
    assert!((deg_to_rad(90.0) - FRAC_PI_2).abs() < 1e-16);
    assert!((arcsec_to_rad(648_000.0) - PI).abs() < 1e-15);
    assert!((rad_to_arcsec(arcsec_to_rad(1.25)) - 1.25).abs() < 1e-15);
}

#[test]
fn wrap_to_pi_cases() {
    assert_eq!(wrap_to_pi(0.0), 0.0);
    assert_eq!(wrap_to_pi(1.0), 1.0);
    assert_eq!(wrap_to_pi(-1.0), -1.0);
    assert_eq!(wrap_to_pi(1e-20), 1e-20);
    assert_eq!(wrap_to_pi(-1e-300), -1e-300);
    // π maps to -π: the range is half open.
    assert_eq!(wrap_to_pi(PI), -PI);
    assert_eq!(wrap_to_pi(-PI), -PI);
    assert!((wrap_to_pi(3.0 * PI / 2.0) + FRAC_PI_2).abs() < 1e-15);
    assert!((wrap_to_pi(-3.0 * PI / 2.0) - FRAC_PI_2).abs() < 1e-15);
    assert!((wrap_to_pi(10.0 * TAU + 0.5) - 0.5).abs() < 1e-13);
    assert_eq!(wrap_to_pi(TAU), 0.0);
}

#[test]
fn wrap_to_2pi_cases() {
    assert_eq!(wrap_to_2pi(0.0), 0.0);
    assert_eq!(wrap_to_2pi(1.0), 1.0);
    assert_eq!(wrap_to_2pi(TAU), 0.0);
    assert!((wrap_to_2pi(-FRAC_PI_2) - 1.5 * PI).abs() < 1e-15);
    // A tiny negative angle is one turn less a tiny amount, which rounds
    // to the turn; the range stays half open.
    let w = wrap_to_2pi(-1e-20);
    assert!((0.0..TAU).contains(&w), "{w}");
    assert!((wrap_to_2pi(-7.0 * TAU + 1.0) - 1.0).abs() < 1e-13);
}

#[test]
fn wrap_degrees_cases() {
    assert_eq!(wrap_to_180(190.0), -170.0);
    assert_eq!(wrap_to_180(-190.0), 170.0);
    assert_eq!(wrap_to_180(180.0), -180.0);
    assert_eq!(wrap_to_180(-180.0), -180.0);
    assert_eq!(wrap_to_180(720.0 + 45.0), 45.0);
    assert_eq!(wrap_to_360(-90.0), 270.0);
    assert_eq!(wrap_to_360(360.0), 0.0);
    assert_eq!(wrap_to_360(725.0), 5.0);
    let w = wrap_to_360(-1e-14);
    assert!((0.0..360.0).contains(&w), "{w}");
}

#[test]
fn wraps_stay_in_range_over_a_sweep() {
    for i in -2000..=2000 {
        let a = f64::from(i) * 0.0137 * PI;
        let p = wrap_to_pi(a);
        assert!((-PI..PI).contains(&p), "{a} -> {p}");
        assert!(((a - p) / TAU - ((a - p) / TAU).round()).abs() < 1e-12);
        let q = wrap_to_2pi(a);
        assert!((0.0..TAU).contains(&q), "{a} -> {q}");
        let d = rad_to_deg(a);
        assert!((-180.0..180.0).contains(&wrap_to_180(d)));
        assert!((0.0..360.0).contains(&wrap_to_360(d)));
    }
}

#[test]
fn wraps_trace_with_derivatives() {
    let m = model!(|x| vec![
        wrap_to_pi(x[0]),
        wrap_to_2pi(x[0]),
        wrap_to_180(rad_to_deg(x[0])),
        wrap_to_360(rad_to_deg(x[0])),
        deg_to_rad(x[0]),
        arcsec_to_rad(x[0]),
    ]);
    // Away from the jumps, in each branch.
    let points: [&[f64]; 6] = [&[0.3], &[-0.3], &[2.5], &[-2.5], &[4.0], &[-40.0]];
    assert_differentiable(&m, &points, &Options::default());
}
