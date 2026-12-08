//! The Earth rotation angle: IAU 1982 GMST against ERFA's `eraGmst82`,
//! the constant-rate model, and both traced through Mercury.

#![allow(clippy::float_cmp)] // Reference rows are picked by their exact inputs.

use core::f64::consts::TAU;

use mercury::model;
use mercury::testing::{Options, assert_differentiable};
use vulcan::calendar::Date;
use vulcan::earth::WGS84;
use vulcan::earth_rotation::EarthRotation;
use vulcan::epoch::{Epoch, UtcTime};
use vulcan::julian_date::JulianDate;

use super::erfa_reference::GMST82;

/// The difference of two angles, wrapped into `[-π, π)`.
fn angle_diff(a: f64, b: f64) -> f64 {
    vulcan::angle::wrap_to_pi(a - b)
}

#[test]
fn gmst82_matches_erfa() {
    for &(day, fraction, t_s, gmst) in GMST82 {
        let model = EarthRotation::Gmst82 {
            ut1_at_zero: JulianDate::new(day, fraction),
        };
        let angle: f64 = model.angle_rad(t_s);
        // ERFA adds t to the date first; the sum's rounding is ~1e-11 rad.
        let off = angle_diff(angle, gmst);
        assert!(off.abs() < 1e-10, "{day} + {fraction} + {t_s} s: {off} rad");
        assert!((0.0..TAU).contains(&angle));
    }
}

#[test]
fn gmst82_takes_its_epoch_into_account() {
    // The C++ GMSTRotation ignored its epoch and counted t from J2000; here
    // a model started a day later reads one day further on.
    let j2000 = EarthRotation::Gmst82 {
        ut1_at_zero: JulianDate::new(2_451_545.0, 0.0),
    };
    let next_day = EarthRotation::Gmst82 {
        ut1_at_zero: JulianDate::new(2_451_546.0, 0.0),
    };
    let a: f64 = j2000.angle_rad(86_400.0 + 10.0);
    let b: f64 = next_day.angle_rad(10.0);
    assert!(angle_diff(a, b).abs() < 1e-11);
}

#[test]
fn gmst82_from_a_utc_epoch() {
    // An epoch's UTC date as the UT1 zero, the stand-in the docs allow,
    // against ERFA at the same date.
    let epoch = Epoch::from_utc(UtcTime::new(Date::new(2024, 3, 1).unwrap(), 0, 0, 0, 0)).unwrap();
    let model = EarthRotation::Gmst82 {
        ut1_at_zero: epoch.utc_jd().unwrap(),
    };
    let angle: f64 = model.angle_rad(0.0);
    let reference = GMST82
        .iter()
        .find(|row| row.1 == 60_370.5 && row.2 == 0.0)
        .unwrap();
    // 60370.5 is noon; twelve hours of UT1 earlier is midnight.
    let at_noon: f64 = model.angle_rad(43_200.0);
    assert!(angle_diff(at_noon, reference.3).abs() < 1e-10);
    assert!(angle > 0.0);
}

#[test]
fn constant_rate_turns_once_per_sidereal_day() {
    let model = EarthRotation::constant_rate(&WGS84, 1.0);
    assert_eq!(model.angle_rad(0.0), 1.0);
    let sidereal_day = TAU / WGS84.omega_radps;
    let turned: f64 = model.angle_rad(sidereal_day);
    assert!(angle_diff(turned, 1.0).abs() < 1e-12);
    let back: f64 = model.angle_rad(-3_600.0);
    assert!((0.0..TAU).contains(&back));
    assert!(angle_diff(back, 1.0 - 3_600.0 * WGS84.omega_radps).abs() < 1e-12);
}

#[test]
fn the_models_agree_over_an_hour() {
    // GMST advances at 1.00273781191 turns per UT1 day, WGS 84's ω within
    // 2e-8 of it.
    let gmst = EarthRotation::Gmst82 {
        ut1_at_zero: JulianDate::new(2_460_370.5, 0.0),
    };
    let start: f64 = gmst.angle_rad(0.0);
    let constant = EarthRotation::constant_rate(&WGS84, start);
    let drift = angle_diff(gmst.angle_rad(3_600.0), constant.angle_rad(3_600.0));
    assert!(drift.abs() < 1e-7, "{drift}");
}

#[test]
fn rotation_angles_trace_and_differentiate() {
    const GMST: EarthRotation = EarthRotation::Gmst82 {
        ut1_at_zero: JulianDate::new(2_460_370.5, 0.25),
    };
    const CONSTANT: EarthRotation = EarthRotation::constant_rate(&WGS84, 0.3);
    let m = model!(|x| vec![GMST.angle_rad(x[0]), CONSTANT.angle_rad(x[0])]);
    // Away from the wrap, where the angle is continuous.
    let points: [&[f64]; 2] = [&[100.0], &[5_000.0]];
    assert_differentiable(&m, &points, &Options::default());
}
