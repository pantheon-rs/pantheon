//! The analytical Sun and Moon against JPL DE441 (through Horizons) over
//! 2020 to 2030, their ITRS forms against the Earth orientation chain,
//! and their traces.

use atlas::linalg::Vector3;
use mercury::model;
use mercury::testing::{Options, assert_differentiable};
use vulcan::calendar::Date;
use vulcan::earth_orientation::{EarthOrientation, EarthOrientationParameters, OrientationClock};
use vulcan::ephemeris::{
    moon_distance_m, moon_position_gcrs_m, moon_position_itrs_m, sun_distance_m,
    sun_position_gcrs_m, sun_position_itrs_m, sun_ra_dec_rad, sun_unit_gcrs, sun_unit_itrs,
};
use vulcan::epoch::{Epoch, UtcTime};

use super::horizons_reference::{MOON, SUN};

const ARCSEC: f64 = core::f64::consts::PI / 648_000.0;

fn angle_between(a: &Vector3<f64>, b: &Vector3<f64>) -> f64 {
    a.cross(b).norm().atan2(a.dot(b))
}

#[test]
fn the_sun_is_within_40_arcseconds_of_de441() {
    let (mut worst_angle, mut worst_distance) = (0.0_f64, 0.0_f64);
    for [t, x, y, z] in SUN {
        let expected = Vector3::new(x, y, z);
        let got = sun_position_gcrs_m(t);
        worst_angle = worst_angle.max(angle_between(&got, &expected));
        worst_distance = worst_distance.max((got.norm() - expected.norm()).abs());
        assert!((sun_distance_m(t) - got.norm()).abs() < 1e-3);
    }
    assert!(
        worst_angle < 40.0 * ARCSEC,
        "{} arcsec",
        worst_angle / ARCSEC
    );
    assert!(worst_distance < 12_500e3, "{worst_distance} m");
}

#[test]
fn the_moon_is_within_20_km_of_de441() {
    let (mut worst_angle, mut worst_position) = (0.0_f64, 0.0_f64);
    for [t, x, y, z] in MOON {
        let expected = Vector3::new(x, y, z);
        let got = moon_position_gcrs_m(t);
        worst_angle = worst_angle.max(angle_between(&got, &expected));
        worst_position = worst_position.max((got - expected).norm());
        assert!((moon_distance_m(t) - got.norm()).abs() < 1e-6);
    }
    assert!(
        worst_angle < 12.0 * ARCSEC,
        "{} arcsec",
        worst_angle / ARCSEC
    );
    assert!(worst_position < 20e3, "{worst_position} m");
}

#[test]
fn right_ascension_declination_and_unit_vector_agree() {
    for [t, ..] in SUN {
        let (ra, dec) = sun_ra_dec_rad(t);
        let u = sun_unit_gcrs(t);
        let from_angles = Vector3::new(dec.cos() * ra.cos(), dec.cos() * ra.sin(), dec.sin());
        assert!((u - from_angles).norm() < 1e-15);
        assert!((u.norm() - 1.0).abs() < 1e-15);
    }
    // Near the March equinox the Sun crosses the equator at RA 0.
    let date = Date::new(2024, 3, 20).unwrap();
    let equinox = Epoch::from_utc(UtcTime::new(date, 3, 6, 0, 0)).unwrap();
    let (ra, dec) = sun_ra_dec_rad(equinox.tt_since_j2000().as_secs_f64());
    // The equinox of date is 24 years of precession, 0.34°, from GCRS's.
    assert!(ra.abs() < 0.4_f64.to_radians(), "{ra}");
    assert!(dec.abs() < 0.2_f64.to_radians(), "{dec}");
}

#[test]
fn itrs_positions_rotate_the_gcrs_ones() {
    let date = Date::new(2024, 6, 1).unwrap();
    let epoch = Epoch::from_utc(UtcTime::new(date, 6, 0, 0, 0)).unwrap();
    let clock = OrientationClock::new(epoch, &EarthOrientationParameters::ZERO).unwrap();
    let tt0 = epoch.tt_since_j2000().as_secs_f64();
    for secs in [0.0, 3_600.0, -86_400.0] {
        let model = EarthOrientation::Iau2000B;
        let rotation = clock.dcm_itrs_from_gcrs(model, secs);
        let sun = sun_position_itrs_m(&clock, model, secs);
        let sun_direct = rotation * sun_position_gcrs_m(tt0 + secs);
        // The clock reaches TT through a Julian date, within 1e-7 s of the
        // epoch's own count: a metre of the Sun's apparent motion in ITRS.
        assert!((sun - sun_direct).norm() < 10.0);
        let moon = moon_position_itrs_m(&clock, model, secs);
        assert!((moon - rotation * moon_position_gcrs_m(tt0 + secs)).norm() < 0.1);
        assert!((sun_unit_itrs(&clock, model, secs) - sun / sun.norm()).norm() < 1e-15);
    }
}

#[test]
fn ephemerides_trace() {
    // TT in units of 1e8 s, so finite differences see a well-scaled input.
    let m = model!(|x| {
        let t = x[0] * 1e8;
        let mut out: Vec<_> = sun_position_gcrs_m(t).iter().map(|&v| v / 1.5e11).collect();
        out.extend(moon_position_gcrs_m(t).iter().map(|&v| v / 3.8e8));
        out.push(sun_distance_m(t) / 1.5e11);
        let (ra, dec) = sun_ra_dec_rad(t);
        out.push(ra);
        out.push(dec);
        out
    });
    let points: [&[f64]; 3] = [&[0.0], &[7.6], &[-3.3]];
    assert_differentiable(&m, &points, &Options::default());
}
