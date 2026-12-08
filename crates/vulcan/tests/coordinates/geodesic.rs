//! Great circles and geodesics against Karney's `GeodTest` set, GeographicLib's
//! own regression cases, and the C++ Vulcan's tests.

// Coordinates and results are GeographicLib's, digit for digit.
#![allow(clippy::unreadable_literal, clippy::excessive_precision)]

use core::f64::consts::{FRAC_PI_2, PI, TAU};

use mercury::testing::{Options, Tolerance, assert_differentiable};
use mercury::{Function, model};
use vulcan::earth::{EarthModel, SPHERICAL, WGS84};
use vulcan::geodesic::{
    GeodesicInverse, geodesic_direct, geodesic_inverse, great_circle_destination,
    great_circle_distance_m, great_circle_final_bearing_rad, great_circle_initial_bearing_rad,
};

use crate::geodtest_reference::GEODTEST;

/// Karney's accuracy bound for the series of order 6 on WGS 84, in m
/// (Karney 2013, §9).
const KARNEY_M: f64 = 15e-9;

const fn rad(deg: f64) -> f64 {
    deg.to_radians()
}

/// The gap between two angles, in rad, in `[0, π]`.
fn angle_gap(a: f64, b: f64) -> f64 {
    let d = (a - b).rem_euclid(TAU);
    d.min(TAU - d)
}

fn inverse_deg(lat1: f64, lon1: f64, lat2: f64, lon2: f64) -> GeodesicInverse<f64> {
    geodesic_inverse(rad(lat1), rad(lon1), rad(lat2), rad(lon2), &WGS84)
}

/// How far an azimuth error moves things, in m: a turn of `dα` at a
/// point displaces the other end by `|m₁₂| dα`, and near a pole an azimuth
/// is only as good as the position over the distance to the axis.
fn azimuth_error_m(dalpha: f64, m12: f64, lat: f64) -> f64 {
    dalpha * m12.abs().min(WGS84.a_m * rad(lat).cos())
}

#[test]
fn inverse_matches_geodtest() {
    let (mut s, mut azi, mut m) = (0.0_f64, 0.0_f64, 0.0_f64);
    for &[lat1, lon1, azi1, lat2, lon2, azi2, s12, a12, m12] in &GEODTEST {
        let inv = inverse_deg(lat1, lon1, lat2, lon2);
        s = s.max((inv.distance_m - s12).abs());
        azi = azi
            .max(azimuth_error_m(
                angle_gap(inv.azimuth1_rad, rad(azi1)),
                m12,
                lat1,
            ))
            .max(azimuth_error_m(
                angle_gap(inv.azimuth2_rad, rad(azi2)),
                m12,
                lat2,
            ));
        // Within a degree of the antipode the reduced length turns with the
        // azimuth, which the inputs' rounding to radians already moves.
        if a12 < 179.0 {
            m = m.max((inv.reduced_length_m - m12).abs());
        }
        assert!((inv.arc_rad.to_degrees() - a12).abs() < 1e-9 * a12.max(1.0) || a12 > 179.0);
    }
    assert!(s < KARNEY_M, "distance error {s:e} m");
    assert!(azi < KARNEY_M, "azimuth error {azi:e} m");
    assert!(m < KARNEY_M, "reduced length error {m:e} m");
}

#[test]
fn direct_matches_geodtest() {
    let (mut pos, mut azi, mut m) = (0.0_f64, 0.0_f64, 0.0_f64);
    for &[lat1, lon1, azi1, lat2, lon2, azi2, s12, a12, m12] in &GEODTEST {
        let d = geodesic_direct(rad(lat1), rad(lon1), rad(azi1), s12, &WGS84);
        let north = (d.lat2_rad - rad(lat2)).abs() * WGS84.a_m;
        let east = angle_gap(d.lon2_rad, rad(lon2)) * rad(lat2).cos() * WGS84.a_m;
        pos = pos.max(north.hypot(east));
        azi = azi.max(azimuth_error_m(
            angle_gap(d.azimuth2_rad, rad(azi2)),
            m12,
            lat2,
        ));
        m = m.max((d.reduced_length_m - m12).abs());
        assert!((d.arc_rad.to_degrees() - a12).abs() < 1e-9 * a12.max(1.0));
    }
    assert!(pos < KARNEY_M, "position error {pos:e} m");
    // A direct solution's azimuth near a pole carries the round-off of the
    // end point over its small distance to the axis.
    assert!(azi < 10.0 * KARNEY_M, "azimuth error {azi:e} m");
    assert!(m < KARNEY_M, "reduced length error {m:e} m");
}

#[test]
fn direct_inverts_inverse() {
    for &[lat1, lon1, _, lat2, lon2, ..] in &GEODTEST {
        let inv = inverse_deg(lat1, lon1, lat2, lon2);
        let d = geodesic_direct(
            rad(lat1),
            rad(lon1),
            inv.azimuth1_rad,
            inv.distance_m,
            &WGS84,
        );
        // Nearly antipodal endpoints are where the azimuth is ill-posed; the
        // landing point is still right.
        let east = angle_gap(d.lon2_rad, rad(lon2)) * rad(lat2).cos();
        assert!((d.lat2_rad - rad(lat2)).abs().hypot(east) * WGS84.a_m < 1e-6);
    }
}

// GeographicLib 2.1's regression tests (geographiclib/test/test_geodesic.py),
// with their tolerances.

#[test]
fn geodsolve0_and_1_jfk_to_cdg() {
    let inv = inverse_deg(40.6, -73.8, 49.01666667, 2.55);
    assert!((inv.azimuth1_rad.to_degrees() - 53.47022).abs() < 0.5e-5);
    assert!((inv.azimuth2_rad.to_degrees() - 111.59367).abs() < 0.5e-5);
    assert!((inv.distance_m - 5_853_226.0).abs() < 0.5);
    let d = geodesic_direct(
        rad(40.63972222),
        rad(-73.77888889),
        rad(53.5),
        5850e3,
        &WGS84,
    );
    assert!((d.lat2_rad.to_degrees() - 49.01467).abs() < 0.5e-5);
    assert!((d.lon2_rad.to_degrees() - 2.56106).abs() < 0.5e-5);
    assert!((d.azimuth2_rad.to_degrees() - 111.62947).abs() < 0.5e-5);
}

#[test]
fn geodsolve4_very_short_line() {
    let inv = inverse_deg(36.493349428792, 0.0, 36.49334942879201, 0.0000008);
    assert!((inv.distance_m - 0.072).abs() < 0.5e-3);
}

#[test]
fn geodsolve5_direct_to_the_pole() {
    let d = geodesic_direct(rad(0.01777745589997), rad(30.0), 0.0, 10e6, &WGS84);
    assert!((d.lat2_rad.to_degrees() - 90.0).abs() < 0.5e-5);
    if d.lon2_rad < 0.0 {
        assert!((d.lon2_rad.to_degrees() + 150.0).abs() < 0.5e-5);
        assert!((d.azimuth2_rad.abs().to_degrees() - 180.0).abs() < 0.5e-5);
    } else {
        assert!((d.lon2_rad.to_degrees() - 30.0).abs() < 0.5e-5);
        assert!(d.azimuth2_rad.to_degrees().abs() < 0.5e-5);
    }
}

#[test]
fn geodsolve6_to_11_nearly_antipodal() {
    let cases = [
        (
            88.202499451857,
            -88.202499451857,
            179.981022032992859592,
            20_003_898.214,
        ),
        (
            89.262080389218,
            -89.262080389218,
            179.992207982775375662,
            20_003_925.854,
        ),
        (
            89.333123580033,
            -89.333123580032997687,
            179.99295812360148422,
            20_003_926.881,
        ),
        (
            56.320923501171,
            -56.320923501171,
            179.664747671772880215,
            19_993_558.287,
        ),
        (
            52.784459512564,
            -52.784459512563990912,
            179.634407464943777557,
            19_991_596.095,
        ),
        (
            48.522876735459,
            -48.52287673545898293,
            179.599720456223079643,
            19_989_144.774,
        ),
    ];
    for (lat1, lat2, lon2, s12) in cases {
        let inv = inverse_deg(lat1, 0.0, lat2, lon2);
        assert!(
            (inv.distance_m - s12).abs() < 0.5e-3,
            "{lat1}: {}",
            inv.distance_m
        );
    }
}

#[test]
fn geodsolve28_direct_on_a_flat_ellipsoid() {
    // |f| > 0.01 takes the extra Newton step on the distance series.
    let flat = EarthModel::new(6.4e6, 0.1, 0.0, 0.0);
    let d = geodesic_direct(rad(1.0), rad(2.0), rad(10.0), 5e6, &flat);
    assert!((d.arc_rad.to_degrees() - 48.55570690).abs() < 0.5e-8);
}

#[test]
fn geodsolve33_equator_and_meridian_through_the_poles() {
    let inv = inverse_deg(0.0, 0.0, 0.0, 179.0);
    assert!((inv.azimuth1_rad.to_degrees() - 90.0).abs() < 0.5e-5);
    assert!((inv.azimuth2_rad.to_degrees() - 90.0).abs() < 0.5e-5);
    assert!((inv.distance_m - 19_926_189.0).abs() < 0.5);
    let inv = inverse_deg(0.0, 0.0, 0.0, 179.5);
    assert!((inv.azimuth1_rad.to_degrees() - 55.96650).abs() < 0.5e-5);
    assert!((inv.azimuth2_rad.to_degrees() - 124.03350).abs() < 0.5e-5);
    assert!((inv.distance_m - 19_980_862.0).abs() < 0.5);
    // Antipodes on the equator: over a pole is shortest.
    let inv = inverse_deg(0.0, 0.0, 0.0, 180.0);
    assert!(inv.azimuth1_rad.to_degrees().abs() < 0.5e-5);
    assert!((inv.azimuth2_rad.to_degrees().abs() - 180.0).abs() < 0.5e-5);
    assert!((inv.distance_m - 20_003_931.0).abs() < 0.5);
    // On a sphere every meridian is; GeographicLib picks the north pole.
    let inv = geodesic_inverse(0.0, 0.0, 0.0, PI, &SPHERICAL);
    assert!(inv.azimuth1_rad.abs() < 1e-15);
    assert!((inv.distance_m - PI * SPHERICAL.a_m).abs() < 1e-6);
}

#[test]
fn geodsolve59_nearly_half_a_turn_of_longitude() {
    // A longitude of 1e-14° is 1.7e-16 rad, under half an ulp of π, so in
    // radians the points sit exactly half a turn apart. The azimuths match
    // GeographicLib's to that resolution.
    let inv = inverse_deg(5.0, 0.00000000000001, 10.0, 180.0);
    assert!((inv.azimuth1_rad - rad(0.000000000000035)).abs() < 1e-15);
    assert!((inv.azimuth2_rad - rad(179.99999999999996)).abs() < 1e-15);
    assert!((inv.distance_m - 18_345_191.174332713).abs() < 5e-9);
}

#[test]
fn geodsolve73_backwards_from_the_pole() {
    let d = geodesic_direct(FRAC_PI_2, rad(10.0), PI, -1e6, &WGS84);
    assert!((d.lat2_rad.to_degrees() - 81.04623).abs() < 0.5e-5);
    assert!((d.lon2_rad.to_degrees() + 170.0).abs() < 0.5e-5);
    assert!(d.azimuth2_rad.to_degrees().abs() < 0.5e-5);
}

#[test]
fn geodsolve74_short_line_with_every_output() {
    let inv = inverse_deg(54.1589, 15.3872, 54.1591, 15.3877);
    assert!((inv.azimuth1_rad.to_degrees() - 55.723110355).abs() < 5e-9);
    assert!((inv.azimuth2_rad.to_degrees() - 55.723515675).abs() < 5e-9);
    assert!((inv.distance_m - 39.527686385).abs() < 5e-9);
    assert!((inv.arc_rad.to_degrees() - 0.000355495).abs() < 5e-9);
    assert!((inv.reduced_length_m - 39.527686385).abs() < 5e-9);
    assert!((inv.scale12 - 0.999999995).abs() < 5e-9);
    assert!((inv.scale21 - 0.999999995).abs() < 5e-9);
}

#[test]
fn geodsolve76_and_78_where_vincenty_and_ngs_fail() {
    // Wellington to Salamanca, a classic failure of Vincenty's method.
    let inv = inverse_deg(
        -(41.0 + 19.0 / 60.0),
        174.0 + 49.0 / 60.0,
        40.0 + 58.0 / 60.0,
        -5.5,
    );
    assert!((inv.azimuth1_rad.to_degrees() - 160.39137649664).abs() < 0.5e-11);
    assert!((inv.azimuth2_rad.to_degrees() - 19.50042925176).abs() < 0.5e-11);
    assert!((inv.distance_m - 19_960_543.857179).abs() < 0.5e-6);
    // Where the NGS calculator does not converge.
    let inv = inverse_deg(27.2, 0.0, -27.1, 179.5);
    assert!((inv.azimuth1_rad.to_degrees() - 45.82468716758).abs() < 0.5e-11);
    assert!((inv.azimuth2_rad.to_degrees() - 134.22776532670).abs() < 0.5e-11);
    assert!((inv.distance_m - 19_974_354.765767).abs() < 0.5e-6);
}

#[test]
fn geodsolve80_scales_on_the_equator_and_zero_length() {
    let inv = inverse_deg(0.0, 0.0, 0.0, 90.0);
    assert!((inv.scale12 + 0.00528427534).abs() < 0.5e-10);
    assert!((inv.scale21 + 0.00528427534).abs() < 0.5e-10);
    let inv = inverse_deg(0.0, 0.0, 1e-6, 1e-6);
    assert!((inv.scale12 - 1.0).abs() < 0.5e-10);
    assert!((inv.scale21 - 1.0).abs() < 0.5e-10);
    let inv = inverse_deg(20.001, 0.0, 20.001, 0.0);
    assert!(inv.arc_rad.abs() < 1e-13);
    assert!(inv.distance_m.abs() < 1e-8);
    assert!(inv.distance_m.is_sign_positive());
}

#[test]
fn inverse_is_symmetric_under_swapping_the_points() {
    for &[lat1, lon1, _, lat2, lon2, ..] in GEODTEST.iter().step_by(10) {
        let ab = inverse_deg(lat1, lon1, lat2, lon2);
        let ba = inverse_deg(lat2, lon2, lat1, lon1);
        assert!((ab.distance_m - ba.distance_m).abs() < 1e-8);
    }
}

// The C++ Vulcan's tests (tests/geodetic/test_geodetic_utils.cpp). Its
// `LLA` constructor takes longitude first.

#[test]
fn haversine_cases_from_the_cpp_suite() {
    let r = WGS84.mean_radius_m();
    assert!(great_circle_distance_m(0.0, 0.0, 0.0, 0.0, r).abs() < 1e-10);
    // A quarter of the equator.
    let d = great_circle_distance_m(0.0, 0.0, 0.0, FRAC_PI_2, r);
    assert!((d - FRAC_PI_2 * r).abs() < 1e-6);
    assert!((d - 10_007_557.0).abs() < 10_000.0);
    // Pole to pole.
    let d = great_circle_distance_m(FRAC_PI_2, 0.0, -FRAC_PI_2, 0.0, r);
    assert!((d - PI * r).abs() < 1e-6);
    // About a kilometer at 45°.
    let d = great_circle_distance_m(rad(45.0), 0.0, rad(45.0), rad(0.013), r);
    assert!((d - 1000.0).abs() < 50.0);
}

#[test]
fn ellipsoidal_distances_from_the_cpp_suite() {
    assert!(inverse_deg(0.0, 0.0, 0.0, 0.0).distance_m.abs() < 1e-12);
    // London to New York, against GeographicLib's GeodSolve.
    let d = inverse_deg(51.5074, -0.1278, 40.7128, -74.0060).distance_m;
    assert!((d - 5_585_233.578_931_967).abs() < 1e-6);
    // Sydney to Santiago.
    let d = inverse_deg(-33.8688, 151.2093, -33.4489, -70.6693).distance_m;
    assert!((d - 11_369_000.0).abs() < 50_000.0);
    // About a kilometer at 45°.
    let d = inverse_deg(45.0, 0.0, 45.0, 0.013).distance_m;
    assert!((d - 1025.0).abs() < 50.0);
}

#[test]
fn bearings_from_the_cpp_suite() {
    let ten = rad(10.0);
    assert!(great_circle_initial_bearing_rad(0.0, 0.0, ten, 0.0).abs() < 1e-15);
    assert!((great_circle_initial_bearing_rad(0.0, 0.0, 0.0, ten) - FRAC_PI_2).abs() < 1e-15);
    assert!((great_circle_initial_bearing_rad(ten, 0.0, 0.0, 0.0) - PI).abs() < 1e-15);
    assert!((great_circle_initial_bearing_rad(0.0, ten, 0.0, 0.0) - 1.5 * PI).abs() < 1e-15);

    // London to New York heads north-west and arrives heading south-west.
    let (lat1, lon1, lat2, lon2) = (rad(51.5074), rad(-0.1278), rad(40.7128), rad(-74.0060));
    let initial = great_circle_initial_bearing_rad(lat1, lon1, lat2, lon2);
    let last = great_circle_final_bearing_rad(lat1, lon1, lat2, lon2);
    assert!(initial > 1.5 * PI && last > PI && last < 1.5 * PI);
    // On a sphere, Karney's azimuths are the great circle's.
    let inv = geodesic_inverse(lat1, lon1, lat2, lon2, &SPHERICAL);
    assert!(angle_gap(inv.azimuth1_rad, initial) < 1e-13);
    assert!(angle_gap(inv.azimuth2_rad, last) < 1e-13);
}

#[test]
fn destinations_from_the_cpp_suite() {
    let r = WGS84.mean_radius_m();
    // Out and back on the sphere.
    let (lat2, lon2) = great_circle_destination(rad(45.0), 0.0, rad(45.0), 100e3, r);
    let back = great_circle_distance_m(rad(45.0), 0.0, lat2, lon2, r);
    assert!((back - 100e3).abs() < 1e-8, "{}", back - 100e3);
    // A degree north and east of the origin.
    let (lat, lon) = great_circle_destination(0.0, 0.0, 0.0, rad(1.0) * r, r);
    assert!((lat - rad(1.0)).abs() < 1e-15 && lon.abs() < 1e-15);
    let (lat, lon) = great_circle_destination(0.0, 0.0, FRAC_PI_2, rad(1.0) * r, r);
    assert!(lat.abs() < 1e-15 && (lon - rad(1.0)).abs() < 1e-15);
    // On the ellipsoid: 111 km north of the origin is about a degree.
    let d = geodesic_direct(0.0, 0.0, 0.0, 111e3, &WGS84);
    assert!((d.lat2_rad - rad(1.0)).abs() < 0.01 && d.lon2_rad.abs() < 1e-15);
}

// Traced against native, with finite-difference Jacobians.

#[test]
fn great_circles_trace() {
    const R: f64 = WGS84.mean_radius_m();
    let m = model!(|x| {
        let (lat2, lon2) = great_circle_destination(x[0], x[1], x[4], x[5], R);
        vec![
            great_circle_distance_m(x[0], x[1], x[2], x[3], R),
            great_circle_initial_bearing_rad(x[0], x[1], x[2], x[3]),
            great_circle_final_bearing_rad(x[0], x[1], x[2], x[3]),
            lat2,
            lon2,
        ]
    });
    let points: [&[f64]; 2] = [
        &[0.9, -0.002, 0.71, -1.29, 0.7, 2.0e6],
        &[-0.59, 2.64, -0.58, -1.23, -2.1, 9.0e6],
    ];
    assert_differentiable(&m, &points, &Options::default());
}

/// Inverse outputs as a vector, for tracing.
fn inverse_outputs<T: atlas::Float>(x: &[T]) -> Vec<T> {
    let inv = geodesic_inverse(x[0], x[1], x[2], x[3], &WGS84);
    vec![
        inv.distance_m,
        inv.azimuth1_rad,
        inv.azimuth2_rad,
        inv.arc_rad,
        inv.reduced_length_m,
        inv.scale12,
        inv.scale21,
    ]
}

/// Values to round-off; Jacobians to the finite differences' own accuracy
/// on a 2·10⁷ m scale.
fn geodesic_options() -> Options {
    Options {
        values: Tolerance {
            abs: 1e-8,
            rel: 1e-12,
        },
        jacobian: Tolerance {
            abs: 1e-6,
            rel: 1e-5,
        },
        ..Options::default()
    }
}

#[test]
fn inverse_traces_through_newton_and_the_closed_forms() {
    let m = model!(|x| inverse_outputs(x));
    let points: [&[f64]; 4] = [
        // Newton from a spherical start.
        &[0.71, -1.29, 0.90, -0.002],
        // Newton from the astroid: nearly antipodal.
        &[0.5, 0.0, -0.49, 3.13],
        // Southern and west-going, so the swaps and flips all act.
        &[-0.2, 1.0, -0.8, 0.1],
        // Across the antimeridian.
        &[0.1, 3.1, 0.2, -3.1],
    ];
    assert_differentiable(&m, &points, &geodesic_options());
    // A very short line, 8 cm, in closed form. The step must stay well
    // inside it, yet clear of the round-off in the difference of the two
    // points.
    let short = Options {
        fd_step: 3e-11,
        ..geodesic_options()
    };
    assert_differentiable(&m, &[&[0.3, 0.2, 0.3 + 1e-8, 0.2 + 1e-8]], &short);
}

#[test]
fn inverse_traces_on_the_meridian_and_the_equator() {
    // At these points the arms switch, so only values are compared; the
    // derivatives must still be finite.
    let f = Function::trace("inverse", &[("x", 4)], &["y"], |x| {
        vec![inverse_outputs(&x[0])]
    })
    .unwrap();
    let jacobian = f.jacobian(0, 0).unwrap();
    for p in [
        [0.3, 0.5, -0.4, 0.5],
        [0.0, 0.1, 0.0, 1.5],
        [0.0, 0.0, 0.0, PI],
    ] {
        let native = inverse_outputs(&p);
        let traced = f.eval(&[&p]).unwrap()[0].clone();
        for (a, b) in native.iter().zip(traced.as_slice()) {
            assert!((a - b).abs() <= 1e-8 + 1e-12 * a.abs(), "{p:?}: {a} vs {b}");
        }
        let j = jacobian.eval(&[&p]).unwrap()[0].clone();
        assert!(
            j.as_slice().iter().all(|v| v.is_finite()),
            "{p:?}: {:?}",
            j.as_slice()
        );
    }
}

#[test]
fn direct_traces() {
    let m = model!(|x| {
        let d = geodesic_direct(x[0], x[1], x[2], x[3], &WGS84);
        vec![
            d.lat2_rad,
            d.lon2_rad,
            d.azimuth2_rad,
            d.arc_rad,
            d.reduced_length_m,
            d.scale12,
            d.scale21,
        ]
    });
    let points: [&[f64]; 3] = [
        &[0.71, -1.29, 0.89, 5.5e6],
        &[-0.4, 2.0, -2.5, 1.5e7],
        &[1.2, 0.3, 3.0, -2.0e6],
    ];
    assert_differentiable(&m, &points, &geodesic_options());
}
