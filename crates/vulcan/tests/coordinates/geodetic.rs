//! Geodetic and geocentric coordinates against ERFA and published values.

#![allow(clippy::float_cmp)] // Exact zeros and poles compare exactly.

use core::f64::consts::{FRAC_PI_2, PI};

use atlas::linalg::Vector3;
use mercury::testing::{Options, assert_differentiable};
use mercury::{Function, model};
use vulcan::earth::{SPHERICAL, WGS84};
use vulcan::geodetic::{
    Lla, Spherical, ecef_from_lla, ecef_from_spherical, geocentric_latitude_rad,
    geodetic_latitude_rad, lla_from_ecef, meridian_radius_m, prime_vertical_radius_m,
    spherical_from_ecef,
};

use crate::erfa_reference::{ECEF_TO_GEODETIC, GEODETIC_TO_ECEF};

const fn lla(lat_deg: f64, lon_deg: f64, alt_m: f64) -> Lla<f64> {
    Lla {
        lat_rad: lat_deg.to_radians(),
        lon_rad: lon_deg.to_radians(),
        alt_m,
    }
}

/// The difference of two longitudes, wrapped into `(-π, π]`.
fn lon_gap(a: f64, b: f64) -> f64 {
    let d = (a - b).rem_euclid(2.0 * PI);
    if d > PI { d - 2.0 * PI } else { d }
}

#[test]
fn ecef_from_lla_matches_erfa() {
    for &(lat_rad, lon_rad, alt_m, x, y, z) in GEODETIC_TO_ECEF {
        let r = ecef_from_lla(
            &Lla {
                lat_rad,
                lon_rad,
                alt_m,
            },
            &WGS84,
        );
        let want = Vector3::new(x, y, z);
        let gap = (r - want).norm();
        assert!(
            gap <= 1e-15 * want.norm() + 1e-9,
            "{gap:e} m at {lat_rad}, {lon_rad}, {alt_m}"
        );
    }
}

#[test]
fn lla_from_ecef_inverts_erfas_grid() {
    for &(lat_rad, lon_rad, alt_m, x, y, z) in GEODETIC_TO_ECEF {
        let r = Vector3::new(x, y, z);
        let got = lla_from_ecef(&r, &WGS84);
        let scale = r.norm();
        assert!(
            (got.lat_rad - lat_rad).abs() < 2e-15,
            "lat at {lat_rad}, {alt_m}"
        );
        assert!(
            (got.alt_m - alt_m).abs() < 2e-15 * scale + 1e-9,
            "alt {} want {alt_m} at {lat_rad}",
            got.alt_m
        );
        // At the poles ERFA leaves x and y near 1e-9 m, where longitude
        // carries no information.
        if lat_rad.abs() < FRAC_PI_2 {
            assert!(
                lon_gap(got.lon_rad, lon_rad).abs() < 2e-15,
                "lon at {lat_rad}"
            );
        }
    }
}

#[test]
fn lla_from_ecef_matches_erfas_inverse() {
    for &(x, y, z, lat_rad, lon_rad, alt_m) in ECEF_TO_GEODETIC {
        let r = Vector3::new(x, y, z);
        let got = lla_from_ecef(&r, &WGS84);
        // Every answer maps back to the point.
        let back = ecef_from_lla(&got, &WGS84);
        assert!(
            (back - r).norm() < 2e-15 * r.norm() + 1e-9,
            "round trip at {r:?}"
        );
        // ERFA's iteration is meant for points near the surface. Deep
        // inside it drifts: 3e-13 rad 600 km down, and 2.7e-4 rad (a
        // different point) 6200 km down; there the closed form is checked
        // against 40-digit arithmetic below.
        if alt_m.abs() < 1e5 {
            assert!((got.lat_rad - lat_rad).abs() < 2e-15, "lat at {r:?}");
            assert!(lon_gap(got.lon_rad, lon_rad).abs() < 2e-15, "lon at {r:?}");
            assert!(
                (got.alt_m - alt_m).abs() < 2e-15 * r.norm() + 1e-9,
                "alt at {r:?}"
            );
        }
    }
}

#[test]
fn deep_points_match_the_closed_form_to_its_rounding() {
    let got = lla_from_ecef(&Vector3::new(-2.0e6, 3.0e6, -4.5e6), &WGS84);
    // The closed form evaluated with 40 digits (mpmath).
    assert!((got.lat_rad - -0.898_918_402_171_061_2).abs() < 2e-16);
    assert!((got.alt_m - -598_802.765_946_496).abs() < 1e-9);
    let got = lla_from_ecef(&Vector3::new(1.0e5, 1.0e5, 1.0e5), &WGS84);
    assert!((got.lat_rad - 0.738_698_261_653_936_3).abs() < 2e-16);
    assert!((got.alt_m - -6_196_558.892_954_338).abs() < 1e-8);
}

/// The closed form needs `x² + y² + (1 - e²) z² > e⁴ a²`. Just inside,
/// even farther than `e² a` from the center, it is NaN rather than wrong;
/// just outside, it round-trips.
#[test]
fn near_the_center_is_nan_not_wrong() {
    for r in [
        Vector3::new(100.0, 0.0, 42_800.0),
        Vector3::new(30_200.0, 0.0, 30_200.0),
        Vector3::new(1_000.0, -2_000.0, 500.0),
    ] {
        let got = lla_from_ecef(&r, &WGS84);
        assert!(got.lat_rad.is_nan() && got.alt_m.is_nan(), "{r:?}: {got:?}");
    }
    for r in [
        Vector3::new(100.0, 0.0, 42_900.0),
        Vector3::new(30_400.0, 0.0, 30_400.0),
        Vector3::new(42_800.0, 0.0, 0.0),
    ] {
        let back = ecef_from_lla(&lla_from_ecef(&r, &WGS84), &WGS84);
        assert!((back - r).norm() < 1e-6, "{r:?}: {back:?}");
    }
}

#[test]
fn matches_published_benchmarks() {
    // EPSG Guidance Note 7-2 (IOGP 373-7-2), §2.2.1 example, to its 1 cm.
    let deg = |d: f64, m: f64, s: f64| d + m / 60.0 + s / 3600.0;
    let north_sea = lla(deg(53.0, 48.0, 33.82), deg(2.0, 7.0, 46.38), 73.0);
    let r = ecef_from_lla(&north_sea, &WGS84);
    assert!((r - Vector3::new(3_771_793.97, 140_253.34, 5_124_304.35)).amax() < 5e-3);

    // The C++ Vulcan's Vallado-style site and MathWorks' Paris example.
    let site = ecef_from_lla(&lla(39.007, -104.883, 2184.0), &WGS84) / 1000.0;
    assert!((site - Vector3::new(-1_275.121_9, -4_797.989_0, 3_994.295_6)).amax() < 5e-3);
    let paris = ecef_from_lla(&lla(48.8562, 2.3508, 67.4), &WGS84);
    assert!((paris - Vector3::new(4_201_000.0, 172_460.3, 4_780_100.0)).amax() < 5.0);
}

#[test]
fn handles_the_poles_and_the_equator() {
    let b = WGS84.b_m;
    assert_eq!(
        ecef_from_lla(&lla(0.0, 0.0, 0.0), &WGS84),
        Vector3::new(WGS84.a_m, 0.0, 0.0)
    );
    let pole = ecef_from_lla(&lla(90.0, 0.0, 0.0), &WGS84);
    assert!(pole.x.abs() < 1e-9 && pole.y == 0.0 && (pole.z - b).abs() < 1e-8);
    for (z, sign) in [(b + 1_000.0, 1.0), (-b - 1_000.0, -1.0)] {
        let got = lla_from_ecef(&Vector3::new(0.0, 0.0, z), &WGS84);
        assert_eq!(got.lat_rad, sign * FRAC_PI_2);
        assert_eq!(got.lon_rad, 0.0);
        assert!((got.alt_m - 1_000.0).abs() < 1e-8);
    }
    // On the equator: latitude exactly 0.
    let got = lla_from_ecef(&Vector3::new(0.0, WGS84.a_m + 5.0, 0.0), &WGS84);
    assert_eq!(got.lat_rad, 0.0);
    assert!((got.lon_rad - FRAC_PI_2).abs() < 1e-16);
    assert!((got.alt_m - 5.0).abs() < 1e-8);
}

#[test]
fn is_spherical_on_a_sphere() {
    let p = lla(37.0, -122.0, 500.0);
    let r = ecef_from_lla(&p, &SPHERICAL);
    let s = spherical_from_ecef(&r);
    assert!((s.lat_gc_rad - p.lat_rad).abs() < 1e-15);
    assert!((s.radius_m - (SPHERICAL.a_m + 500.0)).abs() < 1e-8);
}

#[test]
fn converts_spherical_coordinates() {
    for &(lat_rad, lon_rad, alt_m, ..) in GEODETIC_TO_ECEF.iter().step_by(7) {
        let r = ecef_from_lla(
            &Lla {
                lat_rad,
                lon_rad,
                alt_m,
            },
            &WGS84,
        );
        let s = spherical_from_ecef(&r);
        assert!((s.radius_m - r.norm()).abs() < 1e-15 * r.norm());
        let back = ecef_from_spherical(&s);
        assert!((back - r).norm() < 1e-15 * r.norm() + 1e-9);
        // On the surface, its latitude is the geocentric latitude.
        let surface = ecef_from_lla(
            &Lla {
                lat_rad,
                lon_rad,
                alt_m: 0.0,
            },
            &WGS84,
        );
        let lat_gc = spherical_from_ecef(&surface).lat_gc_rad;
        assert!((geocentric_latitude_rad(lat_rad, &WGS84) - lat_gc).abs() < 1e-15);
        assert!((geodetic_latitude_rad(lat_gc, &WGS84) - lat_rad).abs() < 1e-15);
    }
    let axis = spherical_from_ecef(&Vector3::new(0.0, 0.0, -7.0e6));
    assert_eq!(
        axis,
        Spherical {
            lat_gc_rad: -FRAC_PI_2,
            lon_rad: 0.0,
            radius_m: 7.0e6
        }
    );
}

#[test]
fn latitudes_differ_most_at_45_degrees() {
    // The geodetic-geocentric difference peaks at 11.5' (0.1924°) near 45°.
    let gap = |deg: f64| deg - geocentric_latitude_rad(deg.to_radians(), &WGS84).to_degrees();
    assert!((gap(45.0) - 0.192_4).abs() < 1e-4);
    assert!(gap(30.0) < gap(45.0) && gap(60.0) < gap(45.0));
    assert_eq!(geocentric_latitude_rad(FRAC_PI_2, &WGS84), FRAC_PI_2);
    assert_eq!(geodetic_latitude_rad(-FRAC_PI_2, &WGS84), -FRAC_PI_2);
}

#[test]
fn radii_of_curvature() {
    let (a, e2) = (WGS84.a_m, WGS84.e2);
    // N: a on the equator, a² / b at the poles; M: b² / a and a² / b.
    assert_eq!(prime_vertical_radius_m(0.0, &WGS84), a);
    assert!((meridian_radius_m(0.0, &WGS84) - a * (1.0 - e2)).abs() < 1e-8);
    let polar = a * a / WGS84.b_m;
    assert!((prime_vertical_radius_m(FRAC_PI_2, &WGS84) - polar).abs() < 1e-8);
    assert!((meridian_radius_m(FRAC_PI_2, &WGS84) - polar).abs() < 1e-8);
    for deg in [-80.0_f64, -20.0, 10.0, 55.0] {
        let lat = deg.to_radians();
        assert!(meridian_radius_m(lat, &WGS84) < prime_vertical_radius_m(lat, &WGS84));
    }
}

#[test]
fn traces_with_derivatives() {
    let m = model!(|x| {
        let p = lla_from_ecef(&Vector3::new(x[0], x[1], x[2]), &WGS84);
        let r = ecef_from_lla(
            &Lla {
                lat_rad: x[3],
                lon_rad: x[4],
                alt_m: x[5],
            },
            &WGS84,
        );
        let s = spherical_from_ecef(&Vector3::new(x[0], x[1], x[2]));
        let back = ecef_from_spherical(&s);
        vec![
            p.lat_rad,
            p.lon_rad,
            p.alt_m / 1e6,
            r.x / 1e6,
            r.y / 1e6,
            r.z / 1e6,
            s.lat_gc_rad,
            s.radius_m / 1e6,
            back.x / 1e6,
            geocentric_latitude_rad(x[3], &WGS84),
            geodetic_latitude_rad(x[3], &WGS84),
            prime_vertical_radius_m(x[3], &WGS84) / 1e6,
            meridian_radius_m(x[3], &WGS84) / 1e6,
        ]
    });
    let points: [&[f64]; 4] = [
        &[3_771_793.97, 140_253.34, 5_124_304.35, 0.9, 0.04, 73.0],
        &[-2.0e6, 3.0e6, -4.5e6, -0.4, 2.5, -1.0e4],
        &[4.2e7, 1.0e3, 1.0e5, 0.0, -3.0, 3.6e7],
        // Near the pole: 10 m off the axis.
        &[6.0, 8.0, 6.36e6, 1.57, 0.0, 1.0],
    ];
    assert_differentiable(&m, &points, &Options::default());
}

#[test]
fn has_finite_derivatives_on_the_polar_axis() {
    let f = Function::trace("lla", &[("r", 3)], &["lla"], |x| {
        let p = lla_from_ecef(&Vector3::new(x[0][0], x[0][1], x[0][2]), &WGS84);
        let s = spherical_from_ecef(&Vector3::new(x[0][0], x[0][1], x[0][2]));
        vec![vec![
            p.lat_rad,
            p.lon_rad,
            p.alt_m,
            s.lat_gc_rad,
            s.lon_rad,
            s.radius_m,
        ]]
    })
    .unwrap();
    let j = f
        .jacobian(0, 0)
        .unwrap()
        .eval(&[&[0.0, 0.0, 6.4e6]])
        .unwrap()[0]
        .clone();
    assert!(
        j.as_slice().iter().all(|v| v.is_finite()),
        "{:?}",
        j.as_slice()
    );
}
