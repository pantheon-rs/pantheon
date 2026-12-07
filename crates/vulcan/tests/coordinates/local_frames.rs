//! Local frames: axes, handedness, round trips, and the C++ Vulcan's cases.

use core::f64::consts::FRAC_PI_2;

use atlas::linalg::{Matrix3, Vector3};
use mercury::model;
use mercury::testing::{Options, assert_differentiable};
use vulcan::earth::WGS84;
use vulcan::geodetic::{Lla, ecef_from_lla, geocentric_latitude_rad};
use vulcan::local_frames::{
    cda_from_ecef_m, dcm_cda_from_ned, dcm_enu_from_ecef, dcm_enu_from_ecef_at, dcm_enu_from_ned,
    dcm_geocentric_ned_from_ecef_at, dcm_ned_from_ecef, dcm_ned_from_ecef_at, dcm_rail_from_ned,
    ecef_from_cda_m, ecef_from_enu_m, ecef_from_ned_m, enu_from_ecef_m, ned_from_ecef_m,
};

fn assert_rotation(name: &str, c: &Matrix3<f64>) {
    assert!(
        (c * c.transpose() - Matrix3::identity()).amax() < 1e-15,
        "{name} orthonormal"
    );
    assert!((c.determinant() - 1.0).abs() < 1e-15, "{name} right-handed");
}

const fn rad(deg: f64) -> f64 {
    deg.to_radians()
}

#[test]
fn every_frame_is_a_rotation() {
    for (lat, lon, angle) in [(0.0, 0.0, 0.0), (37.0, -122.0, 30.0), (-89.0, 170.0, 200.0)] {
        assert_rotation("ned", &dcm_ned_from_ecef(rad(lat), rad(lon)));
        assert_rotation("enu", &dcm_enu_from_ecef(rad(lat), rad(lon)));
        assert_rotation("rail", &dcm_rail_from_ned(rad(angle), rad(lat)));
        assert_rotation("cda", &dcm_cda_from_ned(rad(angle)));
    }
    assert_rotation("enu from ned", &dcm_enu_from_ned());
}

#[test]
fn ned_and_enu_axes_at_the_equator_and_pole() {
    // At 0°, 0°: north is ECEF z, east is y, down is -x.
    let c = dcm_ned_from_ecef(0.0, 0.0);
    assert!((c - Matrix3::new(0.0, 0.0, 1.0, 0.0, 1.0, 0.0, -1.0, 0.0, 0.0)).amax() < 1e-16);
    let e = dcm_enu_from_ecef(0.0, 0.0);
    assert!((e - Matrix3::new(0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0)).amax() < 1e-16);
    // At the north pole on the prime meridian: north is -x, down is -z.
    let p = dcm_ned_from_ecef(FRAC_PI_2, 0.0);
    assert!((p.row(0).transpose() - Vector3::new(-1.0, 0.0, 0.0)).amax() < 1e-16);
    assert!((p.row(2).transpose() - Vector3::new(0.0, 0.0, -1.0)).amax() < 1e-16);
}

#[test]
fn frames_at_a_point_use_its_latitude() {
    let origin = Lla {
        lat_rad: rad(52.0),
        lon_rad: rad(13.4),
        alt_m: 300.0,
    };
    let r = ecef_from_lla(&origin, &WGS84);
    let at = dcm_ned_from_ecef_at(&r, &WGS84);
    assert!((at - dcm_ned_from_ecef(origin.lat_rad, origin.lon_rad)).amax() < 1e-15);
    let enu = dcm_enu_from_ecef_at(&r, &WGS84);
    assert!((enu - dcm_enu_from_ned::<f64>() * at).amax() < 1e-15);
    // Geocentric down points at the center; it is tilted from NED by the
    // latitude difference, about the east axis.
    let gc = dcm_geocentric_ned_from_ecef_at(&r);
    assert!((gc.row(2).transpose() + r.normalize()).amax() < 1e-15);
    let tilt = (gc.row(2).dot(&at.row(2))).acos();
    let surface_gap = origin.lat_rad - geocentric_latitude_rad(origin.lat_rad, &WGS84);
    assert!(
        (tilt - surface_gap).abs() < 1e-6,
        "{tilt} against {surface_gap}"
    );
}

#[test]
fn rail_and_cda_axes() {
    // A level rail along north is NED itself; straight up, it points up.
    assert!((dcm_rail_from_ned(0.0, 0.0) - Matrix3::identity()).amax() < 1e-16);
    let up = dcm_rail_from_ned(rad(30.0), FRAC_PI_2);
    assert!((up.row(0).transpose() - Vector3::new(0.0, 0.0, -1.0)).amax() < 1e-16);
    // An eastward rail at 80°: horizontal part east, right is south.
    let east = dcm_rail_from_ned(FRAC_PI_2, rad(80.0));
    assert!((east.row(1).transpose() - Vector3::new(-1.0, 0.0, 0.0)).amax() < 1e-16);
    // Bearing 0: cross-range east, down-range north, altitude up. The C++
    // Vulcan put down-range first, a left-handed triad.
    let c = dcm_cda_from_ned(0.0);
    assert!((c - Matrix3::new(0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, -1.0)).amax() < 1e-16);
}

#[test]
fn positions_round_trip() {
    let origin = Lla {
        lat_rad: rad(28.5),
        lon_rad: rad(-80.6),
        alt_m: 3.0,
    };
    let r0 = ecef_from_lla(&origin, &WGS84);
    // 100 m straight up the normal is 100 m up in NED and ENU.
    let up = ecef_from_lla(
        &Lla {
            alt_m: 103.0,
            ..origin
        },
        &WGS84,
    );
    assert!((ned_from_ecef_m(&up, &origin, &WGS84) - Vector3::new(0.0, 0.0, -100.0)).amax() < 1e-8);
    assert!((enu_from_ecef_m(&up, &origin, &WGS84) - Vector3::new(0.0, 0.0, 100.0)).amax() < 1e-8);
    let r = r0 + Vector3::new(1_234.5, -987.6, 2_000.0);
    let ned = ned_from_ecef_m(&r, &origin, &WGS84);
    assert!((ecef_from_ned_m(&ned, &origin, &WGS84) - r).amax() < 1e-8);
    let enu = enu_from_ecef_m(&r, &origin, &WGS84);
    assert!((enu - Vector3::new(ned.y, ned.x, -ned.z)).amax() < 1e-10);
    assert!((ecef_from_enu_m(&enu, &origin, &WGS84) - r).amax() < 1e-8);
    let bearing = rad(110.0);
    let cda = cda_from_ecef_m(&r, &origin, bearing, &WGS84);
    assert!((ecef_from_cda_m(&cda, &origin, bearing, &WGS84) - r).amax() < 1e-8);
    // Down-range along the bearing is its north-east projection.
    let along = ned.x * bearing.cos() + ned.y * bearing.sin();
    assert!((cda.y - along).abs() < 1e-9);
    assert!((cda.z + ned.z).abs() < 1e-9);
}

#[test]
fn traces_with_derivatives() {
    let m = model!(|x| {
        let origin = Lla {
            lat_rad: x[0],
            lon_rad: x[1],
            alt_m: x[2],
        };
        let r = Vector3::new(x[3], x[4], x[5]);
        let mut out: Vec<_> = dcm_ned_from_ecef(x[0], x[1]).iter().copied().collect();
        out.extend(dcm_enu_from_ecef(x[0], x[1]).iter().copied());
        out.extend(dcm_rail_from_ned(x[6], x[7]).iter().copied());
        out.extend(dcm_cda_from_ned(x[6]).iter().copied());
        out.extend(dcm_ned_from_ecef_at(&r, &WGS84).iter().copied());
        out.extend(dcm_enu_from_ecef_at(&r, &WGS84).iter().copied());
        out.extend(dcm_geocentric_ned_from_ecef_at(&r).iter().copied());
        for v in [
            ned_from_ecef_m(&r, &origin, &WGS84),
            enu_from_ecef_m(&r, &origin, &WGS84),
            cda_from_ecef_m(&r, &origin, x[6], &WGS84),
            ecef_from_ned_m(&r.map(|v| v * 1e-3), &origin, &WGS84),
            ecef_from_enu_m(&r.map(|v| v * 1e-3), &origin, &WGS84),
            ecef_from_cda_m(&r.map(|v| v * 1e-3), &origin, x[6], &WGS84),
        ] {
            out.extend(v.iter().map(|&e| e / 1e6));
        }
        out
    });
    let points: [&[f64]; 2] = [
        &[0.5, -1.4, 10.0, 1.2e6, -5.6e6, 3.0e6, 1.9, 1.4],
        &[-0.9, 2.8, -50.0, -4.0e6, 1.5e6, -4.6e6, 0.3, 0.2],
    ];
    assert_differentiable(&m, &points, &Options::default());
}
