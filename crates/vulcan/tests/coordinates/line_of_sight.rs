//! Line-of-sight geometry: the C++ Vulcan's cases, closed-form checks, and
//! traced against native.

#![allow(clippy::float_cmp)] // Flags, zeros and exact crossings compare exactly.

use core::f64::consts::{FRAC_PI_2, FRAC_PI_4, PI};

use atlas::linalg::Vector3;
use mercury::model;
use mercury::testing::{Options, assert_differentiable};
use vulcan::earth::{SPHERICAL, WGS84};
use vulcan::geodetic::{Lla, ecef_from_lla, lla_from_ecef};
use vulcan::line_of_sight::{
    earth_clearance, ground_track_ecef_m, ground_track_point, horizon_arc_m, horizon_range_m,
    los_angles_rad, los_rates_radps, off_axis_angle_rad, point_in_cone, project_onto_plane,
    ray_ellipsoid_crossing, ray_plane_crossing, ray_sphere_crossing,
};

const fn v(x: f64, y: f64, z: f64) -> Vector3<f64> {
    Vector3::new(x, y, z)
}

// The C++ Vulcan's tests (tests/geometry/test_geometry.cpp and
// tests/geodetic/test_geodetic_utils.cpp).

#[test]
fn los_angles_from_the_cpp_suite() {
    let cases = [
        (v(10.0, 0.0, 0.0), 0.0, 0.0),
        (v(0.0, 10.0, 0.0), FRAC_PI_2, 0.0),
        (v(0.0, -10.0, 0.0), -FRAC_PI_2, 0.0),
        (v(10.0, 0.0, -10.0), 0.0, FRAC_PI_4),
        (v(10.0, 0.0, 10.0), 0.0, -FRAC_PI_4),
        (v(10.0, 10.0, 0.0), FRAC_PI_4, 0.0),
        (v(0.0, 0.0, 0.0), 0.0, 0.0),
    ];
    for (r, az, el) in cases {
        let (a, e) = los_angles_rad(&r);
        assert!((a - az).abs() < 1e-15 && (e - el).abs() < 1e-15, "{r:?}");
    }
    // Straight up: elevation π/2, azimuth 0 by convention.
    assert_eq!(los_angles_rad(&v(0.0, 0.0, -5.0)), (0.0, FRAC_PI_2));
}

#[test]
fn los_rates_from_the_cpp_suite() {
    // 1 m/s across a 10 m line of sight turns it at 0.1 rad/s.
    let (az, el) = los_rates_radps(&v(10.0, 0.0, 0.0), &v(0.0, 1.0, 0.0));
    assert!((az - 0.1).abs() < 1e-15 && el.abs() < 1e-15);
    let (az, el) = los_rates_radps(&v(10.0, 0.0, 0.0), &v(0.0, 0.0, -1.0));
    assert!(az.abs() < 1e-15 && (el - 0.1).abs() < 1e-15);
    // Undefined angles have zero rates.
    assert_eq!(
        los_rates_radps(&v(0.0, 0.0, 0.0), &v(1.0, 2.0, 3.0)),
        (0.0, 0.0)
    );
    assert_eq!(
        los_rates_radps(&v(0.0, 0.0, -3.0), &v(1.0, 2.0, 3.0)).0,
        0.0
    );
}

#[test]
fn los_rates_are_the_derivatives_of_the_angles() {
    let (r, rate) = (v(120.0, -45.0, -30.0), v(-3.0, 7.0, 2.0));
    let h = 1e-6;
    let (a1, e1) = los_angles_rad(&(r + rate * h));
    let (a0, e0) = los_angles_rad(&(r - rate * h));
    let (az, el) = los_rates_radps(&r, &rate);
    assert!((az - (a1 - a0) / (2.0 * h)).abs() < 1e-9);
    assert!((el - (e1 - e0) / (2.0 * h)).abs() < 1e-9);
}

#[test]
fn ray_sphere_from_the_cpp_suite() {
    let o = v(0.0, 0.0, 0.0);
    let x = v(1.0, 0.0, 0.0);
    // A direct hit 10 m out on a sphere of 2 m enters at 8 and leaves at 12.
    let hit = ray_sphere_crossing(&o, &x, &v(10.0, 0.0, 0.0), 2.0);
    assert_eq!((hit.hit, hit.entry_m, hit.exit_m), (1.0, 8.0, 12.0));
    assert_eq!(hit.first_m(), Some(8.0));
    // Offset by 10 m: a miss.
    assert_eq!(
        ray_sphere_crossing(&o, &x, &v(10.0, 10.0, 0.0), 2.0).first_m(),
        None
    );
    // From inside, the first crossing ahead is the exit.
    assert_eq!(ray_sphere_crossing(&o, &x, &o, 10.0).first_m(), Some(10.0));
    // Grazing: both crossings at the tangent point.
    assert_eq!(
        ray_sphere_crossing(&o, &x, &v(10.0, 2.0, 0.0), 2.0).first_m(),
        Some(10.0)
    );
    // Behind the origin: the line meets it, the ray does not.
    assert_eq!(
        ray_sphere_crossing(&o, &x, &v(-10.0, 0.0, 0.0), 2.0).first_m(),
        None
    );
    // The direction need not be a unit vector.
    let hit = ray_sphere_crossing(&o, &v(5.0, 0.0, 0.0), &v(10.0, 0.0, 0.0), 2.0);
    assert_eq!(hit.first_m(), Some(8.0));
}

#[test]
fn ray_plane_from_the_cpp_suite() {
    let o = v(0.0, 0.0, 0.0);
    let n = v(1.0, 0.0, 0.0);
    let p = v(5.0, 0.0, 0.0);
    assert_eq!(
        ray_plane_crossing(&o, &v(1.0, 0.0, 0.0), &n, &p).distance_m(),
        Some(5.0)
    );
    let t = ray_plane_crossing(&o, &v(1.0, 1.0, 0.0), &n, &p)
        .distance_m()
        .unwrap();
    assert!((t - 5.0 * 2.0_f64.sqrt()).abs() < 1e-14);
    assert_eq!(
        ray_plane_crossing(&o, &v(0.0, 1.0, 0.0), &n, &p).distance_m(),
        None
    );
    assert_eq!(
        ray_plane_crossing(&o, &v(-1.0, 0.0, 0.0), &n, &p).distance_m(),
        None
    );
}

#[test]
fn cones_from_the_cpp_suite() {
    let apex = v(0.0, 0.0, 0.0);
    let axis = v(1.0, 0.0, 0.0);
    let half = 30.0_f64.to_radians();
    assert_eq!(point_in_cone(&v(10.0, 1.0, 0.0), &apex, &axis, half), 1.0);
    assert_eq!(point_in_cone(&v(1.0, 10.0, 0.0), &apex, &axis, half), 0.0);
    assert_eq!(
        point_in_cone(&v(10.0, 5.0, 0.0), &apex, &axis, 0.5_f64.atan()),
        1.0
    );
    assert_eq!(point_in_cone(&apex, &apex, &axis, half), 1.0);
    // The angle off the axis keeps its digits at both ends.
    assert!((off_axis_angle_rad(&v(1.0, 1e-9, 0.0), &apex, &axis) - 1e-9).abs() < 1e-24);
    assert!((off_axis_angle_rad(&v(-1.0, 1e-9, 0.0), &apex, &axis) - (PI - 1e-9)).abs() < 1e-15);
}

#[test]
fn projections_from_the_cpp_suite() {
    let p = project_onto_plane(&v(1.0, 2.0, 3.0), &v(0.0, 0.0, 1.0), &v(0.0, 0.0, 0.0));
    assert_eq!(p, v(1.0, 2.0, 0.0));
    let p = project_onto_plane(&v(1.0, 2.0, 3.0), &v(0.0, 0.0, 2.0), &v(0.0, 0.0, 5.0));
    assert_eq!(p, v(1.0, 2.0, 5.0));
    let p = project_onto_plane(&v(1.0, 0.0, 0.0), &v(1.0, 1.0, 0.0), &v(0.0, 0.0, 0.0));
    assert!((p - v(0.5, -0.5, 0.0)).amax() < 1e-15);
}

#[test]
fn ground_track_from_the_cpp_suite() {
    let above = Lla {
        lat_rad: 0.6,
        lon_rad: -1.2,
        alt_m: 4.0e5,
    };
    let r = ecef_from_lla(&above, &WGS84);
    let g = ground_track_point(&r, &WGS84);
    assert!((g.lat_rad - 0.6).abs() < 1e-15 && (g.lon_rad + 1.2).abs() < 1e-15);
    assert_eq!(g.alt_m, 0.0);
    let ground = ground_track_ecef_m(&r, &WGS84);
    assert!(lla_from_ecef(&ground, &WGS84).alt_m.abs() < 1e-8);
    // The point under it lies along the ellipsoid normal: 400 km below.
    assert!(((r - ground).norm() - 4.0e5).abs() < 1e-8);
}

#[test]
fn horizons_from_the_cpp_suite() {
    let r = WGS84.mean_radius_m();
    assert_eq!(horizon_range_m(0.0, r), 0.0);
    assert_eq!(horizon_range_m(-10.0, r), 0.0);
    assert!((horizon_range_m(10e3, r) - 357e3).abs() < 5e3);
    assert!((horizon_range_m(400e3, r) - 2294e3).abs() < 50e3);
    // The arc is R acos(R / (R + h)), a little shorter than the range.
    for h in [1.0, 10e3, 400e3, 3.6e7] {
        let arc = horizon_arc_m(h, r);
        assert!((arc - r * (r / (r + h)).acos()).abs() < 1e-6 * arc);
        assert!(arc < horizon_range_m(h, r));
    }
    // At 1 mm the arc keeps its digits: with x = h/R it is √(2Rh) (1 −
    // 5x/12) to first order in x.
    let h = 1e-3;
    let series = (2.0 * r * h).sqrt() * (1.0 - 5.0 * h / (12.0 * r));
    assert!((horizon_arc_m(h, r) - series).abs() < 1e-14 * series);
}

#[test]
fn blockage_from_the_cpp_suite() {
    let ecef = |lat_deg: f64, lon_deg: f64, alt_m: f64| {
        ecef_from_lla(
            &Lla {
                lat_rad: lat_deg.to_radians(),
                lon_rad: lon_deg.to_radians(),
                alt_m,
            },
            &WGS84,
        )
    };
    // 110 m apart at 100 m: in view.
    assert!(earth_clearance(&ecef(0.0, 0.0, 100.0), &ecef(0.0, 0.001, 100.0), &WGS84) > 0.0);
    // 556 km apart at sea level: blocked.
    assert!(earth_clearance(&ecef(0.0, 0.0, 0.0), &ecef(0.0, 5.0, 0.0), &WGS84) < 0.0);
    // From 30 km the horizon is 618 km of arc away: a ship at 556 km is in
    // view, one at 778 km is not.
    let balloon = ecef(0.0, 0.0, 30e3);
    assert!(earth_clearance(&balloon, &ecef(0.0, 5.0, 0.0), &WGS84) >= 0.0);
    assert!(earth_clearance(&balloon, &ecef(0.0, 7.0, 0.0), &WGS84) < 0.0);
    // The same point sees itself.
    let p = ecef(10.0, 20.0, 5.0);
    assert!(earth_clearance(&p, &p, &WGS84) > 0.0);
}

#[test]
fn blockage_switches_at_the_horizon() {
    // On a sphere, a target on the surface is in view exactly within the
    // observer's horizon arc.
    let r = SPHERICAL.a_m;
    let h = 10e3;
    let arc = horizon_arc_m(h, r) / r;
    let observer = v(r + h, 0.0, 0.0);
    let at = |angle: f64| v(r * angle.cos(), r * angle.sin(), 0.0);
    assert!(earth_clearance(&observer, &at(arc * 0.999), &SPHERICAL) >= 0.0);
    assert!(earth_clearance(&observer, &at(arc * 1.001), &SPHERICAL) < 0.0);
}

#[test]
fn ray_ellipsoid_from_the_cpp_suite() {
    let above = v(WGS84.a_m + 100e3, 0.0, 0.0);
    // Straight down: in at 100 km, out the far side.
    let down = ray_ellipsoid_crossing(&above, &v(-1.0, 0.0, 0.0), &WGS84);
    assert_eq!(down.hit, 1.0);
    assert!((down.entry_m - 100e3).abs() < 1e-8);
    assert!((down.exit_m - (100e3 + 2.0 * WGS84.a_m)).abs() < 1e-8);
    // Straight up: both crossings behind.
    let up = ray_ellipsoid_crossing(&above, &v(1.0, 0.0, 0.0), &WGS84);
    assert_eq!(up.first_m(), None);
    assert!(up.entry_m < 0.0);
    // East from 1 km up: the ray clears the Earth (the C++ reported a hit).
    let east = ray_ellipsoid_crossing(&v(WGS84.a_m + 1e3, 0.0, 0.0), &v(0.0, 1.0, 0.0), &WGS84);
    assert_eq!(east.first_m(), None);
    // Down the polar axis meets the pole at b.
    let pole = ray_ellipsoid_crossing(&v(0.0, 0.0, 1e7), &v(0.0, 0.0, -1.0), &WGS84);
    assert!((pole.first_m().unwrap() - (1e7 - WGS84.b_m)).abs() < 1e-8);
}

#[test]
fn zero_directions_and_axes_are_refused() {
    let o = v(WGS84.a_m + 1e5, 0.0, 0.0);
    let zero = v(0.0, 0.0, 0.0);
    // A ray with no direction hits nothing, even aimed at a sphere that
    // a +x ray would meet.
    assert_eq!(
        ray_sphere_crossing(&o, &zero, &v(2.0 * WGS84.a_m, 0.0, 0.0), 1e3).hit,
        0.0
    );
    assert_eq!(ray_sphere_crossing(&o, &zero, &zero, WGS84.a_m).hit, 0.0);
    assert_eq!(ray_ellipsoid_crossing(&o, &zero, &WGS84).hit, 0.0);
    let x = v(1.0, 0.0, 0.0);
    assert_eq!(ray_plane_crossing(&o, &zero, &x, &(o * 2.0)).hit, 0.0);
    assert_eq!(ray_plane_crossing(&o, &x, &zero, &(o * 2.0)).hit, 0.0);
    // A cone with no axis holds only its apex.
    assert_eq!(off_axis_angle_rad(&x, &zero, &zero), PI);
    assert_eq!(point_in_cone(&x, &zero, &zero, 3.0), 0.0);
    assert_eq!(point_in_cone(&zero, &zero, &zero, 0.1), 1.0);
    // A plane with no normal leaves the point alone.
    assert_eq!(project_onto_plane(&o, &zero, &zero), o);
}

#[test]
fn ray_ellipsoid_lands_on_the_surface() {
    let origin = v(7.0e6, -2.0e6, 3.0e6);
    let direction = v(-0.8, 0.25, -0.3);
    let t = ray_ellipsoid_crossing(&origin, &direction, &WGS84)
        .first_m()
        .unwrap();
    let point = origin + direction.normalize() * t;
    assert!(lla_from_ecef(&point, &WGS84).alt_m.abs() < 1e-7);
}

// Traced against native, with finite-difference Jacobians.

#[test]
fn angles_and_rates_trace() {
    let m = model!(|x| {
        let r = Vector3::new(x[0], x[1], x[2]);
        let w = Vector3::new(x[3], x[4], x[5]);
        let (az, el) = los_angles_rad(&r);
        let (daz, del) = los_rates_radps(&r, &w);
        vec![az, el, daz, del]
    });
    let points: [&[f64]; 2] = [
        &[120.0, -45.0, -30.0, -3.0, 7.0, 2.0],
        &[-5.0, 2.0, 9.0, 1.0, 1.0, -4.0],
    ];
    assert_differentiable(&m, &points, &Options::default());
}

#[test]
fn crossings_trace() {
    let m = model!(|x| {
        let o = Vector3::new(x[0], x[1], x[2]);
        let d = Vector3::new(x[3], x[4], x[5]);
        let s = ray_sphere_crossing(
            &o,
            &d,
            &Vector3::new(T::from(1e6), T::zero(), T::zero()),
            x[6],
        );
        let p = ray_plane_crossing(
            &o,
            &d,
            &Vector3::new(T::one(), T::from(0.2), T::zero()),
            &Vector3::new(T::from(2e6), T::zero(), T::zero()),
        );
        let e = ray_ellipsoid_crossing(&o, &d, &WGS84);
        vec![
            s.entry_m,
            s.exit_m,
            p.t_m,
            e.entry_m,
            e.exit_m,
            e.first_crossing_m(),
        ]
    });
    let points: [&[f64]; 2] = [
        &[8.0e6, 1.0e5, -2.0e5, -1.0, 0.02, 0.01, 3.0e5],
        &[-1.0e5, 2.0e5, 1.0e5, 0.9, -0.1, 0.05, 4.0e5],
    ];
    assert_differentiable(&m, &points, &Options::default());
}

#[test]
fn cones_projections_horizons_and_blockage_trace() {
    let m = model!(|x| {
        let p = Vector3::new(x[0], x[1], x[2]);
        let q = Vector3::new(x[3], x[4], x[5]);
        let axis = Vector3::new(T::one(), T::from(0.1), T::from(-0.2));
        let proj = project_onto_plane(&p, &axis, &q);
        let g = ground_track_ecef_m(&p, &WGS84);
        vec![
            off_axis_angle_rad(&p, &q, &axis),
            proj.x,
            proj.y,
            proj.z,
            g.x,
            g.z,
            horizon_range_m(x[6], 6.371e6),
            horizon_arc_m(x[6], 6.371e6),
            earth_clearance(&p, &q, &WGS84),
        ]
    });
    let points: [&[f64]; 2] = [
        &[6.9e6, 1.0e5, 2.0e5, 5.0e6, -4.0e6, 1.0e6, 1.0e4],
        &[1.0e6, -7.0e6, 1.0e6, 3.0e6, 5.0e6, -2.0e6, 4.0e5],
    ];
    assert_differentiable(&m, &points, &Options::default());
}
