//! Frame kinematics: the transport rate against the geometry of the NED
//! frame, inertial velocity, fictitious accelerations, and the C++
//! Vulcan's cases.

#![allow(clippy::float_cmp)] // Exact cases compare exactly.

use atlas::linalg::Vector3;
use atlas::rotation::{Axis, rotation_matrix_3d};
use mercury::testing::{Options, assert_differentiable};
use mercury::{Function, model};
use vulcan::earth::WGS84;
use vulcan::frame_kinematics::{
    centrifugal_mps2, coriolis_mps2, earth_rate_ecef_radps, earth_rate_ned_radps,
    ecef_velocity_mps, eci_velocity_mps, inertial_velocity_ecef_mps, ned_rate_inertial_radps,
    range_m, range_rate_mps, transport_rate_ned_radps,
};
use vulcan::geodetic::{Lla, ecef_from_lla, lla_from_ecef, meridian_radius_m};
use vulcan::local_frames::dcm_ned_from_ecef;

#[test]
fn transport_rate_is_the_turning_of_the_ned_frame() {
    // Move a point along v_ned for a short time and watch NED turn:
    // Ċ_ned←ecef = -[ω_en×] C, so ω_en is the axial vector of -Ċ Cᵀ.
    let lla = Lla {
        lat_rad: 0.7,
        lon_rad: -1.2,
        alt_m: 9_000.0,
    };
    let v_ned = Vector3::new(180.0, -95.0, 4.0);
    let c = dcm_ned_from_ecef(lla.lat_rad, lla.lon_rad);
    let r = ecef_from_lla(&lla, &WGS84);
    let dt = 1e-2;
    let step = |t: f64| {
        let p = lla_from_ecef(&(r + c.transpose() * v_ned * t), &WGS84);
        dcm_ned_from_ecef(p.lat_rad, p.lon_rad)
    };
    let c_dot = (step(dt) - step(-dt)) / (2.0 * dt);
    let w = -(c_dot * c.transpose());
    let omega = Vector3::new(
        w[(2, 1)] - w[(1, 2)],
        w[(0, 2)] - w[(2, 0)],
        w[(1, 0)] - w[(0, 1)],
    ) / 2.0;
    let want = transport_rate_ned_radps(&v_ned, lla.lat_rad, lla.alt_m, &WGS84);
    assert!((omega - want).amax() < 1e-11, "{omega} against {want}");
}

#[test]
fn transport_rate_at_the_equator_moving_north() {
    // Moving north turns NED about east, by -v_n / (M + h). The C++
    // Vulcan put this on the north axis.
    let w = transport_rate_ned_radps(&Vector3::new(100.0, 0.0, 0.0), 0.0, 0.0, &WGS84);
    let m = meridian_radius_m(0.0, &WGS84);
    assert!((w - Vector3::new(0.0, -100.0 / m, 0.0)).amax() < 1e-18);
    // At rest, NED turns with the Earth: (ω, 0, 0) on the equator.
    let at_rest = ned_rate_inertial_radps(&Vector3::zeros(), 0.0, 0.0, &WGS84);
    assert!((at_rest - Vector3::new(WGS84.omega_radps, 0.0, 0.0)).amax() < 1e-20);
    // The Earth's rate in NED is the ECEF rate rotated.
    let lat = 0.9;
    let rotated = dcm_ned_from_ecef(lat, 0.4) * earth_rate_ecef_radps::<f64>(&WGS84);
    assert!((earth_rate_ned_radps(lat, &WGS84) - rotated).amax() < 1e-20);
}

#[test]
fn velocity_round_trips_through_inertial() {
    let r = Vector3::new(4.2e6, -1.1e6, 4.6e6);
    let v = Vector3::new(120.0, 35.0, -60.0);
    let c = rotation_matrix_3d(Axis::Z, 1.234);
    let v_eci = eci_velocity_mps(&c, &r, &v, &WGS84);
    assert!((v_eci - c * inertial_velocity_ecef_mps(&r, &v, &WGS84)).amax() < 1e-12);
    let back = ecef_velocity_mps(&c, &(c * r), &v_eci, &WGS84);
    assert!((back - v).amax() < 1e-11);
    // The C++ benchmarks: at rest on the equator, ω a east; at the pole, 0.
    let equator = inertial_velocity_ecef_mps(
        &Vector3::new(WGS84.a_m, 0.0, 0.0),
        &Vector3::zeros(),
        &WGS84,
    );
    assert!((equator - Vector3::new(0.0, WGS84.omega_radps * WGS84.a_m, 0.0)).amax() < 1e-9);
    let pole = inertial_velocity_ecef_mps(
        &Vector3::new(0.0, 0.0, WGS84.b_m),
        &Vector3::zeros(),
        &WGS84,
    );
    assert_eq!(pole, Vector3::zeros());
}

#[test]
fn fictitious_accelerations_port_the_cpp_cases() {
    let w = WGS84.omega_radps;
    // 1 km/s east on the equator: Coriolis -2ω × v points out, +x.
    let a = coriolis_mps2(&Vector3::new(0.0, 1_000.0, 0.0), &WGS84);
    assert!((a - Vector3::new(2.0 * w * 1_000.0, 0.0, 0.0)).amax() < 1e-15);
    // Centrifugal on the equator: ω² a outward, none along the axis.
    let a = centrifugal_mps2(&Vector3::new(WGS84.a_m, 0.0, 0.0), &WGS84);
    assert!((a - Vector3::new(w * w * WGS84.a_m, 0.0, 0.0)).amax() < 1e-15);
    let a = centrifugal_mps2(&Vector3::new(3.0e6, 4.0e6, 5.0e6), &WGS84);
    assert!((a - Vector3::new(3.0e6, 4.0e6, 0.0) * (w * w)).amax() < 1e-15);
}

#[test]
fn range_and_range_rate() {
    let o = Vector3::zeros();
    assert_eq!(range_m(&o, &Vector3::new(3.0, 4.0, 0.0)), 5.0);
    let target = Vector3::new(100.0, 0.0, 0.0);
    assert_eq!(
        range_rate_mps(&target, &Vector3::new(-10.0, 0.0, 0.0), &o, &o),
        -10.0
    );
    assert_eq!(
        range_rate_mps(&target, &Vector3::new(10.0, 0.0, 0.0), &o, &o),
        10.0
    );
    // A crossing target neither opens nor closes.
    assert_eq!(
        range_rate_mps(&target, &Vector3::new(0.0, 7.0, 0.0), &o, &o),
        0.0
    );
    // Coincident: zero, not NaN.
    assert_eq!(
        range_rate_mps(&o, &Vector3::new(1.0, 2.0, 3.0), &o, &o),
        0.0
    );
}

#[test]
fn traces_with_derivatives() {
    let m = model!(|x| {
        let r = Vector3::new(x[0], x[1], x[2]);
        let v = Vector3::new(x[3], x[4], x[5]);
        let c = rotation_matrix_3d(Axis::Z, x[6]);
        let mut out: Vec<_> = inertial_velocity_ecef_mps(&r, &v, &WGS84)
            .iter()
            .copied()
            .collect();
        out.extend(eci_velocity_mps(&c, &r, &v, &WGS84).iter().copied());
        out.extend(ecef_velocity_mps(&c, &r, &v, &WGS84).iter().copied());
        out.extend(coriolis_mps2(&v, &WGS84).iter().map(|&a| a * 1e3));
        out.extend(centrifugal_mps2(&r, &WGS84).iter().copied());
        out.extend(
            transport_rate_ned_radps(&v, x[6], x[7], &WGS84)
                .iter()
                .map(|&w| w * 1e5),
        );
        out.extend(
            ned_rate_inertial_radps(&v, x[6], x[7], &WGS84)
                .iter()
                .map(|&w| w * 1e5),
        );
        out.extend(earth_rate_ned_radps(x[6], &WGS84).iter().map(|&w| w * 1e5));
        out.push(range_m(&r, &v) / 1e6);
        let zero = Vector3::zeros();
        out.push(range_rate_mps(&v, &r.map(|e| e * 1e-5), &zero, &zero));
        out
    });
    let points: [&[f64]; 2] = [
        &[4.2e6, -1.1e6, 4.6e6, 120.0, 35.0, -60.0, 0.7, 9_000.0],
        &[-6.0e6, 2.0e6, -1.0e6, -15.0, 250.0, 3.0, -1.1, 100.0],
    ];
    assert_differentiable(&m, &points, &Options::default());
}

#[test]
fn ranges_have_finite_derivatives_where_the_points_coincide() {
    let f = Function::trace("ranges", &[("x", 6)], &["range"], |x| {
        let r = Vector3::new(x[0][0], x[0][1], x[0][2]);
        let v = Vector3::new(x[0][3], x[0][4], x[0][5]);
        let zero = Vector3::zeros();
        vec![vec![
            range_m(&zero, &r),
            range_rate_mps(&r, &v, &zero, &zero),
        ]]
    })
    .unwrap();
    let jacobian = f.jacobian(0, 0).unwrap();
    let x = [0.0, 0.0, 0.0, 1.0, 2.0, 3.0];
    let value = f.eval(&[&x]).unwrap()[0].clone();
    assert_eq!(value.as_slice(), &[0.0, 0.0]);
    let j = jacobian.eval(&[&x]).unwrap()[0].clone();
    assert!(
        j.as_slice().iter().all(|d| d.is_finite()),
        "{:?}",
        j.as_slice()
    );
}
