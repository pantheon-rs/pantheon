//! 3-DOF point mass: velocity from angles against the flight-path angles,
//! specific energy along a Keplerian orbit, and traced through Mercury.

use atlas::linalg::{SVector, Vector3};
use mercury::model;
use mercury::testing::{Options, assert_differentiable};
use vulcan::point_mass::{
    PointMassState, derivative, load_factor, specific_energy_flat_jpkg, specific_energy_jpkg,
    velocity_ned_mps,
};
use vulcan::vehicle_frames::flight_path_angles_rad;

const GM: f64 = 3.986_004_418e14;

#[test]
fn velocity_from_angles_inverts_flight_path_angles() {
    for (gamma_deg, chi_deg) in [(0.0, 0.0), (30.0, 90.0), (-45.0, -135.0), (80.0, 179.0)] {
        let (gamma, chi) = (f64::to_radians(gamma_deg), f64::to_radians(chi_deg));
        let v = velocity_ned_mps(250.0, gamma, chi);
        assert!((v.norm() - 250.0).abs() < 1e-12);
        let (g, c) = flight_path_angles_rad(&v);
        assert!((g - gamma).abs() < 1e-14 && (c - chi).abs() < 1e-14);
    }
    // The C++ Vulcan's case: level north is (V, 0, 0); climbing is up
    // (negative down).
    assert_eq!(
        velocity_ned_mps(100.0, 0.0, 0.0),
        Vector3::new(100.0, 0.0, 0.0)
    );
    assert!(velocity_ned_mps(100.0, 0.1, 0.0).z < 0.0);
}

#[test]
fn derivative_is_newton() {
    let s = PointMassState {
        r_m: Vector3::new(1.0, 2.0, 3.0),
        v_mps: Vector3::new(4.0, 5.0, 6.0),
    };
    let d = derivative(&s, &Vector3::new(10.0, 0.0, -20.0), 5.0);
    assert_eq!(d.r_m, s.v_mps);
    assert_eq!(d.v_mps, Vector3::new(2.0, 0.0, -4.0));
    assert_eq!(PointMassState::from_vector(&s.to_vector()), s);
    assert_eq!(s.to_vector().as_slice(), &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
}

#[test]
fn load_factor_is_g_units() {
    // Level flight: lift balances weight, specific force 1 g up.
    let n = load_factor(&Vector3::new(0.0, 0.0, -9.806_65));
    assert!((n - Vector3::new(0.0, 0.0, -1.0)).amax() < 1e-15);
}

/// One classical Runge-Kutta step.
fn rk4(
    x: &SVector<f64, 6>,
    dt: f64,
    f: impl Fn(&SVector<f64, 6>) -> SVector<f64, 6>,
) -> SVector<f64, 6> {
    let k1 = f(x);
    let k2 = f(&(x + k1 * (dt / 2.0)));
    let k3 = f(&(x + k2 * (dt / 2.0)));
    let k4 = f(&(x + k3 * dt));
    x + (k1 + k2 * 2.0 + k3 * 2.0 + k4) * (dt / 6.0)
}

#[test]
fn specific_energy_is_constant_on_an_orbit() {
    // An ellipse with perigee 6678 km and apogee 7678 km: a = 7178 km and
    // ε = -GM / 2a, held along an hour of RK4 propagation.
    let (rp, ra) = (6.678e6, 7.678e6);
    let a = f64::midpoint(rp, ra);
    let vp = (GM * (2.0 / rp - 1.0 / a)).sqrt();
    let mut x = PointMassState {
        r_m: Vector3::new(rp, 0.0, 0.0),
        v_mps: Vector3::new(0.0, vp, 0.0),
    }
    .to_vector();
    let want = -GM / (2.0 * a);
    for _ in 0..3_600 {
        x = rk4(&x, 1.0, |x| {
            let s = PointMassState::from_vector(x);
            let gravity = s.r_m * (-GM * 1.0 / s.r_m.norm().powi(3));
            derivative(&s, &gravity, 1.0).to_vector()
        });
        let s = PointMassState::from_vector(&x);
        let e = specific_energy_jpkg(&s.r_m, &s.v_mps, GM);
        assert!((e / want - 1.0).abs() < 1e-9);
    }
    // Over flat ground: 100 m/s at 1000 m is 5000 + 9806.65 J/kg.
    assert!((specific_energy_flat_jpkg(1_000.0, 100.0) - 14_806.65).abs() < 1e-9);
}

#[test]
fn traces_with_derivatives() {
    let m = model!(|x| {
        let s = PointMassState {
            r_m: Vector3::new(x[0], x[1], x[2]).map(|e| e * 1e6),
            v_mps: Vector3::new(x[3], x[4], x[5]),
        };
        let force = Vector3::new(x[3], x[4], x[5]) * x[6];
        let mut out: Vec<_> = derivative(&s, &force, x[6])
            .to_vector()
            .iter()
            .copied()
            .collect();
        out.extend(load_factor(&force).iter().copied());
        out.extend(velocity_ned_mps(x[3], x[4], x[5]).iter().copied());
        out.push(specific_energy_jpkg(&s.r_m, &s.v_mps, GM) / 1e6);
        out.push(specific_energy_flat_jpkg(x[0] * 1e3, x[3]) / 1e3);
        out
    });
    let points: [&[f64]; 2] = [
        &[6.4, -1.0, 0.5, 120.0, 0.3, -1.2, 7.0],
        &[-2.0, 5.0, 3.0, 40.0, -0.6, 2.0, 0.5],
    ];
    assert_differentiable(&m, &points, &Options::default());
}
