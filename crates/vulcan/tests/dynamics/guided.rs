//! Pseudo-5-DOF guided dynamics: force directions as orthonormal frames,
//! a coordinated turn against its closed form, turn rates against the
//! velocity rate, the second-order response, and traced through Mercury.

use atlas::linalg::Vector3;
use mercury::model;
use mercury::testing::{Options, assert_differentiable};
use vulcan::guided::{
    axis_direction_ned, bank_for_turn_rad, lift_direction_btt_ned, load_factor_from_lift,
    normal_direction_stt_ned, second_order_response, side_direction_stt_ned, turn_rates_btt_radps,
    velocity_rate_btt_mps2, velocity_rate_stt_mps2,
};
use vulcan::point_mass::velocity_ned_mps;
use vulcan::vehicle_frames::flight_path_angles_rad;

const G: f64 = 9.806_65;

#[test]
fn bank_to_turn_lift_is_up_and_normal_to_velocity() {
    // Level north at zero bank, lift is straight up: -z in NED. (The C++
    // Vulcan's lift direction points down here.)
    let up = lift_direction_btt_ned(0.0, 0.0, 0.0);
    assert!((up - Vector3::new(0.0, 0.0, -1.0)).amax() < 1e-15);
    // Banked right 90°, lift points right: east when heading north.
    let right = lift_direction_btt_ned(0.0, 0.0, core::f64::consts::FRAC_PI_2);
    assert!((right - Vector3::new(0.0, 1.0, 0.0)).amax() < 1e-15);
    for (g, c, p) in [(0.3, 1.0, 0.4), (-0.7, -2.0, -1.1), (1.2, 3.0, 2.5)] {
        let axis = axis_direction_ned(g, c);
        let lift = lift_direction_btt_ned(g, c, p);
        assert!((lift.norm() - 1.0).abs() < 1e-15);
        assert!(lift.dot(&axis).abs() < 1e-15);
        // Zero-bank lift has a negative down component while |γ| < 90°.
        assert!(lift_direction_btt_ned(g, c, 0.0).z < 0.0);
    }
}

#[test]
fn skid_to_turn_directions_are_the_body_axes() {
    // Body x, right and up: x × right = down = -up.
    for (theta, psi) in [(0.0, 0.0), (0.4, -1.0), (-1.2, 2.5)] {
        let x = axis_direction_ned(theta, psi);
        let right = side_direction_stt_ned(psi);
        let up = normal_direction_stt_ned(theta, psi);
        assert!((x.cross(&right) + up).amax() < 1e-15);
        assert!(x.dot(&up).abs() < 1e-15 && right.dot(&up).abs() < 1e-15);
    }
    assert!((normal_direction_stt_ned(0.0, 0.0) - Vector3::new(0.0, 0.0, -1.0)).amax() < 1e-15);
    // Normal force equal to weight holds a level missile level.
    let a = velocity_rate_stt_mps2(500.0, 500.0, 20.0 * G, 0.0, 20.0, G, 0.0, 0.3);
    assert!(a.amax() < 1e-13);
}

#[test]
fn a_coordinated_turn_follows_its_closed_form() {
    // At 120 m/s and 3°/s, bank atan(V χ̇ / g) with lift W / cos φ and
    // thrust equal to drag: a level circle of radius V / χ̇. Integrating
    // the velocity rate for 60 s turns the velocity by 180°.
    let (v, turn) = (120.0, 3f64.to_radians());
    let phi = bank_for_turn_rad(v, turn, G);
    assert!((phi.tan() - v * turn / G).abs() < 1e-15);
    let mass = 1_000.0;
    let lift = mass * G / phi.cos();
    assert!((load_factor_from_lift(lift, mass * G) - 1.0 / phi.cos()).abs() < 1e-15);

    let mut vel = velocity_ned_mps(v, 0.0, 0.0);
    let dt = 1e-3;
    let rate = |vel: &Vector3<f64>| {
        let (gamma, chi) = flight_path_angles_rad(vel);
        velocity_rate_btt_mps2(2_000.0, 2_000.0, lift, mass, G, gamma, chi, phi)
    };
    for _ in 0..60_000 {
        let k1 = rate(&vel);
        let k2 = rate(&(vel + k1 * (dt / 2.0)));
        let k3 = rate(&(vel + k2 * (dt / 2.0)));
        let k4 = rate(&(vel + k3 * dt));
        vel += (k1 + k2 * 2.0 + k3 * 2.0 + k4) * (dt / 6.0);
    }
    assert!((vel - Vector3::new(-v, 0.0, 0.0)).amax() < 1e-8, "{vel:?}");

    // The turn rates say the same: level, at 3°/s.
    let (gamma_dot, chi_dot) = turn_rates_btt_radps(lift / mass, v, 0.0, phi, G);
    assert!(gamma_dot.abs() < 1e-15);
    assert!((chi_dot - turn).abs() < 1e-15);
}

#[test]
fn turn_rates_are_the_rates_of_the_velocity_angles() {
    // γ̇ and χ̇ from the closed forms against the rate of the flight-path
    // angles of v + v̇ dt, for a climbing, banked, descending case each.
    for (gamma, chi, phi) in [(0.3, 0.5, 0.6), (-0.4, -2.0, -0.3), (0.0, 1.0, 1.2)] {
        let (speed, mass, lift) = (200.0, 500.0, 9_000.0);
        let v = velocity_ned_mps(speed, gamma, chi);
        let a = velocity_rate_btt_mps2(1_000.0, 1_000.0, lift, mass, G, gamma, chi, phi);
        let h = 1e-6;
        let (g1, c1) = flight_path_angles_rad(&(v + a * h));
        let (g0, c0) = flight_path_angles_rad(&(v - a * h));
        let (gamma_dot, chi_dot) = turn_rates_btt_radps(lift / mass, speed, gamma, phi, G);
        assert!((gamma_dot - (g1 - g0) / (2.0 * h)).abs() < 1e-7);
        assert!((chi_dot - (c1 - c0) / (2.0 * h)).abs() < 1e-7);
    }
    // Over the top (γ = 100°) the velocity's angles are 80° and χ + π:
    // the course still turns at χ̇, and that γ' = π - γ falls as γ rises.
    let (gamma, chi, phi) = (100_f64.to_radians(), 0.5, 0.4);
    let (speed, mass, lift) = (200.0, 500.0, 9_000.0);
    let v = velocity_ned_mps(speed, gamma, chi);
    let a = velocity_rate_btt_mps2(1_000.0, 1_000.0, lift, mass, G, gamma, chi, phi);
    let h = 1e-6;
    let (g1, c1) = flight_path_angles_rad(&(v + a * h));
    let (g0, c0) = flight_path_angles_rad(&(v - a * h));
    let (gamma_dot, chi_dot) = turn_rates_btt_radps(lift / mass, speed, gamma, phi, G);
    assert!((gamma_dot + (g1 - g0) / (2.0 * h)).abs() < 1e-7);
    assert!((chi_dot - (c1 - c0) / (2.0 * h)).abs() < 1e-7, "{chi_dot}");
    // Finite at rest and straight up.
    let (gd, cd) = turn_rates_btt_radps(10.0, 0.0, core::f64::consts::FRAC_PI_2, 0.5, G);
    assert!(gd.is_finite() && cd.is_finite());
}

#[test]
fn second_order_response_overshoots_by_the_damping() {
    // A unit step with ζ = 0.5 overshoots by exp(-π ζ / sqrt(1 - ζ²)),
    // 16.3 %, and settles at the command.
    let (wn, zeta, dt) = (4.0, 0.5, 1e-4);
    let (mut x, mut x_dot, mut peak) = (0.0_f64, 0.0_f64, 0.0_f64);
    for _ in 0..100_000 {
        // Semi-implicit Euler is plenty at this step.
        x_dot += second_order_response(x, x_dot, 1.0, wn, zeta) * dt;
        x += x_dot * dt;
        peak = peak.max(x);
    }
    let overshoot = (-core::f64::consts::PI * zeta / (1.0 - zeta * zeta).sqrt()).exp();
    assert!((peak - 1.0 - overshoot).abs() < 1e-3);
    // After 10 s the envelope exp(-ζ ωₙ t) is 2e-9.
    assert!((x - 1.0).abs() < 1e-8);
    // The C++ Vulcan's case: at the command and at rest, no acceleration.
    assert!(second_order_response(0.3, 0.0, 0.3, 5.0, 0.7).abs() < 1e-15);
}

#[test]
fn traces_with_derivatives() {
    let m = model!(|x| {
        let mut out: Vec<_> =
            velocity_rate_btt_mps2(x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7])
                .iter()
                .copied()
                .collect();
        out.extend(
            velocity_rate_stt_mps2(x[0], x[1], x[2], x[1], x[3], x[4], x[5], x[6])
                .iter()
                .copied(),
        );
        let rates: [_; 2] = turn_rates_btt_radps(x[2] / x[3], x[0] / 10.0, x[5], x[7], x[4]).into();
        out.extend(rates);
        out.push(load_factor_from_lift(x[2], x[3] * x[4]));
        out.push(bank_for_turn_rad(x[0] / 10.0, x[6], x[4]));
        out.push(second_order_response(x[5], x[6], x[7], x[4], x[6]));
        out
    });
    let points: [&[f64]; 2] = [
        &[2_000.0, 500.0, 9_000.0, 800.0, 9.8, 0.2, 0.4, 0.5],
        &[500.0, 800.0, 2_000.0, 100.0, 9.7, -0.6, -2.0, -0.9],
    ];
    assert_differentiable(&m, &points, &Options::default());
}
