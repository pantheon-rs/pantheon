//! Oscillators and pendulums against closed forms and conservation laws.

#![allow(
    clippy::many_single_char_names,
    clippy::similar_names,
    reason = "the physics' names: l, g, m, h, θ̈"
)]

use core::f64::consts::{FRAC_PI_2, PI};

use atlas::linalg::{Vector2, Vector3};
use mercury::model;
use mercury::testing::{Options, assert_differentiable};
use vulcan::oscillators::{
    damping_nspm, damping_ratio, kinetic_energy_j, natural_frequency_radps,
    oscillator_acceleration, oscillator_energy_j, oscillator_period_s, pendulum_frequency_radps,
    pendulum_period_s, planar_acceleration_mps2, potential_energy_j, simple_pendulum_acceleration,
    simple_pendulum_period_s, spherical_pendulum_acceleration, spherical_pendulum_energy_j,
    spherical_pendulum_position_m, spring_damper_acceleration, stiffness_npm,
};

/// One RK4 step of `ẏ = f(y)` on a 2-vector.
fn rk4(y: [f64; 2], h: f64, f: impl Fn([f64; 2]) -> [f64; 2]) -> [f64; 2] {
    let add = |a: [f64; 2], b: [f64; 2], s: f64| [a[0] + s * b[0], a[1] + s * b[1]];
    let k1 = f(y);
    let k2 = f(add(y, k1, h / 2.0));
    let k3 = f(add(y, k2, h / 2.0));
    let k4 = f(add(y, k3, h));
    [
        y[0] + h / 6.0 * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0]),
        y[1] + h / 6.0 * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1]),
    ]
}

#[test]
fn parameters_convert_both_ways() {
    let (k, c, m) = (800.0, 8.0, 2.0);
    let omega = natural_frequency_radps(k, m);
    let zeta = damping_ratio(k, c, m);
    assert!((stiffness_npm(omega, m) - k).abs() < 1e-12);
    assert!((damping_nspm(zeta, omega, m) - c).abs() < 1e-14);
    // The two acceleration forms agree.
    for (x, v, f) in [(0.1, -0.3, 2.0), (-0.02, 1.0, 0.0)] {
        let a = oscillator_acceleration(x, v, omega, zeta, f, m);
        assert!((a - spring_damper_acceleration(x, v, k, c, f, m)).abs() < 1e-12);
    }
    assert!((oscillator_period_s(omega) - 2.0 * PI / 20.0).abs() < 1e-15);
}

/// Undamped motion keeps its energy; damped motion follows the closed form
/// `x = e^(-ζωt) (cos ω_d t + ζω/ω_d sin ω_d t)` from rest at 1.
#[test]
fn oscillator_matches_its_solution() {
    let (omega, m) = (3.0, 1.5);
    let mut y = [0.4, 0.0];
    let e0 = oscillator_energy_j(y[0], y[1], omega, m);
    for _ in 0..10_000 {
        y = rk4(y, 1e-3, |[x, v]| {
            [v, oscillator_acceleration(x, v, omega, 0.0, 0.0, m)]
        });
    }
    assert!((oscillator_energy_j(y[0], y[1], omega, m) / e0 - 1.0).abs() < 1e-10);
    assert!((kinetic_energy_j(y[1], m) + potential_energy_j(y[0], omega, m) - e0).abs() < 1e-9);

    let zeta: f64 = 0.2;
    let wd = omega * (1.0 - zeta * zeta).sqrt();
    let mut y = [1.0, 0.0];
    for _ in 0..2_000 {
        y = rk4(y, 1e-3, |[x, v]| {
            [v, oscillator_acceleration(x, v, omega, zeta, 0.0, m)]
        });
    }
    let t = 2.0;
    let exact = (-zeta * omega * t).exp() * ((wd * t).cos() + zeta * omega / wd * (wd * t).sin());
    assert!((y[0] - exact).abs() < 1e-10);
}

#[test]
fn planar_motion() {
    let a = planar_acceleration_mps2(&Vector2::new(10.0, 4.0), 2.0, &Vector2::new(0.0, -9.81));
    assert!((a - Vector2::new(5.0, 2.0 - 9.81)).norm() < 1e-15);
}

/// The exact period against the time between turning points of an
/// integrated swing, up to 170°, and the small-angle limit.
#[test]
fn large_swings_take_longer() {
    let (l, g) = (2.0, 9.81);
    assert!((pendulum_period_s(l, g, 1e-6) / simple_pendulum_period_s(l, g) - 1.0).abs() < 1e-12);
    for amplitude_deg in [10.0_f64, 90.0, 170.0] {
        let amplitude = amplitude_deg.to_radians();
        let h = 1e-4;
        let (mut y, mut t) = ([amplitude, 0.0], 0.0);
        // Swing from one turning point until the rate changes sign twice.
        let mut crossings = 0;
        let mut previous = 0.0;
        let mut half_periods = [0.0; 2];
        while crossings < 2 {
            y = rk4(y, h, |[th, w]| {
                [w, simple_pendulum_acceleration(th, w, l, g, 0.0)]
            });
            t += h;
            if previous < 0.0 && y[1] >= 0.0 || previous > 0.0 && y[1] <= 0.0 {
                // Interpolate the zero of the rate in the last step.
                half_periods[crossings] = t - h * y[1] / (y[1] - previous);
                crossings += 1;
            }
            previous = y[1];
        }
        let period = half_periods[1];
        let exact = pendulum_period_s(l, g, amplitude);
        assert!(
            (period / exact - 1.0).abs() < 1e-7,
            "{amplitude_deg}°: {period} vs {exact}"
        );
    }
    // 90°: T / T₀ = 1.18034, the classical value.
    let ratio = pendulum_period_s(l, g, FRAC_PI_2) / simple_pendulum_period_s(l, g);
    assert!((ratio - 1.180_340_599).abs() < 1e-9);
    assert!((pendulum_frequency_radps(l, g) - (g / l).sqrt()).abs() < 1e-15);
}

/// Any amplitude has a period: the sign does not matter, past π is the
/// swing the other way, and toward π the period grows as the elliptic
/// integral says (40-digit values from mpmath's `agm`).
#[test]
fn every_amplitude_has_a_period() {
    let (l, g) = (2.0, 9.81);
    let small = simple_pendulum_period_s(l, g);
    for amplitude in [0.3, 2.0, 3.1] {
        let period = pendulum_period_s(l, g, amplitude);
        assert!((pendulum_period_s(l, g, -amplitude) - period).abs() <= 0.0);
        let other_way = pendulum_period_s(l, g, 2.0 * PI - amplitude);
        assert!((other_way / period - 1.0).abs() < 1e-14, "{amplitude}");
    }
    for (amplitude, ratio) in [
        (3.0, 2.571_233_949_432_142),
        (PI - 1e-9, 14.516_654_250_108_03),
    ] {
        let got = pendulum_period_s(l, g, amplitude) / small;
        assert!(
            (got / ratio - 1.0).abs() < 1e-8,
            "{amplitude}: {got} vs {ratio}"
        );
    }
    let inverted = pendulum_period_s(l, g, PI);
    assert!(inverted.is_finite() && inverted > 20.0 * small);
}

/// The spherical pendulum in its vector form keeps `|û| = 1`, its energy
/// and its angular momentum about the vertical, and matches the polar-angle
/// equations where they are regular, while passing through the bottom.
#[test]
fn spherical_pendulum_conserves_what_it_should() {
    let (l, m) = (1.5, 3.0);
    let g = Vector3::new(0.0, 0.0, 9.81);
    let state = |u: Vector3<f64>, w: Vector3<f64>| [u, w];
    let deriv =
        |[u, w]: [Vector3<f64>; 2]| [w, spherical_pendulum_acceleration(&u, &w, l, &g, 0.0)];
    // Start tilted 0.7 rad with a swirl that carries it near the bottom.
    let (theta, phi) = (0.7_f64, 0.3_f64);
    let mut y = state(
        spherical_pendulum_position_m(theta, phi, 1.0),
        Vector3::new(-phi.sin(), phi.cos(), 0.0) * 0.4,
    );
    let energy = |[u, w]: [Vector3<f64>; 2]| {
        0.5 * m * l * l * w.norm_squared() - m * g.dot(&(u * l)) + m * 9.81 * l
    };
    let lz = |[u, w]: [Vector3<f64>; 2]| u.cross(&w).z;
    let (e0, lz0) = (energy(y), lz(y));
    let h = 1e-3;
    for _ in 0..5_000 {
        let add =
            |a: [Vector3<f64>; 2], b: [Vector3<f64>; 2], s: f64| [a[0] + b[0] * s, a[1] + b[1] * s];
        let k1 = deriv(y);
        let k2 = deriv(add(y, k1, h / 2.0));
        let k3 = deriv(add(y, k2, h / 2.0));
        let k4 = deriv(add(y, k3, h));
        y = [
            y[0] + (k1[0] + k2[0] * 2.0 + k3[0] * 2.0 + k4[0]) * (h / 6.0),
            y[1] + (k1[1] + k2[1] * 2.0 + k3[1] * 2.0 + k4[1]) * (h / 6.0),
        ];
    }
    assert!((y[0].norm() - 1.0).abs() < 1e-9);
    assert!((energy(y) / e0 - 1.0).abs() < 1e-9);
    assert!((lz(y) - lz0).abs() < 1e-9);

    // The polar-angle energy agrees with the vector form's.
    let (theta_dot, phi_dot) = (0.0, 0.4 / theta.sin());
    let polar = spherical_pendulum_energy_j(theta, theta_dot, phi_dot, l, m, 9.81);
    let start = state(
        spherical_pendulum_position_m(theta, phi, 1.0),
        Vector3::new(-phi.sin(), phi.cos(), 0.0) * 0.4,
    );
    assert!((polar - energy(start)).abs() < 1e-12);

    // A planar swing is the simple pendulum.
    let u = spherical_pendulum_position_m(0.5, 0.0, 1.0);
    let w = Vector3::new(0.5_f64.cos(), 0.0, -0.5_f64.sin()) * 0.2;
    let a = spherical_pendulum_acceleration(&u, &w, l, &g, 0.1);
    let theta_ddot = simple_pendulum_acceleration(0.5, 0.2, l, 9.81, 0.1);
    let e_theta = Vector3::new(0.5_f64.cos(), 0.0, -0.5_f64.sin());
    assert!((a.dot(&e_theta) - theta_ddot).abs() < 1e-12);
}

/// In zero gravity and without damping the spherical pendulum's
/// derivatives stay finite: the frequency in its damping term is floored,
/// so `ζ · dω/dg` is `0 · finite`, not `0 · ∞`.
#[test]
fn the_spherical_pendulum_traces_in_zero_gravity() {
    let m = model!(|x| {
        let u = vulcan::oscillators::spherical_pendulum_position_m(x[0], x[1], 1.0.into());
        let w = Vector3::new(x[2], x[3], x[2] * 0.0);
        let g = Vector3::new(x[4], x[4], x[4]);
        spherical_pendulum_acceleration(&u, &w, 2.0.into(), &g, x[5])
            .iter()
            .copied()
            .collect()
    });
    let points: [&[f64]; 1] = [&[0.4, 0.2, 0.1, -0.3, 0.0, 0.0]];
    assert_differentiable(&m, &points, &Options::default());
}

#[test]
fn oscillators_trace() {
    let m = model!(|x| {
        let u = vulcan::oscillators::spherical_pendulum_position_m(x[0], x[1], x[2] / x[2]);
        let w = Vector3::new(x[3], x[4], x[5]);
        let g = Vector3::new(x[3], x[4], x[2] * 5.0);
        let mut out = vec![
            oscillator_acceleration(x[0], x[1], x[2], x[3], x[4], x[5] + 2.0),
            spring_damper_acceleration(x[0], x[1], x[2], x[3], x[4], x[5] + 2.0),
            natural_frequency_radps(x[2], x[5] + 2.0),
            damping_ratio(x[2], x[3], x[5] + 2.0),
            oscillator_energy_j(x[0], x[1], x[2], x[5] + 2.0),
            simple_pendulum_acceleration(x[0], x[1], x[2], x[5] * 5.0, x[3]),
            pendulum_period_s(x[2], x[5] * 5.0, x[0]),
            spherical_pendulum_energy_j(x[0], x[1], x[3], x[2], x[5], 9.81.into()),
        ];
        out.extend(
            spherical_pendulum_acceleration(&u, &w, x[2], &g, x[3])
                .iter()
                .copied(),
        );
        out
    });
    let points: [&[f64]; 2] = [
        &[0.3, -0.2, 1.5, 0.1, 0.4, 2.0],
        &[2.5, 1.0, 0.7, 0.3, -0.6, 1.2],
    ];
    assert_differentiable(&m, &points, &Options::default());
}
