//! Slosh analogs against equilibrium, energy and Abramson's cylindrical
//! tank parameters.

use atlas::linalg::Vector3;
use mercury::model;
use mercury::testing::{Options, assert_differentiable};
use vulcan::oscillators::simple_pendulum_acceleration;
use vulcan::slosh::{
    XI_1, cylinder_slosh_frequency_radps, cylinder_slosh_mass_fraction,
    pendulum_slosh_acceleration, pendulum_slosh_force_n, pendulum_slosh_position_m,
    slosh_pendulum_length_m, spring_slosh_acceleration_mps2, spring_slosh_force_n,
};

const G: f64 = 9.806_65;

/// On the pad, `f = (0, 0, -g)`: the planar slosh pendulum is the simple
/// pendulum, and its force on the tank is the slosh mass's weight.
#[test]
fn on_the_pad_it_is_a_pendulum() {
    let f = Vector3::new(0.0, 0.0, -G);
    for (theta, rate) in [(0.3, -0.5), (-1.0, 0.2)] {
        let slosh = pendulum_slosh_acceleration(theta, rate, 0.4, 0.05, &f);
        let simple = simple_pendulum_acceleration(theta, rate, 0.4, G, 0.05);
        assert!((slosh - simple).abs() < 1e-12);
    }
    let force = pendulum_slosh_force_n(0.0, 0.0, 0.0, 0.4, 50.0, &f);
    assert!((force - Vector3::new(0.0, 0.0, 50.0 * G)).norm() < 1e-9);
    assert!((pendulum_slosh_position_m(0.0, 0.4) - Vector3::new(0.0, 0.0, 0.4)).norm() < 1e-15);
}

/// Accelerating along `+x`, the liquid hangs back at `tan θ = -a / g`,
/// and the force on the tank there is `-m f`.
#[test]
fn steady_acceleration_tilts_the_liquid_back() {
    let a = 3.0;
    let f = Vector3::new(a, 0.0, -G);
    let theta = (-a / G).atan();
    assert!(pendulum_slosh_acceleration(theta, 0.0, 0.4, 0.0, &f).abs() < 1e-12);
    // Released upright, it swings back.
    assert!(pendulum_slosh_acceleration(0.0, 0.0, 0.4, 0.0, &f) < 0.0);
    let force = pendulum_slosh_force_n(theta, 0.0, 0.0, 0.4, 50.0, &f);
    assert!((force + f * 50.0).norm() < 1e-9);
    // In free fall nothing restores it.
    assert!(pendulum_slosh_acceleration(0.4, 0.0, 0.4, 0.1, &Vector3::zeros()).abs() < 1e-12);
}

#[test]
fn spring_analog() {
    let (k, c) = (Vector3::new(400.0, 400.0, 0.0), Vector3::new(4.0, 4.0, 0.0));
    let f = Vector3::new(0.0, 0.0, -G);
    // Statically displaced along x it pulls back by k x / m.
    let x = Vector3::new(0.01, 0.0, 0.0);
    let acc = spring_slosh_acceleration_mps2(&x, &Vector3::zeros(), &k, &c, 2.0, &f);
    assert!((acc - Vector3::new(-2.0, 0.0, G)).norm() < 1e-12);
    let force = spring_slosh_force_n(&x, &Vector3::new(0.1, 0.0, 0.0), &k, &c);
    assert!((force - Vector3::new(4.4, 0.0, 0.0)).norm() < 1e-12);
}

/// Abramson's (SP-106, ch. 6) first-mode frequency parameter
/// `ω² R / g = ξ₁ tanh(ξ₁ h / R)`, its deep and shallow limits, and the
/// slosh mass against Dodge's `m₁ ≈ m R / (2.2 h) tanh(1.84 h / R)`.
#[test]
fn cylindrical_tank_parameters() {
    let r = 1.2;
    for depth in [0.1_f64, 0.5, 1.0, 2.0, 5.0] {
        let h = depth * r;
        let omega = cylinder_slosh_frequency_radps(r, h, G);
        assert!((omega * omega * r / G - XI_1 * (XI_1 * depth).tanh()).abs() < 1e-12);
        // The pendulum analog with that frequency.
        assert!(
            (slosh_pendulum_length_m(omega, G) - r / (XI_1 * (XI_1 * depth).tanh())).abs() < 1e-12
        );
        let dodge = (1.84 * depth).tanh() / (2.2 * depth);
        assert!(
            (cylinder_slosh_mass_fraction(r, h) / dodge - 1.0).abs() < 0.01,
            "{depth}"
        );
    }
    // Deep: ω² R / g → ξ₁ = 1.8412; at h = R it is 1.7508.
    let deep = cylinder_slosh_frequency_radps(r, 10.0 * r, G);
    assert!((deep * deep * r / G - 1.841_18).abs() < 1e-5);
    let one = cylinder_slosh_frequency_radps(r, r, G);
    assert!((one * one * r / G - 1.750_8).abs() < 1e-4);
    // Shallow: the fraction tends to 2 / (ξ₁² - 1).
    let shallow = cylinder_slosh_mass_fraction(r, 1e-6 * r);
    assert!((shallow - 2.0 / (XI_1 * XI_1 - 1.0)).abs() < 1e-9);
}

#[test]
fn slosh_traces() {
    let m = model!(|x| {
        let f = Vector3::new(x[3], x[4], -x[5] * 5.0);
        let mut out = vec![
            pendulum_slosh_acceleration(x[0], x[1], x[2], x[3], &f),
            cylinder_slosh_frequency_radps(x[2], x[5], x[5] * 5.0),
            cylinder_slosh_mass_fraction(x[2], x[5]),
            slosh_pendulum_length_m(x[2], x[5] * 5.0),
        ];
        out.extend(
            pendulum_slosh_force_n(x[0], x[1], x[3], x[2], x[5], &f)
                .iter()
                .copied(),
        );
        let v = Vector3::new(x[0], x[1], x[3]);
        out.extend(
            spring_slosh_acceleration_mps2(&v, &v, &f, &f, x[5], &f)
                .iter()
                .copied(),
        );
        out.extend(spring_slosh_force_n(&v, &v, &f, &f).iter().copied());
        out
    });
    let points: [&[f64]; 2] = [
        &[0.3, -0.2, 1.5, 0.1, 0.4, 2.0],
        &[-0.8, 1.0, 0.7, 0.3, -0.6, 1.2],
    ];
    assert_differentiable(&m, &points, &Options::default());
}
