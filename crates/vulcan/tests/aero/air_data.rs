//! Air data, with the C++ Vulcan's cases ported.

#![allow(clippy::float_cmp)] // Exact zeros compare exactly.

use atlas::linalg::Vector3;
use mercury::testing::{Options, assert_differentiable};
use mercury::{Function, model};
use vulcan::air_data::{
    air_data, air_velocity_mps, airspeed_mps, alpha_beta_rad, dynamic_pressure_pa, mach, reynolds,
};
use vulcan::atmosphere::ussa1976;

#[test]
fn ports_the_cpp_vulcan_scalar_cases() {
    assert!((dynamic_pressure_pa(1.225, 100.0) - 6_125.0).abs() < 1e-9);
    assert_eq!(dynamic_pressure_pa(1.225, 0.0), 0.0);
    assert!((mach(680.0, 340.0) - 2.0).abs() < 1e-15);
    assert!((mach(170.0, 340.0) - 0.5).abs() < 1e-15);
    assert!((reynolds(1.225, 100.0, 1.0, 1.789e-5) - 6.847_4e6).abs() < 100.0);
    assert!((reynolds(1.225, 10.0, 0.1, 1.789e-5) - 6.847_4e4).abs() < 1.0);
}

#[test]
fn subtracts_wind() {
    let v_ground = Vector3::new(100.0, 0.0, 0.0);
    let calm = air_velocity_mps(&v_ground, &Vector3::zeros());
    assert_eq!(airspeed_mps(&calm), 100.0);
    // Wind is where the air goes: a headwind blows toward -x.
    let head = air_velocity_mps(&v_ground, &Vector3::new(-20.0, 0.0, 0.0));
    assert_eq!(airspeed_mps(&head), 120.0);
    let tail = air_velocity_mps(&v_ground, &Vector3::new(20.0, 0.0, 0.0));
    assert_eq!(airspeed_mps(&tail), 80.0);
}

#[test]
fn has_the_flight_mechanics_angle_signs() {
    assert_eq!(alpha_beta_rad(&Vector3::new(100.0, 0.0, 0.0)), (0.0, 0.0));
    let (alpha, beta) = alpha_beta_rad(&Vector3::new(100.0, 0.0, 10.0));
    assert!((alpha - 10.0_f64.atan2(100.0)).abs() < 1e-15);
    assert_eq!(beta, 0.0);
    let (alpha, beta) = alpha_beta_rad(&Vector3::new(100.0, 10.0, 0.0));
    assert_eq!(alpha, 0.0);
    assert!((beta - (10.0 / 101.0_f64.sqrt() / 10.0).asin()).abs() < 1e-15);
    // Flying backwards is α = π.
    let (alpha, _) = alpha_beta_rad(&Vector3::new(-100.0, 0.0, 0.0));
    assert!((alpha - core::f64::consts::PI).abs() < 1e-15);
}

#[test]
fn sideslip_is_accurate_near_ninety_degrees() {
    // Here v / V rounds to 1, so asin(v / V) is π/2 and off by 1e-9;
    // atan2 is right to the last bit of π/2.
    let u = 1e-9;
    let (_, beta) = alpha_beta_rad(&Vector3::new(u, 1.0, 0.0));
    assert!((core::f64::consts::FRAC_PI_2 - u - beta).abs() < 1e-15);
    let v_over_speed: f64 = 1.0 / (1.0 + u * u).sqrt();
    assert_eq!(v_over_speed.asin(), core::f64::consts::FRAC_PI_2);
}

#[test]
fn is_zero_at_rest_with_finite_derivatives() {
    assert_eq!(alpha_beta_rad(&Vector3::<f64>::zeros()), (0.0, 0.0));
    // The angles jump at rest, so finite differences mean nothing there;
    // the traced derivatives must still be numbers, not NaN.
    let f = Function::trace("angles", &[("v", 3)], &["alpha_beta"], |x| {
        let (alpha, beta) = alpha_beta_rad(&Vector3::new(x[0][0], x[0][1], x[0][2]));
        vec![vec![alpha, beta]]
    })
    .unwrap();
    let j = f.jacobian(0, 0).unwrap().eval(&[&[0.0; 3]]).unwrap()[0].clone();
    assert_eq!(j.as_slice(), [0.0; 6]);
}

#[test]
fn combines_everything_in_one_state() {
    let atmosphere = ussa1976::state(3_000.0);
    let v_body = Vector3::new(150.0, 4.0, 12.0);
    let data = air_data(&atmosphere, &v_body, 2.5);
    let v = airspeed_mps(&v_body);
    let (alpha, beta) = alpha_beta_rad(&v_body);
    assert_eq!(data.airspeed_mps, v);
    assert_eq!(
        data.dynamic_pressure_pa,
        dynamic_pressure_pa(atmosphere.density_kgpm3, v)
    );
    assert_eq!(data.mach, mach(v, atmosphere.speed_of_sound_mps));
    assert_eq!(
        data.reynolds,
        reynolds(
            atmosphere.density_kgpm3,
            v,
            2.5,
            atmosphere.dynamic_viscosity_pas
        )
    );
    assert_eq!((data.alpha_rad, data.beta_rad), (alpha, beta));
}

#[test]
fn traces_with_derivatives() {
    let m = model!(|x| {
        let v_ground = Vector3::new(x[0], x[1], x[2]);
        let v_wind = Vector3::new(x[3], x[4], x[5]);
        let atmosphere = ussa1976::state(x[6]);
        let data = air_data(&atmosphere, &air_velocity_mps(&v_ground, &v_wind), x[7]);
        vec![
            data.airspeed_mps,
            data.dynamic_pressure_pa / 1e4,
            data.mach,
            data.reynolds / 1e7,
            data.alpha_rad,
            data.beta_rad,
        ]
    });
    let points: [&[f64]; 3] = [
        &[150.0, 4.0, 12.0, 5.0, -3.0, 0.0, 3_000.0, 2.5],
        &[-30.0, 20.0, -5.0, 0.0, 0.0, 1.0, 12_000.0, 0.4],
        &[600.0, -40.0, 80.0, 10.0, 10.0, 0.0, 30_000.0, 10.0],
    ];
    assert_differentiable(&m, &points, &Options::default());
}
