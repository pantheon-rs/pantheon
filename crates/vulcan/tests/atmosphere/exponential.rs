//! The exponential atmosphere, with the C++ Vulcan's cases ported.

use mercury::model;
use mercury::testing::{Options, assert_differentiable};
use vulcan::atmosphere::exponential::{ExponentialAtmosphere, STANDARD, isothermal_scale_height_m};
use vulcan::atmosphere::ussa1976;

const E: f64 = core::f64::consts::E;

#[test]
fn has_the_standards_sea_level_values() {
    let s = STANDARD.state(0.0);
    assert!((s.density_kgpm3 - 1.225).abs() < 1e-15);
    assert!((s.pressure_pa - 101_325.0).abs() < 1e-10);
    assert!((s.temperature_k - 288.15).abs() < 1e-15);
    // sqrt(γ R T₀) is the standard's sea-level 340.29 m/s; P₀ / ρ₀ is
    // R T₀ to the five digits ρ₀ is defined to.
    assert!((s.speed_of_sound_mps - 340.294).abs() < 1e-3);
    assert!((s.speed_of_sound_mps - ussa1976::speed_of_sound_mps(0.0)).abs() < 5e-3);
    assert!((s.dynamic_viscosity_pas - ussa1976::dynamic_viscosity_pas(0.0)).abs() < 1e-15);
}

#[test]
fn decays_by_e_per_scale_height() {
    let h = STANDARD.scale_height_m;
    assert!((STANDARD.density_kgpm3(h) - 1.225 / E).abs() < 1e-15);
    assert!((STANDARD.density_kgpm3(2.0 * h) - 1.225 / (E * E)).abs() < 1e-15);
    assert!((STANDARD.pressure_pa(h) - 101_325.0 / E).abs() < 1e-10);
    // Below zero it is denser.
    assert!(STANDARD.density_kgpm3(-500.0) > 1.225);
    assert!((STANDARD.density_kgpm3(-500.0) - 1.225 * (500.0 / h).exp()).abs() < 1e-15);

    let custom = ExponentialAtmosphere {
        scale_height_m: 7_000.0,
        ..STANDARD
    };
    assert!((custom.density_kgpm3(7_000.0) - 1.225 / E).abs() < 1e-15);
}

#[test]
fn is_isothermal() {
    for z_m in [0.0, 10_000.0, 50_000.0] {
        let s = STANDARD.state(z_m);
        assert!((s.temperature_k - 288.15).abs() < 1e-15);
        assert!((s.speed_of_sound_mps - STANDARD.speed_of_sound_mps()).abs() < 1e-15);
        assert!((s.gravity_mps2 - 9.806_65).abs() < 1e-15);
    }
}

#[test]
#[allow(clippy::float_cmp)] // The temperature is held exactly.
fn speed_of_sound_follows_temperature() {
    // A cold, thin fit: a = sqrt(1.4 · 287.053 · 210) ≈ 290.5 m/s,
    // whatever P₀ / ρ₀ is.
    let cold = ExponentialAtmosphere {
        temperature_k: 210.0,
        pressure0_pa: 600.0,
        density0_kgpm3: 0.015,
        ..STANDARD
    };
    let a = (1.4 * 8.314_32 / 0.028_964_4 * 210.0_f64).sqrt();
    assert!((cold.speed_of_sound_mps() - a).abs() < 1e-12);
    assert!((a - 290.5).abs() < 0.1);
    let s = cold.state(3_000.0);
    assert_eq!(s.temperature_k, 210.0);
    assert!((s.speed_of_sound_mps - a).abs() < 1e-12);
}

#[test]
fn scale_height_is_rt_over_g() {
    // 287.053 J/(kg K) × 288.15 K / 9.80665 m/s².
    assert!((isothermal_scale_height_m(288.15) - 8_434.5).abs() < 0.05);
}

#[test]
fn inverts_density_and_pressure() {
    for z_m in [0.0, 5_000.0, 10_000.0, 20_000.0, 50_000.0] {
        let rho = STANDARD.density_kgpm3(z_m);
        let p = STANDARD.pressure_pa(z_m);
        assert!((STANDARD.altitude_from_density_m(rho) - z_m).abs() < 1e-9);
        assert!((STANDARD.altitude_from_pressure_m(p) - z_m).abs() < 1e-9);
    }
    assert!(STANDARD.altitude_from_density_m(-1.0_f64).is_nan());
    assert!(STANDARD.altitude_from_density_m(0.0_f64).is_infinite());
}

#[test]
fn stays_near_the_standard_low_down() {
    // The accuracy the module documents.
    for km in 0..=12 {
        let z_m = f64::from(km) * 1000.0;
        let ratio = STANDARD.density_kgpm3(z_m) / ussa1976::density_kgpm3(z_m);
        assert!((ratio - 1.0).abs() < 0.1, "{ratio} at {km} km");
    }
}

#[test]
fn traces_with_derivatives() {
    let m = model!(|x| {
        let s = STANDARD.state(x[0]);
        vec![
            s.density_kgpm3,
            s.pressure_pa / 1e5,
            STANDARD.altitude_from_density_m(x[1]) / 1e4,
            STANDARD.altitude_from_pressure_m(x[1] * 1e5) / 1e4,
            isothermal_scale_height_m(x[0]) / 1e4,
        ]
    });
    let points: [&[f64]; 3] = [&[0.0, 1.0], &[8_000.0, 0.3], &[-400.0, 1e-3]];
    assert_differentiable(&m, &points, &Options::default());
}
