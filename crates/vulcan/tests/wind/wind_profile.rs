use atlas::linalg::Vector3;
use mercury::model;
use mercury::testing::{Options, assert_differentiable};
use vulcan::angle::deg_to_rad;
use vulcan::wind_profile::{
    POWER_LAW_NEUTRAL, ROUGHNESS_OPEN_M, ROUGHNESS_SEA_M, ROUGHNESS_SKIMMING_M,
    friction_velocity_mps, linear_shear_mps, log_law_factor, log_law_mps, power_law_factor,
    wind_from_direction_ned_mps, wind_speed_direction,
};

#[test]
fn a_wind_blows_away_from_its_direction() {
    // A northerly blows toward the south, a westerly toward the east.
    let northerly = wind_from_direction_ned_mps(10.0, 0.0);
    assert!((northerly - Vector3::new(-10.0, 0.0, 0.0)).norm() < 1e-15);
    let westerly = wind_from_direction_ned_mps(10.0, deg_to_rad(270.0));
    assert!((westerly - Vector3::new(0.0, 10.0, 0.0)).norm() < 1e-14);
    // The C++ case: 20 m/s from 45°, (-14.14, -14.14).
    let ne = wind_from_direction_ned_mps(20.0, deg_to_rad(45.0));
    assert!((ne.x + 20.0 / 2f64.sqrt()).abs() < 1e-13 && (ne.y - ne.x).abs() < 1e-13);
}

#[test]
fn speed_and_direction_round_trip() {
    for from_deg in [0.0, 30.0, 90.0, 179.0, 181.0, 270.0, 359.0] {
        let v = wind_from_direction_ned_mps(7.5, deg_to_rad(from_deg));
        let (speed, from) = wind_speed_direction(&v);
        assert!((speed - 7.5).abs() < 1e-13);
        assert!((from - deg_to_rad(from_deg)).abs() < 1e-13, "{from_deg}");
    }
    // The C++ direction_from returned atan2(e, n), where the wind blows
    // to; a northerly is from 0, not π.
    let (_, from) = wind_speed_direction(&Vector3::new(-5.0, 0.0, 0.0));
    assert!(from.abs() < 1e-15);
    // A calm reads as zero, from north.
    let (speed, from) = wind_speed_direction(&Vector3::new(1e-9, -1e-9, 2.0));
    assert!(speed.abs() < 1e-300 && from.abs() < 1e-300);
}

#[test]
fn linear_shear_ports_the_cpp_cases() {
    // 10 m/s at 100 m, gaining 0.02 /s with height.
    assert!((linear_shear_mps(100.0, 10.0, 100.0, 0.02) - 10.0).abs() < 1e-15);
    assert!((linear_shear_mps(600.0, 10.0, 100.0, 0.02) - 20.0).abs() < 1e-13);
    assert!((linear_shear_mps(0.0, 10.0, 100.0, 0.02) - 8.0).abs() < 1e-13);
}

#[test]
fn power_law_scales_from_its_reference_height() {
    assert!((power_law_factor(10.0, 10.0, POWER_LAW_NEUTRAL) - 1.0).abs() < 1e-15);
    // (100/10)^(1/7) = 1.389 495 494...
    let f = power_law_factor(100.0, 10.0, POWER_LAW_NEUTRAL);
    assert!((f - 10f64.powf(1.0 / 7.0)).abs() < 1e-15);
    assert!((f - 1.389_495_494_373_137_6).abs() < 1e-15);
    assert!(power_law_factor(0.0, 10.0, 0.25).abs() < 1e-300);
    assert!(power_law_factor(-3.0, 10.0, 0.25).abs() < 1e-300);
}

#[test]
fn log_law_passes_through_its_reference_and_the_roughness_height() {
    for z0 in [ROUGHNESS_SEA_M, ROUGHNESS_OPEN_M, ROUGHNESS_SKIMMING_M] {
        let u_star = friction_velocity_mps(12.0, 10.0, z0, 0.0);
        assert!((log_law_mps(10.0, u_star, z0, 0.0) - 12.0).abs() < 1e-13);
        assert!(log_law_mps(z0, u_star, z0, 0.0).abs() < 1e-300);
        assert!(log_law_mps(z0 / 2.0, u_star, z0, 0.0).abs() < 1e-300);
    }
    // With a displacement, the profile starts at d + z₀.
    let u_star = friction_velocity_mps(8.0, 30.0, 1.0, 15.0);
    assert!((log_law_mps(30.0, u_star, 1.0, 15.0) - 8.0).abs() < 1e-13);
    assert!(log_law_mps(16.0, u_star, 1.0, 15.0).abs() < 1e-300);
    // u* = κ V / ln(z/z₀): 10 m/s at 10 m over z₀ = 0.03 m.
    let u_star = friction_velocity_mps(10.0, 10.0, 0.03, 0.0);
    assert!((u_star - 0.41 * 10.0 / (10.0f64 / 0.03).ln()).abs() < 1e-15);
    // The ratio form agrees.
    let ratio = log_law_factor(80.0, 10.0, 0.03, 0.0);
    assert!((ratio * 10.0 - log_law_mps(80.0, u_star, 0.03, 0.0)).abs() < 1e-13);
}

#[test]
fn degenerate_references_give_no_wind() {
    // A reference at or below d + z0 has no log profile through it.
    assert!(friction_velocity_mps(10.0, 0.03, 0.03, 0.0).abs() < 1e-300);
    assert!(friction_velocity_mps(10.0, 5.0, 0.1, 6.0).abs() < 1e-300);
    assert!(log_law_factor(10.0, 0.01, 0.03, 0.0).abs() < 1e-300);
    // Nor does a roughness of zero.
    assert!(friction_velocity_mps(10.0, 10.0, 0.0, 0.0).abs() < 1e-300);
    assert!(log_law_mps(10.0, 0.5, 0.0, 0.0).abs() < 1e-300);
    assert!(log_law_factor(10.0, 10.0, 0.0, 0.0).abs() < 1e-300);
    // A power law needs a reference above the ground.
    assert!(power_law_factor(10.0, 0.0, POWER_LAW_NEUTRAL).abs() < 1e-300);
    assert!(power_law_factor(10.0, -5.0, POWER_LAW_NEUTRAL).abs() < 1e-300);
}

#[test]
fn traces_with_derivatives() {
    let m = model!(|x| {
        let v = wind_from_direction_ned_mps(x[0], x[1]);
        let (speed, from) = wind_speed_direction(&v);
        vec![
            v.x,
            v.y,
            speed,
            from,
            linear_shear_mps(x[2], x[0], x[3], x[4]),
            power_law_factor(x[2], x[3], x[4]),
            log_law_mps(x[2], x[0], x[4], x[5]),
            friction_velocity_mps(x[0], x[2], x[4], x[5]),
            log_law_factor(x[2], x[3], x[4], x[5]),
        ]
    });
    let points: [&[f64]; 3] = [
        &[10.0, 0.5, 80.0, 10.0, 0.14, 2.0],
        &[3.0, 4.0, 300.0, 50.0, 0.3, 0.0],
        &[25.0, 2.0, 15.0, 30.0, 0.1, 1.0],
    ];
    assert_differentiable(&m, &points, &Options::default());
}
