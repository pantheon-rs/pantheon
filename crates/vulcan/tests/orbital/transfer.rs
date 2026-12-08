//! Orbital quantities and impulsive transfers.

use mercury::model;
use mercury::testing::{Options, assert_differentiable};
use vulcan::orbital::quantities::{
    circular_speed_mps, escape_speed_mps, mean_motion_radps, period_s, radius_at_true_anomaly_m,
    semi_latus_rectum_m, specific_energy_jpkg, vis_viva_speed_mps,
};
use vulcan::orbital::transfer::{
    bielliptic_delta_v_mps, combined_maneuver_delta_v_mps, hohmann_delta_v_mps,
    hohmann_transfer_time_s, plane_change_delta_v_mps,
};

const GM: f64 = 3.986_004_418e14;
const EARTH_RADIUS_M: f64 = 6_378_137.0;

/// Vallado, *Fundamentals of Astrodynamics and Applications*, 4th ed.,
/// example 6-1: a Hohmann transfer from 191.34411 km to geostationary
/// altitude, to the digits printed there.
#[test]
fn vallado_example_6_1() {
    let r1 = EARTH_RADIUS_M + 191_344.11;
    let r2 = EARTH_RADIUS_M + 35_781_348.57;
    let [dv1, dv2] = hohmann_delta_v_mps(r1, r2, GM);
    assert!((dv1 - 2_457.038).abs() < 1e-3, "{dv1}");
    assert!((dv2 - 1_478.187).abs() < 1e-3, "{dv2}");
    assert!((dv1 + dv2 - 3_935.224).abs() < 1e-3);
    assert!((hohmann_transfer_time_s(r1, r2, GM) / 3600.0 - 5.256_713).abs() < 1e-6);
    // Inward is the same transfer run backwards.
    let [in1, in2] = hohmann_delta_v_mps(r2, r1, GM);
    assert!((in1 - dv2).abs() < 1e-9 && (in2 - dv1).abs() < 1e-9);
}

/// The bi-elliptic transfer beats Hohmann above `r2/r1 ≈ 11.94` with a
/// far intermediate orbit, and becomes it when the intermediate radius
/// is the target's, with a third burn of zero.
#[test]
fn bielliptic_against_hohmann() {
    let r1 = 7.0e6;
    let hohmann = |r2: f64| hohmann_delta_v_mps(r1, r2, GM).iter().sum::<f64>();
    let bielliptic = |r2: f64, rb: f64| bielliptic_delta_v_mps(r1, r2, rb, GM).iter().sum::<f64>();
    assert!(bielliptic(20.0 * r1, 1e3 * r1) < hohmann(20.0 * r1));
    assert!(bielliptic(5.0 * r1, 1e3 * r1) > hohmann(5.0 * r1));
    let [a, b, c] = bielliptic_delta_v_mps(r1, 8.0 * r1, 8.0 * r1, GM);
    let [h1, h2] = hohmann_delta_v_mps(r1, 8.0 * r1, GM);
    assert!((a - h1).abs() < 1e-9 && (b - h2).abs() < 1e-9 && c.abs() < 1e-9);
}

/// The C++ Vulcan's cases: a 90° plane change costs √2 v; a combined
/// maneuver with no plane change is the speed difference, and with no
/// speed change is the plane change.
#[test]
fn plane_changes() {
    let v = 7_500.0;
    assert!(
        (plane_change_delta_v_mps(v, core::f64::consts::FRAC_PI_2) - 2f64.sqrt() * v).abs() < 1e-9
    );
    assert!((plane_change_delta_v_mps(v, -0.3) - plane_change_delta_v_mps(v, 0.3)).abs() < 1e-12);
    assert!((combined_maneuver_delta_v_mps(7_000.0, 7_500.0, 0.0) - 500.0).abs() < 1e-9);
    assert!(
        (combined_maneuver_delta_v_mps(v, v, 0.4) - plane_change_delta_v_mps(v, 0.4)).abs() < 1e-9
    );
    // The law of cosines, where it is well conditioned.
    let (v1, v2, di) = (3_000.0_f64, 1_600.0_f64, 0.5_f64);
    let cosines = (v1 * v1 + v2 * v2 - 2.0 * v1 * v2 * di.cos()).sqrt();
    assert!((combined_maneuver_delta_v_mps(v1, v2, di) - cosines).abs() < 1e-9);
    // A 1 µrad trim keeps its digits: 2 v sin(Δi/2) ≈ v Δi.
    assert!((combined_maneuver_delta_v_mps(v, v, 1e-6) / (v * 1e-6) - 1.0).abs() < 1e-12);
}

/// The C++ Vulcan's quantity cases, and the identities that tie the
/// quantities together.
#[test]
fn quantities() {
    let (a, e) = (8.0e6, 0.2);
    // ISS-like orbit: about 92.4 minutes.
    assert!((period_s(6.778e6, GM) / 60.0 - 92.56).abs() < 0.01);
    assert!(
        (period_s(a, GM) * mean_motion_radps(a, GM) - 2.0 * core::f64::consts::PI).abs() < 1e-12
    );
    // On a circle, vis-viva is the circular speed.
    assert!((vis_viva_speed_mps(a, a, GM) - circular_speed_mps(a, GM)).abs() < 1e-9);
    // Energy is v²/2 - GM/r at every radius.
    for r in [6.6e6, 8.0e6, 9.5e6] {
        let v = vis_viva_speed_mps(r, a, GM);
        assert!((v * v / 2.0 - GM / r - specific_energy_jpkg(a, GM)).abs() < 1e-6);
    }
    // Escape speed is where the energy is zero, a = ∞.
    assert!((vis_viva_speed_mps(a, f64::INFINITY, GM) - escape_speed_mps(a, GM)).abs() < 1e-9);
    let p = semi_latus_rectum_m(a, e);
    assert!((radius_at_true_anomaly_m(a, e, 0.0) - a * (1.0 - e)).abs() < 1e-6);
    assert!((radius_at_true_anomaly_m(a, e, core::f64::consts::PI) - a * (1.0 + e)).abs() < 1e-6);
    assert!((radius_at_true_anomaly_m(a, e, core::f64::consts::FRAC_PI_2) - p).abs() < 1e-6);
}

#[test]
fn quantities_and_transfers_trace() {
    let m = model!(|x| {
        let (r1, r2, e, di) = (x[0] * 1e6, x[1] * 1e6, x[2], x[3]);
        let mut out = vec![
            period_s(r2, GM) / 1e4,
            mean_motion_radps(r2, GM) * 1e3,
            vis_viva_speed_mps(r1, r1 + r2, GM) / 1e3,
            specific_energy_jpkg(r2, GM) / 1e7,
            escape_speed_mps(r1, GM) / 1e3,
            semi_latus_rectum_m(r2, e) / 1e6,
            radius_at_true_anomaly_m(r2, e, di) / 1e6,
            hohmann_transfer_time_s(r1, r2, GM) / 1e4,
            plane_change_delta_v_mps(r1 / 1e3, di),
            combined_maneuver_delta_v_mps(r1 / 1e3, r2 / 1e3, di) / 1e3,
        ];
        out.extend(hohmann_delta_v_mps(r1, r2, GM).map(|v| v / 1e3));
        out.extend(bielliptic_delta_v_mps(r1, r2, r2 * 3.0, GM).map(|v| v / 1e3));
        out
    });
    let points: [&[f64]; 3] = [
        &[7.0, 42.0, 0.1, 0.5],
        &[42.0, 7.0, 0.7, 1.2],
        &[6.6, 9.0, 0.3, 0.05],
    ];
    assert_differentiable(&m, &points, &Options::default());
}
