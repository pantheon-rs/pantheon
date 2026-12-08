//! Rocket, nozzle, electric and air-breathing relations.

use mercury::model;
use mercury::testing::{Options, assert_differentiable};
use vulcan::constants::physics::G0_MPS2;
use vulcan::propulsion::{
    breguet_endurance_s, breguet_range_m, burn_time_s, characteristic_velocity_mps, delta_v_mps,
    electric_exhaust_velocity_mps, electric_mass_flow_kgps, electric_thrust_n,
    exhaust_velocity_mps, fuel_flow_kgps, mass_flow_kgps, nozzle_thrust_n, propellant_mass_kg,
    specific_impulse_s, thrust_at_pressure_n, thrust_coefficient, thrust_n,
};

fn assert_close(actual: f64, expected: f64, rel: f64) {
    assert!(
        (actual - expected).abs() <= rel * expected.abs(),
        "{actual} vs {expected} (rel {rel})"
    );
}

// The C++ Vulcan's rocket cases.

#[test]
fn thrust_isp_and_flow_round_trip() {
    assert_close(thrust_n(10.0, 3000.0), 30_000.0, 1e-15);
    assert_close(mass_flow_kgps(30_000.0, 3000.0), 10.0, 1e-15);
    let isp = specific_impulse_s(30_000.0, 10.0);
    assert_close(isp, 3000.0 / G0_MPS2, 1e-15);
    assert_close(exhaust_velocity_mps(isp), 3000.0, 1e-15);
    assert_close(burn_time_s(900.0, 10.0), 90.0, 1e-15);
}

#[test]
fn rocket_equation_and_its_inverse() {
    let dv = delta_v_mps(3000.0, 1000.0, 100.0);
    assert_close(dv, 3000.0 * 10f64.ln(), 1e-15);
    assert_close(propellant_mass_kg(dv, 1000.0, 3000.0), 900.0, 1e-13);
    // Nothing burned buys nothing, and a tiny Δv keeps its digits.
    assert!(delta_v_mps(3000.0, 1000.0, 1000.0).abs() < f64::MIN_POSITIVE);
    assert_close(propellant_mass_kg(1e-9, 1000.0, 3000.0), 1e-9 / 3.0, 1e-9);
}

/// Integrating `dv/dt = F / m`, `dm/dt = -F / c` with RK4 gives the
/// rocket equation's Δv.
#[test]
fn rocket_equation_matches_integrated_burn() {
    let (c, thrust, m0, mf) = (3000.0, 30_000.0, 1000.0, 100.0);
    let mdot = mass_flow_kgps(thrust, c);
    let steps = 10_000;
    let h = burn_time_s(m0 - mf, mdot) / f64::from(steps);
    let accel = |m: f64| thrust / m;
    // Mass is linear in time, so take it from the step count rather than
    // accumulating rounding.
    let mass = |i: i32| m0 - mdot * h * f64::from(i);
    let mut speed = 0.0;
    for i in 0..steps {
        let start = mass(i);
        speed +=
            h * (accel(start) + 4.0 * accel(start - mdot * h / 2.0) + accel(mass(i + 1))) / 6.0;
    }
    assert_close(mass(steps), mf, 1e-12);
    assert_close(speed, delta_v_mps(c, m0, mf), 1e-12);
}

// Nozzle and altitude.

#[test]
fn thrust_falls_with_ambient_pressure_by_the_exit_area() {
    let (mdot, ve, pe, ae) = (250.0, 2900.0, 40_000.0, 1.2);
    let vacuum = nozzle_thrust_n(mdot, ve, pe, 0.0, ae);
    for pa in [0.0, 10_000.0, 40_000.0, 101_325.0] {
        assert_close(
            thrust_at_pressure_n(vacuum, pa, ae),
            nozzle_thrust_n(mdot, ve, pe, pa, ae),
            1e-15,
        );
    }
    // A matched nozzle has only momentum thrust.
    assert_close(nozzle_thrust_n(mdot, ve, pe, pe, ae), mdot * ve, 1e-15);
}

/// `c = C_F c*`: the thrust coefficient and characteristic velocity split
/// the effective exhaust velocity between nozzle and combustion.
#[test]
fn thrust_coefficient_times_characteristic_velocity_is_exhaust_velocity() {
    let (f, pc, at, mdot) = (1.86e6, 7.0e6, 0.17, 600.0);
    let product = thrust_coefficient(f, pc, at) * characteristic_velocity_mps(pc, at, mdot);
    assert_close(product, f / mdot, 1e-15);
}

// Electric: the C++ case and the jet-power identity.

#[test]
fn electric_relations_close_on_jet_power() {
    let (p, eta, c) = (2000.0, 0.7, 30_000.0);
    let f = electric_thrust_n(p, eta, c);
    let mdot = electric_mass_flow_kgps(p, eta, c);
    assert_close(f, 2.0 * 0.7 * 2000.0 / 30_000.0, 1e-15);
    assert_close(thrust_n(mdot, c), f, 1e-15);
    assert_close(0.5 * mdot * c * c, eta * p, 1e-15);
    assert_close(electric_exhaust_velocity_mps(p, eta, mdot), c, 1e-15);
}

/// NASA's NSTAR ion engine at full power: 2.3 kW, 3100 s, about 92 mN
/// at about 62% total efficiency (Brophy, AIAA 2003-4542).
#[test]
fn nstar_full_power_thrust() {
    let f = electric_thrust_n(2300.0, 0.62, exhaust_velocity_mps(3100.0));
    assert!((0.090..0.096).contains(&f), "{f}");
}

// Air-breathing.

/// Integrating `dm/dt = -TSFC D` with `D = m g₀ / (L/D)` over the
/// Breguet endurance burns exactly from `m₀` to `m₁`, and covers the
/// Breguet range at constant speed.
#[test]
fn breguet_matches_integrated_cruise() {
    let (v, tsfc, ld, m0, m1) = (230.0, 1.7e-5, 17.0, 70_000.0, 55_000.0);
    let endurance = breguet_endurance_s(tsfc, ld, m0, m1);
    let steps = 10_000;
    let h = endurance / f64::from(steps);
    let rate = |m: f64| -fuel_flow_kgps(m * G0_MPS2 / ld, tsfc);
    // The state is (mass, distance flown); distance grows at v.
    let (mut m, mut x) = (m0, 0.0);
    for _ in 0..steps {
        let k1 = rate(m);
        let k2 = rate(m + h * k1 / 2.0);
        let k3 = rate(m + h * k2 / 2.0);
        let k4 = rate(m + h * k3);
        m += h * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0;
        x += h * v;
    }
    assert_close(m, m1, 1e-12);
    assert_close(breguet_range_m(v, tsfc, ld, m0, m1), x, 1e-12);
    // By hand: V L/D / (TSFC g₀) ln(m₀/m₁) = 230 · 17 / (1.7e-5 · 9.80665)
    // · ln(70/55) = 5.6561e6 m.
    let by_hand = 230.0 * 17.0 / (1.7e-5 * 9.806_65) * (70.0_f64 / 55.0).ln();
    assert!((by_hand - 5.6561e6).abs() < 100.0, "{by_hand}");
    assert_close(breguet_range_m(v, tsfc, ld, m0, m1), by_hand, 1e-14);
}

#[test]
fn propulsion_traces() {
    let m = model!(|x| {
        let (isp, m0, mf, pa) = (x[0] * 100.0, x[1] * 1000.0, x[2] * 100.0, x[3] * 1e4);
        let c = exhaust_velocity_mps(isp);
        let dv = delta_v_mps(c, m0, mf);
        vec![
            dv / 1000.0,
            propellant_mass_kg(dv, m0, c) / 1000.0,
            thrust_at_pressure_n(nozzle_thrust_n(m0, c, pa, T::from(0.0), x[0]), pa, x[0]) / 1e6,
            electric_exhaust_velocity_mps(m0, x[0], mf) / 10.0,
            breguet_range_m(c, T::from(1.7e-5), x[0] * 5.0, m0, mf) / 1e9,
        ]
    });
    let points: [&[f64]; 3] = [
        &[3.0, 1.0, 1.0, 1.0],
        &[4.5, 2.0, 3.0, 0.5],
        &[2.2, 5.0, 0.5, 10.0],
    ];
    assert_differentiable(&m, &points, &Options::default());
}
