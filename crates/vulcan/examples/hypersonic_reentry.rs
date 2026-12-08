//! The constant bank angle that carries a hypersonic glider furthest
//! sideways between entry and 30 km, under limits on stagnation heating
//! and load factor.
//!
//! The glider flies the point-mass equations over a spherical, non-rotating
//! Earth from the equator heading east, so its cross-range is its final
//! latitude times the Earth's radius. `Opti` picks the bank and the flight
//! time through 200 RK4 steps, with the heating and load limits applied at
//! every step and the final altitude held at 30 km.
//!
//! The C++ demo integrated over ten altitude slices with the flight path
//! angle frozen between them, scaled heating and load by made-up functions
//! of bank, and set a heating limit it never reached. Here both limits are
//! read off the flown trajectory, and the heating limit binds: it holds the
//! bank to 38°, where 40° would fly further. With 200 steps
//! the optimum's peak heating and cross-range agree with a 4000-step flight
//! to 1e-5 and 0.03 %.

#![allow(
    clippy::cast_precision_loss,
    reason = "step counts are small whole numbers"
)]

use mercury::Float;
use mercury::integrator::rk4_step;
use mercury::opti::{Opti, SolveOptions, Var};
use vulcan::air_data::dynamic_pressure_pa;
use vulcan::atmosphere::ussa1976;
use vulcan::constants::physics::G0_MPS2;
use vulcan::earth::WGS84;
use vulcan::guided::turn_rates_btt_radps;

/// Glider mass, kg.
const MASS_KG: f64 = 8_000.0;
/// Reference area, m².
const AREA_M2: f64 = 15.0;
/// Hypersonic lift coefficient.
const CL: f64 = 0.4;
/// Drag coefficient, for a lift-to-drag ratio of 1.5.
const CD: f64 = CL / 1.5;
/// Nose radius, m.
const NOSE_RADIUS_M: f64 = 0.3;
/// Sutton–Graves constant for Earth air, kg^0.5 / m (Tauber's value).
const SUTTON_GRAVES: f64 = 1.83e-4;

/// Entry interface: 120 km at 7.5 km/s, 2.9° below the horizon.
const ENTRY: [f64; 3] = [120_000.0, 7_500.0, -0.05];
/// Altitude that ends the glide, m.
const FINAL_ALT_M: f64 = 30_000.0;
/// Limits: stagnation heating in W/m² and load factor in g. The heating
/// limit is the one that binds.
const MAX_HEATING_WPM2: f64 = 3.8e6;
const MAX_LOAD_G: f64 = 2.5;
/// RK4 steps over the flight.
const STEPS: usize = 200;

/// Flight state: altitude, speed, flight path angle, heading from east and
/// latitude.
type State<T> = [T; 5];

/// Stagnation heating (Sutton–Graves, W/m²) and load factor (g) at `x`.
fn heating_and_load<T: Float>(x: &[T]) -> (T, T) {
    let density = ussa1976::density_kgpm3(x[0]);
    let heating = (density / NOSE_RADIUS_M).sqrt() * x[1].powi(3) * SUTTON_GRAVES;
    let force = dynamic_pressure_pa(density, x[1]) * (AREA_M2 * CL.hypot(CD));
    (heating, force / (MASS_KG * G0_MPS2))
}

/// Point-mass equations over a spherical, non-rotating Earth at bank `bank`.
fn glide<T: Float>(bank: T, x: &[T]) -> Vec<T> {
    let (alt, speed, gamma, heading, latitude) = (x[0], x[1], x[2], x[3], x[4]);
    let radius = alt + WGS84.a_m;
    let gravity = T::from(WGS84.gm_m3ps2) / (radius * radius);
    let q_area = dynamic_pressure_pa(ussa1976::density_kgpm3(alt), speed) * AREA_M2;
    let lift = q_area * CL / MASS_KG;
    let drag = q_area * CD / MASS_KG;
    // The turn rates of a flat Earth, with gravity less the centripetal
    // term of flight around a round one, then the heading's drift on the
    // sphere.
    let (gamma_dot, turn) =
        turn_rates_btt_radps(lift, speed, gamma, bank, gravity - speed * speed / radius);
    let ground_speed = speed * gamma.cos() / radius;
    vec![
        speed * gamma.sin(),
        -drag - gravity * gamma.sin(),
        gamma_dot,
        turn - ground_speed * heading.cos() * latitude.tan(),
        ground_speed * heading.sin(),
    ]
}

/// The glide at `bank` for `time_s`, every RK4 step's state.
fn fly<T: Float>(bank: T, time_s: T) -> Vec<State<T>> {
    let dt = time_s / STEPS as f64;
    let mut x: Vec<T> = ENTRY.iter().map(|&v| T::from(v)).collect();
    x.extend([T::from(0.0), T::from(0.0)]);
    let mut states = vec![[x[0], x[1], x[2], x[3], x[4]]];
    for k in 0..STEPS {
        x = rk4_step(|_, x: &[T]| glide(bank, x), &x, dt * k as f64, dt)
            .expect("the glide keeps its state length");
        states.push([x[0], x[1], x[2], x[3], x[4]]);
    }
    states
}

/// Time to fall to the final altitude at `bank`, s: a bisection on the
/// final altitude of fixed-step flights, which falls with time once the
/// glider has entered.
fn time_to_final_alt(bank: f64) -> f64 {
    let (mut lo, mut hi) = (100.0, 5_000.0);
    for _ in 0..30 {
        let mid = f64::midpoint(lo, hi);
        let end = fly(bank, mid);
        if end[STEPS][0] > FINAL_ALT_M {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    f64::midpoint(lo, hi)
}

/// Peak heating and load factor along a flight.
fn peaks(states: &[State<f64>]) -> (f64, f64) {
    states.iter().fold((0.0, 0.0), |(h, n), x| {
        let (heating, load) = heating_and_load(x);
        (h.max(heating), n.max(load))
    })
}

fn main() -> mercury::Result<()> {
    let km = |latitude: f64| latitude * WGS84.a_m / 1000.0;

    println!("bank deg  time s  cross-range km  heating MW/m2  load g");
    let mut best = (0.0, 0.0, 0.0);
    for bank_deg in (0..=80).step_by(10) {
        let bank = f64::from(bank_deg).to_radians();
        let time = time_to_final_alt(bank);
        let states = fly(bank, time);
        let (heating, load) = peaks(&states);
        let cross_range = states[STEPS][4];
        println!(
            "{bank_deg:>8} {time:>7.0} {:>15.1} {:>14.3} {load:>7.2}",
            km(cross_range),
            heating / 1e6
        );
        if heating <= MAX_HEATING_WPM2 && load <= MAX_LOAD_G && cross_range > best.2 {
            best = (bank, time, cross_range);
        }
    }
    println!(
        "best feasible in the sweep: {:.0} deg, {:.1} km",
        best.0.to_degrees(),
        km(best.2)
    );

    let mut opti = Opti::new();
    let bank = opti.variable(Var::new(best.0).bounds(0.0, 80_f64.to_radians()))?;
    let time = opti.variable(Var::new(best.1).bounds(100.0, 5_000.0).scale(1_000.0))?;
    let states = fly(bank, time);
    for x in &states {
        let (heating, load) = heating_and_load(x);
        opti.subject_to_le(heating / MAX_HEATING_WPM2, 1.0)?;
        opti.subject_to_le(load / MAX_LOAD_G, 1.0)?;
    }
    opti.subject_to_eq(states[STEPS][0] / FINAL_ALT_M, 1.0)?;
    opti.minimize(-states[STEPS][4] * 100.0);
    let sol = opti.solve(&SolveOptions::default())?;

    let bank = sol.value(bank)?;
    let time = sol.value(time)?;
    let flown = fly(bank, time);
    let (heating, load) = peaks(&flown);
    let cross_range = flown[STEPS][4];
    println!(
        "\noptimum: {:.2} deg bank for {time:.0} s, {:.1} km cross-range",
        bank.to_degrees(),
        km(cross_range)
    );
    println!(
        "  peak heating {:.3} MW/m2 (limit {}), peak load {load:.3} g (limit {MAX_LOAD_G})",
        heating / 1e6,
        MAX_HEATING_WPM2 / 1e6
    );
    assert!((flown[STEPS][0] - FINAL_ALT_M).abs() < 1.0);
    assert!(heating <= MAX_HEATING_WPM2 * (1.0 + 1e-6) && load <= MAX_LOAD_G * (1.0 + 1e-6));
    assert!(cross_range >= best.2);
    Ok(())
}
