//! A gravity-turn ascent of a two-stage launcher's first stage: `Opti`
//! picks the pitch kick and the depth of a throttle bucket through max-Q
//! for the fastest burnout above 75 km with dynamic pressure held under
//! 30 kPa.
//!
//! The stage rises vertically, pitches over at a constant rate for ten
//! seconds, then flies a zero-angle-of-attack gravity turn until its
//! propellant is gone, throttled back from 55 s to 85 s. The atmosphere is
//! the 1976 standard, thrust falls with ambient pressure through the
//! nozzle exit area, and gravity is the inverse square over a round,
//! non-rotating Earth. The flight is 100 RK4 steps; four times as many
//! move the optimum's kick by 0.002° and its burnout speed by 0.3 m/s.
//!
//! The sweep shows why the kick's start time is not a variable too: a
//! later kick pitched further gives the same gravity turn, to a few m/s at
//! burnout, so the two would be one degree of freedom.
//!
//! The C++ demo's "fuel consumption" was a parabola in turn altitude with
//! its minimum written in at 3.75 km, and its stage had one engine's
//! thrust under nine engines' propellant, a thrust-to-weight of 0.2 that
//! never leaves the pad. Here the stage has nine engines and carries the
//! upper stage, and the optimum comes out of the flight.

#![allow(
    clippy::cast_precision_loss,
    reason = "step counts are small whole numbers"
)]

use core::f64::consts::FRAC_PI_2;

use mercury::integrator::rk4_step;
use mercury::opti::{Opti, SolveOptions, Var};
use mercury::{Float, Sym};
use vulcan::air_data::dynamic_pressure_pa;
use vulcan::atmosphere::ussa1976;
use vulcan::constants::atmosphere::P0_PA;
use vulcan::constants::physics::G0_MPS2;
use vulcan::earth::WGS84;
use vulcan::propulsion::{exhaust_velocity_mps, mass_flow_kgps, thrust_at_pressure_n};

/// Vacuum thrust of nine engines, N.
const THRUST_VAC_N: f64 = 9.0 * 845_000.0;
/// Specific impulse in vacuum and at sea level, s.
const ISP_VAC_S: f64 = 311.0;
const ISP_SL_S: f64 = 282.0;
/// Stage dry mass and propellant, and the upper stage with its payload, kg.
const DRY_KG: f64 = 22_200.0;
const PROPELLANT_KG: f64 = 395_700.0;
const UPPER_KG: f64 = 130_000.0;
/// Drag coefficient and reference area, m².
const CD: f64 = 0.3;
const AREA_M2: f64 = 10.2;

/// Start and length of the pitch-over, s.
const KICK_START_S: f64 = 10.0;
const KICK_S: f64 = 10.0;
/// The throttle bucket's start and length, s.
const BUCKET_START_S: f64 = 55.0;
const BUCKET_S: f64 = 30.0;
/// Lowest burnout altitude, m.
const MIN_BURNOUT_ALT_M: f64 = 75_000.0;
/// Dynamic pressure limit, Pa.
const MAX_Q_PA: f64 = 30_000.0;
/// RK4 steps in the vertical rise, the pitch-over, the gravity turn up to
/// the bucket, the bucket and the rest of the burn.
const STEPS: [usize; 5] = [5, 10, 20, 15, 50];

/// Constant propellant flow at full thrust, kg/s.
fn mass_flow() -> f64 {
    mass_flow_kgps(THRUST_VAC_N, exhaust_velocity_mps(ISP_VAC_S))
}

/// Nozzle exit area that gives the sea-level specific impulse, m².
fn exit_area_m2() -> f64 {
    THRUST_VAC_N * (1.0 - ISP_SL_S / ISP_VAC_S) / P0_PA
}

/// Altitude, speed, flight path angle and mass rates at `throttle` with
/// the thrust at `pitch` (from the horizontal); `None` holds the flight
/// path vertical, for the rise off the pad.
fn ascent<T: Float>(throttle: T, pitch: Option<T>, x: &[T]) -> Vec<T> {
    let (alt, speed, gamma, mass) = (x[0], x[1], x[2], x[3]);
    let thrust = thrust_at_pressure_n(
        throttle * THRUST_VAC_N,
        ussa1976::pressure_pa(alt),
        T::from(exit_area_m2()),
    );
    let drag = dynamic_pressure_pa(ussa1976::density_kgpm3(alt), speed) * (CD * AREA_M2);
    let radius = alt + WGS84.a_m;
    let gravity = T::from(WGS84.gm_m3ps2) / (radius * radius);
    let off_axis = pitch.map_or_else(T::zero, |p| p - gamma);
    let gamma_dot = pitch.map_or_else(T::zero, |_| {
        thrust * off_axis.sin() / (mass * speed) - (gravity / speed - speed / radius) * gamma.cos()
    });
    vec![
        speed * gamma.sin(),
        (thrust * off_axis.cos() - drag) / mass - gravity * gamma.sin(),
        gamma_dot,
        -throttle * mass_flow(),
    ]
}

/// The flight for a kick starting at `kick_start_s` that pitches the
/// thrust down by `kick_rad`, and a bucket at `bucket_throttle`: every
/// step's state.
fn fly<T: Float>(kick_start_s: T, kick_rad: T, bucket_throttle: T) -> Vec<Vec<T>> {
    let full = T::from(1.0);
    // The propellant left after the bucket burns at full throttle.
    let rest_s = T::from(PROPELLANT_KG / mass_flow() - BUCKET_START_S) - bucket_throttle * BUCKET_S;
    let phases = [
        (kick_start_s, full),
        (T::from(KICK_S), full),
        (T::from(BUCKET_START_S - KICK_S) - kick_start_s, full),
        (T::from(BUCKET_S), bucket_throttle),
        (rest_s, full),
    ];
    let mut x = vec![
        T::from(0.0),
        T::from(0.0),
        T::from(FRAC_PI_2),
        T::from(DRY_KG + PROPELLANT_KG + UPPER_KG),
    ];
    let mut states = vec![x.clone()];
    let mut t = T::from(0.0);
    for (phase, (&(duration, throttle), &steps)) in phases.iter().zip(&STEPS).enumerate() {
        let dt = duration / steps as f64;
        for _ in 0..steps {
            x = rk4_step(
                |time, x: &[T]| {
                    let pitch = match phase {
                        0 => None,
                        // A constant pitch rate from vertical.
                        1 => Some(T::from(FRAC_PI_2) - kick_rad * ((time - kick_start_s) / KICK_S)),
                        // The gravity turn: thrust along the velocity.
                        _ => Some(x[2]),
                    };
                    ascent(throttle, pitch, x)
                },
                &x,
                t,
                dt,
            )
            .expect("the ascent keeps its state length");
            t += dt;
            states.push(x.clone());
        }
    }
    states
}

/// The kick that ends the burn at the flight path angle `gamma_rad` for a
/// kick starting at `kick_start_s`, unthrottled: a bisection, as a larger
/// kick ends flatter.
fn kick_for_burnout_gamma(kick_start_s: f64, gamma_rad: f64) -> f64 {
    let (mut lo, mut hi) = (0.0, 0.5);
    for _ in 0..40 {
        let mid = f64::midpoint(lo, hi);
        if fly(kick_start_s, mid, 1.0).last().map_or(0.0, |x| x[2]) > gamma_rad {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    f64::midpoint(lo, hi)
}

fn dynamic_pressure<T: Float>(x: &[T]) -> T {
    dynamic_pressure_pa(ussa1976::density_kgpm3(x[0]), x[1])
}

fn main() -> mercury::Result<()> {
    let m0 = DRY_KG + PROPELLANT_KG + UPPER_KG;
    let sea_level_thrust = thrust_at_pressure_n(THRUST_VAC_N, P0_PA, exit_area_m2());
    println!(
        "liftoff mass {:.0} t, thrust-to-weight {:.2}, burn {:.0} s",
        m0 / 1000.0,
        sea_level_thrust / (m0 * G0_MPS2),
        PROPELLANT_KG / mass_flow()
    );

    // Kicks from 5 s to 25 s, each sized to end at the same 26° unthrottled.
    println!("\nkick at s  kick deg  burnout km  speed m/s  max-q kPa");
    let mut speeds = Vec::new();
    for kick_start in [5.0, 10.0, 15.0, 20.0, 25.0] {
        let kick = kick_for_burnout_gamma(kick_start, 0.45);
        let states = fly(kick_start, kick, 1.0);
        let end = &states[states.len() - 1];
        let max_q = states
            .iter()
            .map(|x| dynamic_pressure(x))
            .fold(0.0, f64::max);
        println!(
            "{kick_start:>9.0} {:>9.3} {:>11.1} {:>10.1} {:>10.2}",
            kick.to_degrees(),
            end[0] / 1000.0,
            end[1],
            max_q / 1000.0
        );
        speeds.push(end[1]);
    }
    let spread = speeds
        .iter()
        .fold(0.0, |s: f64, v| s.max(v - speeds[0]).max(speeds[0] - v));
    assert!(spread < 5.0, "the kick's timing hardly matters");

    let mut opti = Opti::new();
    let kick = opti.variable(Var::new(2_f64.to_radians()).bounds(0.0, 0.2))?;
    let throttle = opti.variable(Var::new(0.8).bounds(0.4, 1.0))?;
    let states = fly(Sym::from(KICK_START_S), kick, throttle);
    for x in &states {
        opti.subject_to_le(dynamic_pressure(x) / MAX_Q_PA, 1.0)?;
    }
    let end = &states[states.len() - 1];
    opti.subject_to_ge(end[0] / MIN_BURNOUT_ALT_M, 1.0)?;
    opti.minimize(-end[1] / 1000.0);
    let sol = opti.solve(&SolveOptions::default())?;

    let (kick, throttle) = (sol.value(kick)?, sol.value(throttle)?);
    let states = fly(KICK_START_S, kick, throttle);
    let end = &states[states.len() - 1];
    let max_q = states
        .iter()
        .map(|x| dynamic_pressure(x))
        .fold(0.0, f64::max);
    println!(
        "\noptimum: kick {:.3} deg at {KICK_START_S} s, bucket at {:.1} % throttle",
        kick.to_degrees(),
        throttle * 100.0
    );
    println!(
        "  burnout at {:.2} km, {:.1} m/s, {:.2} deg; max-q {:.2} kPa",
        end[0] / 1000.0,
        end[1],
        end[2].to_degrees(),
        max_q / 1000.0,
    );
    assert!(end[0] >= MIN_BURNOUT_ALT_M - 1.0);
    assert!(max_q <= MAX_Q_PA * (1.0 + 1e-6));
    Ok(())
}
