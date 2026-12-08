//! Pitch control of a rocket whose propellant sloshes: a rigid body with a
//! gimbaled engine and a pendulum slosh analog, closed by a PD autopilot
//! with a low-pass filter on the rate. A gain sweep picks a starting point
//! and `Opti` tunes the gains and the filter through the whole simulated
//! step response.
//!
//! The body and the pendulum are coupled through a mass matrix from their
//! kinetic energy, which is symmetric; the C++ demo's was not, so its body
//! and slosh exchanged energy that came from nowhere.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    reason = "step counts are small whole numbers"
)]

use mercury::Float;
use mercury::integrator::rk4_step;
use mercury::opti::{Opti, SolveOptions, Var};
use vulcan::oscillators::oscillator_acceleration;
use vulcan::slosh::slosh_pendulum_length_m;

/// Pitch inertia of the rigid vehicle, kg m².
const INERTIA_KGM2: f64 = 300_000.0;
/// Engine thrust, N.
const THRUST_N: f64 = 200_000.0;
/// Gimbal to centre of mass, m.
const GIMBAL_ARM_M: f64 = 4.0;
/// Gimbal limit, rad (about 5°).
const MAX_GIMBAL_RAD: f64 = 0.09;
/// Mass in the slosh mode, kg.
const SLOSH_MASS_KG: f64 = 3_000.0;
/// Slosh pendulum hinge ahead of the centre of mass, m.
const HINGE_ARM_M: f64 = 2.0;
/// Slosh damping ratio, the order of a bare tank's.
const SLOSH_ZETA: f64 = 0.05;
/// Axial acceleration under thrust, m/s².
const AXIAL_ACCEL_MPS2: f64 = 20.0;
/// Slosh frequency of the tank at that acceleration, rad/s.
const SLOSH_OMEGA_RADPS: f64 = 3.65;

/// Commanded pitch step, rad (about 3°).
const STEP_RAD: f64 = 0.05;
/// Simulated time, s.
const HORIZON_S: f64 = 5.0;
/// RK4 step, s.
const DT_S: f64 = 0.01;

/// Autopilot settings: rad of gimbal per rad of error, per rad/s of
/// filtered rate, and the rate filter's cutoff in rad/s.
#[derive(Clone, Copy)]
struct Gains<T> {
    kp: T,
    kd: T,
    cutoff_radps: T,
}

/// Gimbal angle the autopilot commands, limited to the gimbal's travel.
fn gimbal_rad<T: Float>(gains: Gains<T>, pitch: T, filtered_rate: T) -> T {
    let command = gains.kp * (T::from(STEP_RAD) - pitch) - gains.kd * filtered_rate;
    command
        .max(T::from(-MAX_GIMBAL_RAD))
        .min(T::from(MAX_GIMBAL_RAD))
}

/// Pitch and slosh accelerations for the body angle `pitch` and the
/// pendulum's angle `slosh` from the body axis.
///
/// The bob hangs a length `l` aft of a hinge an arm `r` ahead of the centre
/// of mass, so its lateral velocity is `(r - l) θ̇ - l ψ̇` and the kinetic
/// energy gives the mass matrix
/// `[[I + m (r - l)², -m l (r - l)], [-m l (r - l), m l²]]`. Thrust holds
/// the bob along the body axis, so its restoring and damping act on `ψ`,
/// written with the damped oscillator.
fn accelerations<T: Float>(gimbal: T, slosh: T, slosh_rate: T) -> (T, T) {
    let length = slosh_pendulum_length_m(SLOSH_OMEGA_RADPS, AXIAL_ACCEL_MPS2);
    let m = SLOSH_MASS_KG;
    let arm = HINGE_ARM_M - length;
    let m11 = INERTIA_KGM2 + m * arm * arm;
    let m12 = -m * length * arm;
    let m22 = m * length * length;
    // m11 m22 - m12², in which the arm cancels.
    let det = INERTIA_KGM2 * m22;

    let moment = gimbal.sin() * (THRUST_N * GIMBAL_ARM_M);
    let slosh_force = oscillator_acceleration(
        slosh,
        slosh_rate,
        T::from(SLOSH_OMEGA_RADPS),
        T::from(SLOSH_ZETA),
        T::from(0.0),
        T::from(1.0),
    ) * m22;
    let pitch_accel = (moment * m22 - slosh_force * m12) / det;
    let slosh_accel = (slosh_force * m11 - moment * m12) / det;
    (pitch_accel, slosh_accel)
}

/// The closed loop's state: pitch, pitch rate, slosh angle, slosh rate,
/// filtered rate, then the three running cost integrals.
fn closed_loop<T: Float>(gains: Gains<T>, x: &[T]) -> Vec<T> {
    let (pitch, rate, slosh, slosh_rate, filtered) = (x[0], x[1], x[2], x[3], x[4]);
    let gimbal = gimbal_rad(gains, pitch, filtered);
    let (pitch_accel, slosh_accel) = accelerations(gimbal, slosh, slosh_rate);
    let error = (T::from(STEP_RAD) - pitch) / STEP_RAD;
    let slosh_norm = slosh / STEP_RAD;
    let gimbal_norm = gimbal / MAX_GIMBAL_RAD;
    vec![
        rate,
        pitch_accel,
        slosh_rate,
        slosh_accel,
        gains.cutoff_radps * (rate - filtered),
        error * error,
        slosh_norm * slosh_norm,
        gimbal_norm * gimbal_norm,
    ]
}

/// The step response sampled every `DT_S`, each sample the full state.
fn step_response<T: Float>(gains: Gains<T>) -> Vec<Vec<T>> {
    let steps = (HORIZON_S / DT_S).round() as usize;
    let mut x = vec![T::from(0.0); 8];
    let mut trajectory = vec![x.clone()];
    for k in 0..steps {
        let t = T::from(k as f64 * DT_S);
        x = rk4_step(|_, x: &[T]| closed_loop(gains, x), &x, t, T::from(DT_S))
            .expect("the closed loop keeps its state length");
        trajectory.push(x.clone());
    }
    trajectory
}

/// Weights on the slosh and gimbal integrals against the tracking error.
const SLOSH_WEIGHT: f64 = 10.0;
const GIMBAL_WEIGHT: f64 = 0.01;

/// Tracking error plus slosh plus gimbal effort, each integrated over the
/// step response and normalized by the step or the gimbal limit.
fn cost<T: Float>(gains: Gains<T>) -> T {
    let end = step_response(gains)
        .pop()
        .expect("at least the initial state");
    end[5] + end[6] * SLOSH_WEIGHT + end[7] * GIMBAL_WEIGHT
}

/// Settling time to 2 %, overshoot in % and peak slosh in degrees.
fn metrics(gains: Gains<f64>) -> (f64, f64, f64) {
    let trajectory = step_response(gains);
    let settled = trajectory
        .iter()
        .rposition(|x| (x[0] - STEP_RAD).abs() > 0.02 * STEP_RAD)
        .map_or(0.0, |k| (k + 1) as f64 * DT_S);
    let peak = trajectory.iter().map(|x| x[0]).fold(f64::MIN, f64::max);
    let slosh = trajectory.iter().map(|x| x[2].abs()).fold(0.0, f64::max);
    (
        settled,
        100.0 * (peak / STEP_RAD - 1.0).max(0.0),
        slosh.to_degrees(),
    )
}

fn main() -> mercury::Result<()> {
    let length = slosh_pendulum_length_m(SLOSH_OMEGA_RADPS, AXIAL_ACCEL_MPS2);
    println!(
        "slosh: {:.2} Hz, pendulum {length:.2} m, {SLOSH_MASS_KG} kg; gimbal limit {:.1} deg",
        SLOSH_OMEGA_RADPS / core::f64::consts::TAU,
        MAX_GIMBAL_RAD.to_degrees()
    );

    // A sweep with the rate filter at the slosh frequency.
    println!("\n   Kp    Kd  settle s  overshoot %  slosh deg     cost");
    let mut best = (
        f64::INFINITY,
        Gains {
            kp: 0.0,
            kd: 0.0,
            cutoff_radps: 0.0,
        },
    );
    for kp in [2.0, 5.0, 10.0, 20.0] {
        for kd in [0.5, 1.0, 2.0, 4.0] {
            let gains = Gains {
                kp,
                kd,
                cutoff_radps: SLOSH_OMEGA_RADPS,
            };
            let (settle, overshoot, slosh) = metrics(gains);
            let j = cost(gains);
            println!("{kp:>5.1} {kd:>5.1} {settle:>9.2} {overshoot:>12.1} {slosh:>10.3} {j:>8.4}");
            if j < best.0 {
                best = (j, gains);
            }
        }
    }
    let (sweep_cost, start) = best;
    println!(
        "best of the sweep: Kp {}, Kd {}, cost {sweep_cost:.4}",
        start.kp, start.kd
    );

    // Opti differentiates the cost through all 500 RK4 steps.
    let mut opti = Opti::new();
    let kp = opti.variable(Var::new(start.kp).bounds(0.5, 50.0))?;
    let kd = opti.variable(Var::new(start.kd).bounds(0.1, 20.0))?;
    let cutoff = opti.variable(Var::new(start.cutoff_radps).bounds(0.5, 100.0))?;
    opti.minimize(cost(Gains {
        kp,
        kd,
        cutoff_radps: cutoff,
    }));
    let sol = opti.solve(&SolveOptions::default())?;
    let tuned = Gains {
        kp: sol.value(kp)?,
        kd: sol.value(kd)?,
        cutoff_radps: sol.value(cutoff)?,
    };
    let tuned_cost = cost(tuned);
    let (settle, overshoot, slosh) = metrics(tuned);
    println!(
        "\ntuned: Kp {:.3}, Kd {:.3}, rate filter {:.2} rad/s",
        tuned.kp, tuned.kd, tuned.cutoff_radps
    );
    println!(
        "  cost {tuned_cost:.4}, settles in {settle:.2} s, overshoot {overshoot:.1} %, peak slosh {slosh:.3} deg"
    );
    assert!(tuned_cost < sweep_cost);

    // Every gain is inside its bounds, so the cost must be stationary
    // there: central differences of the f64 simulation agree.
    let perturbed = |i: usize, h: f64| {
        let mut g = tuned;
        match i {
            0 => g.kp += h,
            1 => g.kd += h,
            _ => g.cutoff_radps += h,
        }
        cost(g)
    };
    for (i, (name, value)) in [
        ("Kp", tuned.kp),
        ("Kd", tuned.kd),
        ("cutoff", tuned.cutoff_radps),
    ]
    .into_iter()
    .enumerate()
    {
        let h = 1e-4 * value;
        let slope = (perturbed(i, h) - perturbed(i, -h)) / (2.0 * h);
        println!("  d(cost)/d({name}) x {name} = {:.1e}", slope * value);
        assert!((slope * value).abs() < 1e-4 * tuned_cost);
    }
    Ok(())
}
