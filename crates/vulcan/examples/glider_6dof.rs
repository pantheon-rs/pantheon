//! A minimal 6-DOF flight: an unpowered small aircraft released from its
//! trimmed glide with a bank and sideslip disturbance, flown on vulcan's
//! rigid-body equations with coefficients from an atlas lift table and
//! stability derivatives, through `aero_forces`.
//!
//! The aircraft is roughly Beard and McLain's Aerosonde (*Small Unmanned
//! Aircraft*, 2012, app. E) without its engine, with `C_m0` raised so it
//! trims at a usable lift coefficient. Over a flat, non-rotating Earth,
//! NED counts as inertial, which suits a two-minute flight. The lift curve
//! is a table that stalls past 14°; drag is a parabolic polar; the moments
//! are linear in angle of attack, sideslip and the nondimensional rates.
//!
//! The run checks what the model predicts. Trim is where `C_m = 0`, at
//! `α* = -C_m0 / C_mα`; the glide then settles to a flight-path angle of
//! `-atan(C_D / C_L)` at `α*`, the bank and sideslip disturbance dies out
//! (the aircraft is laterally stable), and the attitude quaternion stays
//! unit length.

#![allow(clippy::doc_markdown, reason = "author names in the sources")]

use atlas::linalg::{SVector, Vector3};
use atlas::quaternion::Quaternion;
use atlas::table::Table1;
use vulcan::aero_forces::{
    MomentCoefficients, ReferenceGeometry, WindForceCoefficients, nondimensional_rates, wrench,
};
use vulcan::air_data;
use vulcan::atmosphere::ussa1976;
use vulcan::mass::MassProperties;
use vulcan::rigid_body::{RigidBodyState, derivative};

const MASS_KG: f64 = 13.5;
const G_MPS2: f64 = 9.806_65;

// Longitudinal and lateral-directional coefficients, per rad.
const CD0: f64 = 0.03;
const K_POLAR: f64 = 0.05;
const CM0: f64 = 0.04;
const CM_ALPHA: f64 = -0.38;
const CM_Q: f64 = -3.6;
const CY_BETA: f64 = -0.98;
const CL_BETA: f64 = -0.12;
const CL_P: f64 = -0.26;
const CL_R: f64 = 0.14;
const CN_BETA: f64 = 0.25;
const CN_P: f64 = 0.022;
const CN_R: f64 = -0.35;

/// Lift coefficient against angle of attack: `0.28 + 3.45 α` up to 14°,
/// then a stall break.
fn lift_table() -> Table1<6> {
    let alpha_deg = [-10.0, 0.0, 10.0, 14.0, 18.0, 25.0];
    let cl = [-0.322, 0.28, 0.882, 1.123, 0.95, 0.8];
    let alpha = alpha_deg.map(f64::to_radians);
    Table1::new(alpha, cl).expect("a valid table")
}

struct Glider {
    body: MassProperties<f64>,
    geometry: ReferenceGeometry<f64>,
    lift: Table1<6>,
}

impl Glider {
    /// The 13-vector derivative: gravity plus the aerodynamic wrench.
    fn rate(&self, x: &SVector<f64, 13>) -> SVector<f64, 13> {
        let s = RigidBodyState::from_vector(x);
        let altitude_m = -s.r_m.z;
        // Still air: the air-relative velocity is the body velocity.
        let air = air_data::air_data(
            &ussa1976::state(altitude_m),
            &s.v_body_mps,
            self.geometry.chord_m,
        );
        let rates = nondimensional_rates(&s.omega_body_radps, air.airspeed_mps, &self.geometry);
        let cl = self.lift.eval(air.alpha_rad);
        let forces = WindForceCoefficients {
            drag: CD0 + K_POLAR * cl * cl,
            side: CY_BETA * air.beta_rad,
            lift: cl,
        };
        let moments = MomentCoefficients {
            roll: CL_BETA * air.beta_rad + CL_P * rates.x + CL_R * rates.z,
            pitch: CM0 + CM_ALPHA * air.alpha_rad + CM_Q * rates.y,
            yaw: CN_BETA * air.beta_rad + CN_P * rates.x + CN_R * rates.z,
        };
        let aero = wrench(&air, &self.geometry, &self.body.cg_m, &forces, &moments);
        let gravity_body =
            s.q_ref_from_body
                .conjugate()
                .rotate(&Vector3::new(0.0, 0.0, MASS_KG * G_MPS2));
        derivative(
            &s,
            &(aero.force_body_n + gravity_body),
            &aero.moment_body_nm,
            &self.body,
        )
        .to_vector()
    }
}

/// One classical Runge-Kutta step, renormalizing the quaternion after.
fn rk4(glider: &Glider, x: &SVector<f64, 13>, dt: f64) -> SVector<f64, 13> {
    let k1 = glider.rate(x);
    let k2 = glider.rate(&(x + k1 * (dt / 2.0)));
    let k3 = glider.rate(&(x + k2 * (dt / 2.0)));
    let k4 = glider.rate(&(x + k3 * dt));
    let mut s = RigidBodyState::from_vector(&(x + (k1 + k2 * 2.0 + k3 * 2.0 + k4) * (dt / 6.0)));
    s.q_ref_from_body = s.q_ref_from_body.normalized();
    s.to_vector()
}

fn main() {
    let glider = Glider {
        body: MassProperties::from_products(
            MASS_KG,
            Vector3::zeros(),
            [0.8244, 1.135, 1.759],
            [0.0, 0.1204, 0.0],
        ),
        geometry: ReferenceGeometry {
            area_m2: 0.55,
            chord_m: 0.18994,
            span_m: 2.8956,
            moment_ref_body_m: Vector3::zeros(),
        },
        lift: lift_table(),
    };
    glider.body.check_physical().expect("a physical body");

    // The trimmed glide the model predicts.
    let alpha_trim = -CM0 / CM_ALPHA;
    let lift_trim = glider.lift.eval(alpha_trim);
    let drag_trim = CD0 + K_POLAR * lift_trim * lift_trim;
    let gamma_trim = -(drag_trim / lift_trim).atan();
    let rho = ussa1976::state(1_000.0).density_kgpm3;
    let speed_trim = (2.0 * MASS_KG * G_MPS2 * gamma_trim.cos()
        / (rho * glider.geometry.area_m2 * lift_trim))
        .sqrt();
    println!(
        "trim: α {:.2}°, C_L {lift_trim:.3}, L/D {:.1}, γ {:.2}°, V {speed_trim:.1} m/s",
        alpha_trim.to_degrees(),
        lift_trim / drag_trim,
        gamma_trim.to_degrees()
    );

    // Released at 1000 m from that glide, banked 15° with 3° of sideslip.
    let (bank, slip) = (15_f64.to_radians(), 3_f64.to_radians());
    let state = RigidBodyState {
        r_m: Vector3::new(0.0, 0.0, -1_000.0),
        v_body_mps: Vector3::new(
            alpha_trim.cos() * slip.cos(),
            slip.sin(),
            alpha_trim.sin() * slip.cos(),
        ) * speed_trim,
        q_ref_from_body: Quaternion::from_euler(bank, alpha_trim + gamma_trim, 0.0),
        omega_body_radps: Vector3::zeros(),
    };

    let dt = 0.01;
    let mut x = state.to_vector();
    println!(
        "{:>6} {:>8} {:>7} {:>7} {:>7} {:>7}",
        "t (s)", "alt (m)", "V", "γ (°)", "φ (°)", "β (°)"
    );
    for step in 0..=12_000 {
        let s = RigidBodyState::from_vector(&x);
        if step % 1_000 == 0 {
            let v_ned = s.v_ref_mps();
            let gamma = (-v_ned.z).atan2(v_ned.x.hypot(v_ned.y));
            let euler = s.q_ref_from_body.to_euler();
            let (_, beta) = air_data::alpha_beta_rad(&s.v_body_mps);
            println!(
                "{:>6.0} {:>8.1} {:>7.2} {:>7.2} {:>7.2} {:>7.2}",
                f64::from(step) * dt,
                -s.r_m.z,
                v_ned.norm(),
                gamma.to_degrees(),
                euler.x.to_degrees(),
                beta.to_degrees()
            );
        }
        if step < 12_000 {
            x = rk4(&glider, &x, dt);
        }
    }

    let s = RigidBodyState::from_vector(&x);
    let v_ned = s.v_ref_mps();
    let gamma = (-v_ned.z).atan2(v_ned.x.hypot(v_ned.y));
    let (alpha, beta) = air_data::alpha_beta_rad(&s.v_body_mps);
    let bank_end = s.q_ref_from_body.to_euler().x;
    assert!(
        (gamma - gamma_trim).abs() < 0.3_f64.to_radians(),
        "γ {gamma}"
    );
    assert!(
        (alpha - alpha_trim).abs() < 0.3_f64.to_radians(),
        "α {alpha}"
    );
    assert!(beta.abs() < 0.1_f64.to_radians(), "β {beta}");
    assert!(bank_end.abs() < 1_f64.to_radians(), "φ {bank_end}");
    assert!((s.q_ref_from_body.norm() - 1.0).abs() < 1e-12);
}
