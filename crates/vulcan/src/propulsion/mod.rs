//! Propulsion relations: rocket thrust, specific impulse and the rocket
//! equation; thrust with altitude; electric propulsion from power; and
//! air-breathing fuel flow with the Breguet range and endurance.
//!
//! These are closed forms (Sutton & Biblarz, *Rocket Propulsion
//! Elements*, 9th ed., ch. 2–3; Anderson, *Aircraft Performance and
//! Design*, ch. 5). Thrust curves and engine tables are vehicle data and
//! live with the vehicle. Units are in the names; specific impulse is in
//! seconds against standard gravity `g₀`, and thrust-specific fuel
//! consumption is mass-specific, in kg/(N s).
//!
//! The relations hold for physical inputs, which the caller checks where
//! a vehicle is set up: masses positive with the final mass no more than
//! the initial, exhaust velocities, flows, specific impulses and fuel
//! consumptions positive, and power and efficiency not negative. They
//! stay branch-free so they trace; outside that domain they return
//! infinities or NaN rather than an error.
//!
//! ```
//! use vulcan::propulsion::{delta_v_mps, exhaust_velocity_mps, propellant_mass_kg};
//!
//! // A stage of 450 s Isp burning from 100 t to 40 t.
//! let ve = exhaust_velocity_mps(450.0);
//! let dv = delta_v_mps(ve, 100_000.0, 40_000.0);
//! assert!((dv - 4_043.6).abs() < 0.1);
//! // The propellant that buys that Δv is the 60 t burned.
//! assert!((propellant_mass_kg(dv, 100_000.0, ve) - 60_000.0).abs() < 1e-8);
//! ```

use atlas::Float;

use crate::constants::physics::G0_MPS2;

/// Effective exhaust velocity of specific impulse `isp_s`, `c = Isp g₀`,
/// in m/s.
pub fn exhaust_velocity_mps<T: Float>(isp_s: T) -> T {
    isp_s * G0_MPS2
}

/// Specific impulse of thrust `thrust_n` at mass flow `mass_flow_kgps`,
/// `Isp = F / (ṁ g₀)`, in s.
pub fn specific_impulse_s<T: Float>(thrust_n: T, mass_flow_kgps: T) -> T {
    thrust_n / (mass_flow_kgps * G0_MPS2)
}

/// Thrust of mass flow `mass_flow_kgps` at effective exhaust velocity
/// `exhaust_velocity_mps`, `F = ṁ c`, in N.
pub fn thrust_n<T: Float>(mass_flow_kgps: T, exhaust_velocity_mps: T) -> T {
    mass_flow_kgps * exhaust_velocity_mps
}

/// Mass flow for thrust `thrust_n` at effective exhaust velocity
/// `exhaust_velocity_mps`, `ṁ = F / c`, in kg/s.
pub fn mass_flow_kgps<T: Float>(thrust_n: T, exhaust_velocity_mps: T) -> T {
    thrust_n / exhaust_velocity_mps
}

/// Burn time of `propellant_kg` at constant mass flow, `t = m_p / ṁ`,
/// in s.
pub fn burn_time_s<T: Float>(propellant_kg: T, mass_flow_kgps: T) -> T {
    propellant_kg / mass_flow_kgps
}

/// The rocket equation: velocity gained burning from `initial_mass_kg`
/// to `final_mass_kg` at effective exhaust velocity
/// `exhaust_velocity_mps`, `Δv = c ln(m₀ / m_f)`, in m/s.
pub fn delta_v_mps<T: Float>(exhaust_velocity_mps: T, initial_mass_kg: T, final_mass_kg: T) -> T {
    exhaust_velocity_mps * (initial_mass_kg / final_mass_kg).ln()
}

/// Propellant burned for `delta_v_mps` from `initial_mass_kg`, the rocket
/// equation inverted: `m_p = m₀ (1 - e^(-Δv / c))`, computed with
/// `expm1` so small `Δv` keeps its digits, in kg.
pub fn propellant_mass_kg<T: Float>(
    delta_v_mps: T,
    initial_mass_kg: T,
    exhaust_velocity_mps: T,
) -> T {
    -((-delta_v_mps / exhaust_velocity_mps).exp_m1() * initial_mass_kg)
}

/// Thrust from the nozzle flow, `F = ṁ v_e + (p_e - p_a) A_e`, in N.
///
/// Momentum thrust of exit velocity `exit_velocity_mps`, and pressure
/// thrust of exit pressure `exit_pressure_pa` against ambient
/// `ambient_pressure_pa` over exit area `exit_area_m2` (Sutton ch. 2).
pub fn nozzle_thrust_n<T: Float>(
    mass_flow_kgps: T,
    exit_velocity_mps: T,
    exit_pressure_pa: T,
    ambient_pressure_pa: T,
    exit_area_m2: T,
) -> T {
    mass_flow_kgps * exit_velocity_mps + (exit_pressure_pa - ambient_pressure_pa) * exit_area_m2
}

/// Thrust at ambient pressure, `F = F_vac - p_a A_e`, in N.
///
/// For an engine of vacuum thrust `vacuum_thrust_n` and exit area
/// `exit_area_m2` at ambient pressure `ambient_pressure_pa`: it is
/// [`nozzle_thrust_n`] less its value at `p_a = 0`.
pub fn thrust_at_pressure_n<T: Float>(
    vacuum_thrust_n: T,
    ambient_pressure_pa: T,
    exit_area_m2: T,
) -> T {
    vacuum_thrust_n - ambient_pressure_pa * exit_area_m2
}

/// Thrust coefficient `C_F = F / (p_c A_t)` of thrust `thrust_n` at
/// chamber pressure `chamber_pressure_pa` and throat area
/// `throat_area_m2` (Sutton ch. 3), dimensionless.
pub fn thrust_coefficient<T: Float>(thrust_n: T, chamber_pressure_pa: T, throat_area_m2: T) -> T {
    thrust_n / (chamber_pressure_pa * throat_area_m2)
}

/// Characteristic velocity `c* = p_c A_t / ṁ` (Sutton ch. 3), in
/// m/s: the combustion's share of performance, as `C_F` is the nozzle's;
/// `c = C_F c*`.
pub fn characteristic_velocity_mps<T: Float>(
    chamber_pressure_pa: T,
    throat_area_m2: T,
    mass_flow_kgps: T,
) -> T {
    chamber_pressure_pa * throat_area_m2 / mass_flow_kgps
}

/// Thrust of an electric thruster, `F = 2 η P / c`, in N.
///
/// For input power `power_w`, overall efficiency `efficiency` and
/// exhaust velocity `exhaust_velocity_mps`: the jet power
/// `½ ṁ c² = F c / 2` is `η P` (Sutton ch. 17).
pub fn electric_thrust_n<T: Float>(power_w: T, efficiency: T, exhaust_velocity_mps: T) -> T {
    power_w * efficiency * 2.0 / exhaust_velocity_mps
}

/// Mass flow of an electric thruster, `ṁ = 2 η P / c²`, in kg/s.
pub fn electric_mass_flow_kgps<T: Float>(power_w: T, efficiency: T, exhaust_velocity_mps: T) -> T {
    power_w * efficiency * 2.0 / (exhaust_velocity_mps * exhaust_velocity_mps)
}

/// Exhaust velocity of an electric thruster at mass flow
/// `mass_flow_kgps`, `c = sqrt(2 η P / ṁ)`, in m/s.
pub fn electric_exhaust_velocity_mps<T: Float>(power_w: T, efficiency: T, mass_flow_kgps: T) -> T {
    (power_w * efficiency * 2.0 / mass_flow_kgps).sqrt()
}

/// Fuel mass flow of an air-breathing engine at thrust `thrust_n` with
/// thrust-specific fuel consumption `tsfc_kgpns`, `ṁ_f = TSFC F`, in
/// kg/s.
pub fn fuel_flow_kgps<T: Float>(thrust_n: T, tsfc_kgpns: T) -> T {
    tsfc_kgpns * thrust_n
}

/// Breguet range of a jet, `R = V / (TSFC g₀) · L/D · ln(m₀ / m₁)`, in m.
///
/// Cruising at `speed_mps` and lift-to-drag ratio `lift_to_drag` from
/// mass `initial_mass_kg` to `final_mass_kg`, with the weight-specific
/// consumption `c = TSFC g₀` (Anderson ch. 5).
pub fn breguet_range_m<T: Float>(
    speed_mps: T,
    tsfc_kgpns: T,
    lift_to_drag: T,
    initial_mass_kg: T,
    final_mass_kg: T,
) -> T {
    speed_mps * breguet_endurance_s(tsfc_kgpns, lift_to_drag, initial_mass_kg, final_mass_kg)
}

/// Breguet endurance of a jet, `E = 1 / (TSFC g₀) · L/D · ln(m₀ / m₁)`,
/// in s (Anderson ch. 5).
pub fn breguet_endurance_s<T: Float>(
    tsfc_kgpns: T,
    lift_to_drag: T,
    initial_mass_kg: T,
    final_mass_kg: T,
) -> T {
    lift_to_drag * (initial_mass_kg / final_mass_kg).ln() / (tsfc_kgpns * G0_MPS2)
}
