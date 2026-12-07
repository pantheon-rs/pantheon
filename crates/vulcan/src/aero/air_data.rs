//! Air data: airspeed, dynamic pressure, Mach and Reynolds numbers, angle
//! of attack and sideslip.
//!
//! The angles follow the usual flight-mechanics convention for a body
//! frame with x forward, y right and z down, from the air-relative
//! velocity `(u, v, w)` in that frame:
//!
//! - angle of attack `α = atan2(w, u)`, positive nose up relative to the
//!   air velocity;
//! - sideslip `β = atan2(v, sqrt(u² + w²))`, positive with the relative
//!   wind from the right.
//!
//! ```
//! use atlas::linalg::Vector3;
//! use vulcan::air_data;
//! use vulcan::atmosphere::ussa1976;
//!
//! let atmosphere = ussa1976::state(10_000.0);
//! // 250 m/s forward, 5 m/s down through the air: α ≈ 1.15°.
//! let v_air_body_mps = Vector3::new(250.0, 0.0, 5.0);
//! let data = air_data::air_data(&atmosphere, &v_air_body_mps, 3.0);
//! assert!((data.mach - 0.835).abs() < 1e-3);
//! assert!((data.alpha_rad.to_degrees() - 1.146).abs() < 1e-3);
//! assert_eq!(data.beta_rad, 0.0);
//! ```

use atlas::linalg::{Vector3, norm};
use atlas::{Float, if_else, lt};

use crate::atmosphere::AtmosphereState;

/// Below this airspeed squared, in m²/s², the angles are taken as zero.
const STILL_AIR_MPS2: f64 = 1e-20;

/// The air-data state of a vehicle at one instant.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AirData<T> {
    /// Airspeed, the norm of the air-relative velocity, in m/s.
    pub airspeed_mps: T,
    /// Dynamic pressure `ρ V² / 2`, in Pa.
    pub dynamic_pressure_pa: T,
    /// Mach number `V / a`.
    pub mach: T,
    /// Reynolds number `ρ V L / μ` for the reference length given.
    pub reynolds: T,
    /// Angle of attack, in rad.
    pub alpha_rad: T,
    /// Sideslip, in rad.
    pub beta_rad: T,
}

/// Dynamic pressure `q = ρ V² / 2`, in Pa.
pub fn dynamic_pressure_pa<T: Float>(density_kgpm3: T, airspeed_mps: T) -> T {
    density_kgpm3 * airspeed_mps * airspeed_mps * 0.5
}

/// Mach number `V / a`.
pub fn mach<T: Float>(airspeed_mps: T, speed_of_sound_mps: T) -> T {
    airspeed_mps / speed_of_sound_mps
}

/// Reynolds number `ρ V L / μ` for reference length `length_m`.
pub fn reynolds<T: Float>(
    density_kgpm3: T,
    airspeed_mps: T,
    length_m: T,
    dynamic_viscosity_pas: T,
) -> T {
    density_kgpm3 * airspeed_mps * length_m / dynamic_viscosity_pas
}

/// The air-relative velocity, ground velocity less wind velocity, both in
/// one frame, in m/s.
pub fn air_velocity_mps<T: Float>(
    v_ground_mps: &Vector3<T>,
    v_wind_mps: &Vector3<T>,
) -> Vector3<T> {
    v_ground_mps - v_wind_mps
}

/// Airspeed, the norm of the air-relative velocity, in m/s. Its
/// derivative is undefined at zero airspeed.
pub fn airspeed_mps<T: Float>(v_air_mps: &Vector3<T>) -> T {
    norm(v_air_mps)
}

/// Angle of attack and sideslip from the air-relative velocity in body
/// axes (x forward, y right, z down), `(atan2(w, u), atan2(v, sqrt(u² +
/// w²)))`, in rad.
///
/// Both angles are zero below an airspeed of 1e-10 m/s, so a vehicle at
/// rest gets finite angles with finite derivatives. Unlike the C++
/// Vulcan's `asin(v / V)`, sideslip as an `atan2` is accurate near ±90°
/// and never takes `asin` of a rounded value above 1. With `u = w = 0`
/// and `v ≠ 0` (pure sideways flight) the angles are finite but `α` is
/// undefined and its derivative is not finite.
pub fn alpha_beta_rad<T: Float>(v_air_body_mps: &Vector3<T>) -> (T, T) {
    let (u, v, w) = (v_air_body_mps.x, v_air_body_mps.y, v_air_body_mps.z);
    let still = lt(u * u + v * v + w * w, T::from(STILL_AIR_MPS2));
    // A stand-in forward velocity at rest keeps every arm finite.
    let u = if_else(still, T::one(), u);
    let v = if_else(still, T::zero(), v);
    let w = if_else(still, T::zero(), w);
    (w.atan2(u), v.atan2(u.hypot(w)))
}

/// Every air-data quantity from the atmosphere at the vehicle, its
/// air-relative velocity in body axes and a reference length for the
/// Reynolds number.
pub fn air_data<T: Float>(
    atmosphere: &AtmosphereState<T>,
    v_air_body_mps: &Vector3<T>,
    length_m: T,
) -> AirData<T> {
    let airspeed = airspeed_mps(v_air_body_mps);
    let (alpha_rad, beta_rad) = alpha_beta_rad(v_air_body_mps);
    AirData {
        airspeed_mps: airspeed,
        dynamic_pressure_pa: dynamic_pressure_pa(atmosphere.density_kgpm3, airspeed),
        mach: mach(airspeed, atmosphere.speed_of_sound_mps),
        reynolds: reynolds(
            atmosphere.density_kgpm3,
            airspeed,
            length_m,
            atmosphere.dynamic_viscosity_pas,
        ),
        alpha_rad,
        beta_rad,
    }
}
