//! Atmosphere models: the [U.S. Standard Atmosphere 1976](ussa1976) and an
//! [`exponential`] model, returning one [`AtmosphereState`].
//!
//! Both models take geometric altitude in meters and share the state type
//! and [`sutherland_viscosity_pas`], so a truth model and a navigation
//! model can pick different fidelities behind one interface.
//!
//! ```
//! use vulcan::atmosphere::{exponential, ussa1976};
//!
//! let standard = ussa1976::state(5_000.0);
//! let simple = exponential::STANDARD.state(5_000.0);
//! // At 5 km the exponential model is within 10 % of the standard's density.
//! assert!((simple.density_kgpm3 / standard.density_kgpm3 - 1.0).abs() < 0.1);
//! ```

pub mod exponential;
pub mod ussa1976;

use atlas::Float;

/// Sutherland's `β` for air, in kg/(s m K^½) (U.S. Standard Atmosphere
/// 1976, eq. 51).
pub const SUTHERLAND_BETA: f64 = 1.458e-6;
/// Sutherland's constant `S` for air, in K (U.S. Standard Atmosphere 1976,
/// eq. 51).
pub const SUTHERLAND_S_K: f64 = 110.4;

/// The atmosphere at one altitude, from any model of this module.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AtmosphereState<T> {
    /// Kinetic temperature, in K.
    pub temperature_k: T,
    /// Pressure, in Pa.
    pub pressure_pa: T,
    /// Density, in kg/m³.
    pub density_kgpm3: T,
    /// Speed of sound, in m/s.
    pub speed_of_sound_mps: T,
    /// Acceleration of gravity the model assumes, in m/s².
    pub gravity_mps2: T,
    /// Dynamic viscosity, in Pa s.
    pub dynamic_viscosity_pas: T,
}

/// Dynamic viscosity of air at temperature `t_k` by Sutherland's law,
/// `μ = β T^{3/2} / (T + S)` (U.S. Standard Atmosphere 1976, eq. 51), in
/// Pa s.
///
/// ```
/// use vulcan::atmosphere::sutherland_viscosity_pas;
///
/// // The standard's sea-level value, 1.7894e-5 Pa s.
/// assert!((sutherland_viscosity_pas(288.15) - 1.789_4e-5).abs() < 5e-10);
/// ```
pub fn sutherland_viscosity_pas<T: Float>(t_k: T) -> T {
    t_k * t_k.sqrt() * SUTHERLAND_BETA / (t_k + SUTHERLAND_S_K)
}
