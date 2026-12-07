//! The exponential atmosphere: an isothermal atmosphere in which pressure
//! and density both fall as `exp(-z / H)` with one scale height `H`.
//!
//! It is smooth everywhere and cheap, which suits trajectory optimization
//! and navigation models; [`ussa1976`](super::ussa1976) is the truth. The
//! default [`STANDARD`] uses the standard's sea-level values and
//! `H = 8500 m`, which keeps density within 10 % of the 1976 standard
//! below 12 km. Above, the real stratosphere is colder than the model
//! assumes, and the model's density is 31 % high at 20 km and 3.3 times the
//! standard's at 50 km.
//!
//! ```
//! use vulcan::atmosphere::exponential::{ExponentialAtmosphere, STANDARD};
//!
//! // One scale height up, density is ρ₀ / e.
//! let rho = STANDARD.density_kgpm3(8_500.0);
//! assert!((rho - 1.225 / core::f64::consts::E).abs() < 1e-12);
//! // And back.
//! assert!((STANDARD.altitude_from_density_m(rho) - 8_500.0).abs() < 1e-9);
//!
//! // A thinner model, for Mars-like scale heights.
//! let mars = ExponentialAtmosphere { scale_height_m: 11_100.0, ..STANDARD };
//! assert!(mars.density_kgpm3(10_000.0) > STANDARD.density_kgpm3(10_000.0));
//! ```

use atlas::Float;

use super::{AtmosphereState, sutherland_viscosity_pas};
use crate::constants::atmosphere::{GAMMA, P0_PA, R_AIR_JPKGK, RHO0_KGPM3, T0_K};
use crate::constants::physics::G0_MPS2;

/// An isothermal exponential atmosphere.
///
/// Pressure and density are `P₀ exp(-z / H)` and `ρ₀ exp(-z / H)`, so
/// `P / ρ` is constant and so are temperature and the speed of sound. The
/// parameters are independent: the model does not force
/// `P₀ = ρ₀ R T₀`, so a fit to data can choose each. Speed of sound and
/// viscosity follow [`temperature_k`](Self::temperature_k), with air's
/// `γ` and `R`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ExponentialAtmosphere {
    /// Scale height `H`, in m.
    pub scale_height_m: f64,
    /// Density at zero altitude, in kg/m³.
    pub density0_kgpm3: f64,
    /// Pressure at zero altitude, in Pa.
    pub pressure0_pa: f64,
    /// The constant temperature, in K.
    pub temperature_k: f64,
    /// The constant acceleration of gravity, in m/s².
    pub gravity_mps2: f64,
}

/// Sea-level values of the U.S. Standard Atmosphere 1976 with
/// `H = 8500 m`, the C++ Vulcan's default.
pub const STANDARD: ExponentialAtmosphere = ExponentialAtmosphere {
    scale_height_m: 8_500.0,
    density0_kgpm3: RHO0_KGPM3,
    pressure0_pa: P0_PA,
    temperature_k: T0_K,
    gravity_mps2: G0_MPS2,
};

/// The scale height of an isothermal atmosphere at `temperature_k`,
/// `H = R T / g₀` with the 1976 standard's `R` for air, in m: 8434.5 m at
/// 288.15 K.
pub fn isothermal_scale_height_m<T: Float>(temperature_k: T) -> T {
    temperature_k * (R_AIR_JPKGK / G0_MPS2)
}

impl ExponentialAtmosphere {
    /// `exp(-z / H)` at geometric altitude `z_m`.
    fn decay<T: Float>(&self, z_m: T) -> T {
        (z_m / -self.scale_height_m).exp()
    }

    /// Density at geometric altitude `z_m`, `ρ₀ exp(-z / H)`, in kg/m³.
    pub fn density_kgpm3<T: Float>(&self, z_m: T) -> T {
        self.decay(z_m) * self.density0_kgpm3
    }

    /// Pressure at geometric altitude `z_m`, `P₀ exp(-z / H)`, in Pa.
    pub fn pressure_pa<T: Float>(&self, z_m: T) -> T {
        self.decay(z_m) * self.pressure0_pa
    }

    /// The geometric altitude at which density is `density_kgpm3`,
    /// `-H ln(ρ / ρ₀)`, in m. NaN for a negative density, `+∞` for zero.
    pub fn altitude_from_density_m<T: Float>(&self, density_kgpm3: T) -> T {
        (density_kgpm3 / self.density0_kgpm3).ln() * -self.scale_height_m
    }

    /// The geometric altitude at which pressure is `pressure_pa`,
    /// `-H ln(P / P₀)`, in m. NaN for a negative pressure, `+∞` for zero.
    pub fn altitude_from_pressure_m<T: Float>(&self, pressure_pa: T) -> T {
        (pressure_pa / self.pressure0_pa).ln() * -self.scale_height_m
    }

    /// Speed of sound at the model's temperature, `sqrt(γ R T)` for air,
    /// the same at every altitude, in m/s. Like the other parameters it
    /// is a constant, so it is a plain `f64`.
    pub fn speed_of_sound_mps(&self) -> f64 {
        Float::sqrt(GAMMA * R_AIR_JPKGK * self.temperature_k)
    }

    /// Every property at geometric altitude `z_m`. Temperature, speed of
    /// sound, gravity and viscosity are the model's constants.
    pub fn state<T: Float>(&self, z_m: T) -> AtmosphereState<T> {
        let decay = self.decay(z_m);
        AtmosphereState {
            temperature_k: T::from(self.temperature_k),
            pressure_pa: decay * self.pressure0_pa,
            density_kgpm3: decay * self.density0_kgpm3,
            speed_of_sound_mps: T::from(self.speed_of_sound_mps()),
            gravity_mps2: T::from(self.gravity_mps2),
            dynamic_viscosity_pas: sutherland_viscosity_pas(T::from(self.temperature_k)),
        }
    }
}
