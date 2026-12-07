//! The quantities of a two-body orbit of semi-major axis `a`, in a field
//! of gravitational parameter `GM` (Vallado, *Fundamentals of
//! Astrodynamics and Applications*, 4th ed., ch. 1–2).
//!
//! ```
//! use vulcan::orbital::quantities::{circular_speed_mps, escape_speed_mps, period_s};
//!
//! let gm = 3.986_004_418e14;
//! // Low Earth orbit: about 92 minutes and 7.7 km/s.
//! assert!((period_s(6.778e6, gm) / 60.0 - 92.6).abs() < 0.1);
//! assert!((circular_speed_mps(6.778e6, gm) - 7_669.0).abs() < 1.0);
//! // Escape speed is √2 times circular speed.
//! let ratio = escape_speed_mps(6.778e6, gm) / circular_speed_mps(6.778e6, gm);
//! assert!((ratio - 2f64.sqrt()).abs() < 1e-15);
//! ```

use atlas::Float;
use core::f64::consts::TAU;

/// Orbital period, `T = 2π sqrt(a³ / GM)`, in s.
pub fn period_s<T: Float>(semi_major_axis_m: T, gm_m3ps2: f64) -> T {
    T::from(TAU) / mean_motion_radps(semi_major_axis_m, gm_m3ps2)
}

/// Mean motion, `n = sqrt(GM / a³)`, in rad/s.
pub fn mean_motion_radps<T: Float>(semi_major_axis_m: T, gm_m3ps2: f64) -> T {
    (T::from(gm_m3ps2) / semi_major_axis_m.powi(3)).sqrt()
}

/// Speed at radius `radius_m` on an orbit of semi-major axis
/// `semi_major_axis_m`, the vis-viva equation `v = sqrt(GM (2/r - 1/a))`,
/// in m/s; `a < 0` for a hyperbola.
pub fn vis_viva_speed_mps<T: Float>(radius_m: T, semi_major_axis_m: T, gm_m3ps2: f64) -> T {
    ((T::from(2.0) / radius_m - T::from(1.0) / semi_major_axis_m) * gm_m3ps2).sqrt()
}

/// Specific orbital energy, `ε = -GM / (2a)`, in J/kg: negative when
/// bound.
pub fn specific_energy_jpkg<T: Float>(semi_major_axis_m: T, gm_m3ps2: f64) -> T {
    T::from(-0.5 * gm_m3ps2) / semi_major_axis_m
}

/// Escape speed at radius `radius_m`, `v = sqrt(2 GM / r)`, in m/s.
pub fn escape_speed_mps<T: Float>(radius_m: T, gm_m3ps2: f64) -> T {
    (T::from(2.0 * gm_m3ps2) / radius_m).sqrt()
}

/// Circular orbit speed at radius `radius_m`, `v = sqrt(GM / r)`, in m/s.
pub fn circular_speed_mps<T: Float>(radius_m: T, gm_m3ps2: f64) -> T {
    (T::from(gm_m3ps2) / radius_m).sqrt()
}

/// Semi-latus rectum, `p = a (1 - e²)`, in m.
pub fn semi_latus_rectum_m<T: Float>(semi_major_axis_m: T, eccentricity: T) -> T {
    semi_major_axis_m * (-eccentricity * eccentricity + 1.0)
}

/// Radius at true anomaly `true_anomaly_rad`, the conic equation
/// `r = p / (1 + e cos ν)`, in m.
pub fn radius_at_true_anomaly_m<T: Float>(
    semi_major_axis_m: T,
    eccentricity: T,
    true_anomaly_rad: T,
) -> T {
    semi_latus_rectum_m(semi_major_axis_m, eccentricity)
        / (eccentricity * true_anomaly_rad.cos() + 1.0)
}
