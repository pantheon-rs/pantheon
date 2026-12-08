//! The mean wind: a constant wind from speed and direction, and how its
//! speed changes with height in the atmospheric boundary layer.
//!
//! Wind is the velocity of the air mass over the ground, in NED: a wind
//! with a positive north component blows toward the north. Weather reports
//! give the direction it blows *from*, clockwise from north, so a
//! northerly (from 0°) has a negative north component.
//!
//! ```
//! use vulcan::angle::deg_to_rad;
//! use vulcan::wind_profile::{
//!     ROUGHNESS_OPEN_M, log_law_factor, wind_from_direction_ned_mps,
//! };
//!
//! // A 10 m/s westerly measured at the standard 10 m mast, over open
//! // grassland, carried up to 100 m by the logarithmic profile.
//! let v_10m = wind_from_direction_ned_mps(10.0, deg_to_rad(270.0));
//! let v_100m = v_10m * log_law_factor(100.0, 10.0, ROUGHNESS_OPEN_M, 0.0);
//! assert!((v_100m.y - 13.96).abs() < 0.01);
//! ```

use atlas::linalg::Vector3;
use atlas::{Float, and, if_else, lt};

use crate::angle::wrap_to_2pi;
use crate::constants::physics::VON_KARMAN;

/// The NED wind of horizontal speed `speed_mps` blowing from
/// `from_rad`, clockwise from north: `(-V cos ψ, -V sin ψ, 0)`.
pub fn wind_from_direction_ned_mps<T: Float>(speed_mps: T, from_rad: T) -> Vector3<T> {
    Vector3::new(
        -speed_mps * from_rad.cos(),
        -speed_mps * from_rad.sin(),
        T::zero(),
    )
}

/// The horizontal speed and from-direction of the NED wind `v_wind_ned_mps`.
///
/// `(√(n² + e²), atan2(-e, -n))`, the direction clockwise from north in
/// `[0, 2π)`: the inverse of [`wind_from_direction_ned_mps`].
///
/// A calm, below 1 µm/s, has no direction; it reads as from north, with
/// finite derivatives.
pub fn wind_speed_direction<T: Float>(v_wind_ned_mps: &Vector3<T>) -> (T, T) {
    let (n, e) = (v_wind_ned_mps.x, v_wind_ned_mps.y);
    let speed2 = n * n + e * e;
    let calm = lt(speed2, T::from(CALM_MPS * CALM_MPS));
    let speed = if_else(calm, T::zero(), if_else(calm, T::one(), speed2).sqrt());
    // A stand-in keeps atan2 away from (0, 0) where it is not used.
    let from = (-e).atan2(-if_else(calm, -T::one(), n));
    (speed, if_else(calm, T::zero(), wrap_to_2pi(from)))
}

/// Below this horizontal speed, in m/s, [`wind_speed_direction`] reports
/// a calm.
const CALM_MPS: f64 = 1e-6;

/// Linear shear: the speed at `alt_m`, `V₀ + (dV/dh)(h - h₀)`, from the
/// speed `ref_speed_mps` at `ref_alt_m` and the shear `shear_per_s`.
pub fn linear_shear_mps<T: Float>(alt_m: T, ref_speed_mps: T, ref_alt_m: T, shear_per_s: T) -> T {
    ref_speed_mps + shear_per_s * (alt_m - ref_alt_m)
}

/// The power-law profile: the ratio of the speed at `alt_m` to the
/// speed at `ref_alt_m`, `(h / h_ref)^α`.
///
/// A height at or below the ground gives zero, and so does a reference
/// height at or below it, where the profile has no scale.
/// [`POWER_LAW_NEUTRAL`] is the usual exponent over open, level terrain.
pub fn power_law_factor<T: Float>(alt_m: T, ref_alt_m: T, exponent: T) -> T {
    let valid = and(lt(T::zero(), alt_m), lt(T::zero(), ref_alt_m));
    let ratio = if_else(valid, alt_m, T::one()) / if_else(valid, ref_alt_m, T::one());
    if_else(valid, ratio.powf(exponent), T::zero())
}

/// The power-law exponent `α = 1/7` of a neutral boundary layer.
///
/// It holds over open, level terrain (Peterson and Hennessey, "On the use of power laws
/// for estimates of wind power potential", J. Applied Meteorology 17,
/// 1978). Stable air at night shears more, to about `0.3`; rough terrain
/// also raises it.
pub const POWER_LAW_NEUTRAL: f64 = 1.0 / 7.0;

/// The logarithmic profile of a neutral surface layer: the speed at `alt_m`.
///
/// `(u*/κ) ln((h - d) / z₀)`, from the friction velocity
/// `friction_velocity_mps`, the roughness length `roughness_m` and the
/// zero-plane displacement `displacement_m`.
///
/// At or below `d + z₀` the profile has reached zero and stays there; a
/// roughness of zero or less has no profile, and gives zero too.
/// `κ` is [`VON_KARMAN`](crate::constants::physics::VON_KARMAN).
pub fn log_law_mps<T: Float>(
    alt_m: T,
    friction_velocity_mps: T,
    roughness_m: T,
    displacement_m: T,
) -> T {
    let rough = lt(T::zero(), roughness_m);
    let ratio = (alt_m - displacement_m) / if_else(rough, roughness_m, T::one());
    let above = and(rough, lt(T::one(), ratio));
    let ratio = if_else(above, ratio, T::one() + T::one());
    if_else(
        above,
        friction_velocity_mps / VON_KARMAN * ratio.ln(),
        T::zero(),
    )
}

/// The friction velocity `u* = κ V_ref / ln((h_ref - d) / z₀)` that puts
/// [`log_law_mps`] through the speed `ref_speed_mps` at `ref_alt_m`.
///
/// The reference must lie above `d + z₀` with `z₀ > 0`; otherwise no log
/// profile passes through it and this is zero, so [`log_law_factor`] is
/// zero too.
pub fn friction_velocity_mps<T: Float>(
    ref_speed_mps: T,
    ref_alt_m: T,
    roughness_m: T,
    displacement_m: T,
) -> T {
    let rough = lt(T::zero(), roughness_m);
    let ratio = (ref_alt_m - displacement_m) / if_else(rough, roughness_m, T::one());
    let valid = and(rough, lt(T::one(), ratio));
    let ln_ratio = if_else(valid, ratio, T::one() + T::one()).ln();
    if_else(valid, ref_speed_mps * VON_KARMAN / ln_ratio, T::zero())
}

/// The logarithmic profile as a ratio of the speed at `alt_m` to that at `ref_alt_m`.
///
/// `ln((h - d)/z₀) / ln((h_ref - d)/z₀)`. It
/// scales a whole wind vector measured at `ref_alt_m`, keeping its
/// direction. Zero at or below `d + z₀`, and for a reference there or a
/// roughness of zero or less.
pub fn log_law_factor<T: Float>(alt_m: T, ref_alt_m: T, roughness_m: T, displacement_m: T) -> T {
    let u_star = friction_velocity_mps(T::one(), ref_alt_m, roughness_m, displacement_m);
    log_law_mps(alt_m, u_star, roughness_m, displacement_m)
}

/// Roughness length `z₀` of open sea, in m.
///
/// The roughness lengths are the
/// Davenport classes as revised by Wieringa (WMO Guide to Instruments and
/// Methods of Observation, WMO-No. 8, 2018, Vol. I, Annex 5.B).
pub const ROUGHNESS_SEA_M: f64 = 0.0002;
/// Roughness length of open, flat terrain: grass, few obstacles, in m.
pub const ROUGHNESS_OPEN_M: f64 = 0.03;
/// Roughness length of roughly open terrain: low crops, scattered
/// obstacles, in m.
pub const ROUGHNESS_ROUGHLY_OPEN_M: f64 = 0.10;
/// Roughness length of very rough terrain: farms and woods, low-rise
/// suburbs, in m.
pub const ROUGHNESS_VERY_ROUGH_M: f64 = 0.5;
/// Roughness length of skimming terrain: forest, a dense town, in m.
pub const ROUGHNESS_SKIMMING_M: f64 = 1.0;
