//! Angles: degrees and radians, and wrapping into one turn, written once
//! over [`Float`].
//!
//! Wrapping is branch-free and traces. Each wrap takes C's `fmod` of the
//! angle by one turn, which is exact, and then adds or subtracts one turn
//! where the remainder is outside the range. An angle already in range
//! comes back unchanged, bit for bit, so a small angle keeps all its
//! digits. For the symmetric ranges (`[-π, π)`, `[-180, 180)`) the shift
//! is exact as well (Sterbenz); for `[0, 2π)` and `[0, 360)` adding a turn
//! to a negative remainder rounds once. The derivative is 1 everywhere
//! except at the jumps.

//!
//! ```
//! use core::f64::consts::PI;
//! use vulcan::angle::{wrap_to_180, wrap_to_2pi, wrap_to_pi};
//!
//! assert_eq!(wrap_to_180(190.0), -170.0);
//! assert_eq!(wrap_to_2pi(-PI / 2.0), 1.5 * PI);
//! // In range already: unchanged, however small.
//! assert_eq!(wrap_to_pi(1e-20), 1e-20);
//! ```

use core::f64::consts::{PI, TAU};

use atlas::{Float, ge, if_else, lt};

/// Radians per degree, `π / 180`.
pub const RAD_PER_DEG: f64 = PI / 180.0;
/// Degrees per radian, `180 / π`.
pub const DEG_PER_RAD: f64 = 180.0 / PI;
/// Radians per arcsecond, `π / 648000`.
pub const RAD_PER_ARCSEC: f64 = PI / 648_000.0;

/// Degrees to radians.
pub fn deg_to_rad<T: Float>(deg: T) -> T {
    deg * RAD_PER_DEG
}

/// Radians to degrees.
pub fn rad_to_deg<T: Float>(rad: T) -> T {
    rad * DEG_PER_RAD
}

/// Arcseconds to radians.
pub fn arcsec_to_rad<T: Float>(arcsec: T) -> T {
    arcsec * RAD_PER_ARCSEC
}

/// Radians to arcseconds.
pub fn rad_to_arcsec<T: Float>(rad: T) -> T {
    rad / RAD_PER_ARCSEC
}

/// `angle` wrapped into `[0, turn)`.
fn wrap_to_turn<T: Float>(angle: T, turn: f64) -> T {
    let r = angle % turn;
    let up = if_else(lt(r, T::zero()), r + turn, r);
    // A tiny negative remainder plus a turn rounds to the turn itself.
    if_else(ge(up, T::from(turn)), up - turn, up)
}

/// `angle` wrapped into `[-turn / 2, turn / 2)`.
fn wrap_to_half_turn<T: Float>(angle: T, turn: f64) -> T {
    let half = T::from(turn * 0.5);
    let r = angle % turn;
    if_else(ge(r, half), r - turn, if_else(lt(r, -half), r + turn, r))
}

/// `angle`, in radians, wrapped into `[0, 2π)`.
pub fn wrap_to_2pi<T: Float>(angle: T) -> T {
    wrap_to_turn(angle, TAU)
}

/// `angle`, in radians, wrapped into `[-π, π)`.
pub fn wrap_to_pi<T: Float>(angle: T) -> T {
    wrap_to_half_turn(angle, TAU)
}

/// `angle`, in degrees, wrapped into `[0, 360)`.
pub fn wrap_to_360<T: Float>(angle: T) -> T {
    wrap_to_turn(angle, 360.0)
}

/// `angle`, in degrees, wrapped into `[-180, 180)`.
pub fn wrap_to_180<T: Float>(angle: T) -> T {
    wrap_to_half_turn(angle, 360.0)
}
