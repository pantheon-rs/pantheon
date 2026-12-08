//! Gravity models in ECEF: a point mass, the zonal harmonics `J₂` to `J₄`
//! in closed form, and full spherical harmonics with the EGM2008 and EGM96
//! coefficients to degree and order 70.
//!
//! The pull of a third body, such as the Sun or the Moon, is
//! [`third_body_acceleration_mps2`], in any frame.
//!
//! Every model gives the gravitational acceleration and potential at an
//! ECEF position. The potential follows the C++ Vulcan's sign: it is the
//! potential energy per unit mass, negative, `-GM / r` for a point mass,
//! and the acceleration is its negative gradient. Gravity here is
//! attraction only; the centrifugal term of the rotating Earth is
//! [`centrifugal_mps2`](crate::frame_kinematics::centrifugal_mps2).
//!
//! | Model | Cost | Use |
//! | --- | --- | --- |
//! | [`point_mass_acceleration_mps2`] | a few flops | far from the body, or a first cut |
//! | [`Zonal`] | tens of flops | `J₂` to `J₄`: orbits and trajectories |
//! | [`SphericalHarmonics`] | grows as degree² | geodesy-grade gravity, to degree 70 |
//!
//! All three are pole-safe: none divides by `cos φ`, so the acceleration
//! and its derivatives are finite over the poles.
//!
//! ```
//! use atlas::linalg::Vector3;
//! use vulcan::gravity::{SphericalHarmonics, Zonal};
//!
//! let r_ecef_m = Vector3::new(6_378_137.0, 0.0, 0.0);
//! // About 9.81 m/s² at the equator, pointing at the center.
//! let g = Zonal::EGM2008.acceleration_mps2(&r_ecef_m);
//! assert!((g.x + 9.81).abs() < 0.02);
//! // The full field differs from J₂–J₄ by less than 1e-3 m/s².
//! let full = SphericalHarmonics::EGM2008.acceleration_mps2(&r_ecef_m);
//! assert!((full - g).norm() < 1e-3);
//! ```

use atlas::Float;
use atlas::linalg::Vector3;

pub mod egm2008;
pub mod egm96;
mod spherical_harmonics;
mod third_body;
mod zonal;

pub use spherical_harmonics::{HarmonicsError, SphericalHarmonics};
pub use third_body::third_body_acceleration_mps2;
pub use zonal::Zonal;

/// Acceleration toward a point mass `gm_m3ps2` at the origin,
/// `-GM r / |r|³`, in m/s². NaN at the origin itself.
pub fn point_mass_acceleration_mps2<T: Float>(r_m: &Vector3<T>, gm_m3ps2: f64) -> Vector3<T> {
    let r2 = r_m.dot(r_m);
    let r = r2.sqrt();
    r_m * (T::from(-gm_m3ps2) / (r2 * r))
}

/// Potential of a point mass `gm_m3ps2` at the origin, `-GM / |r|`, in
/// m²/s². `-∞` at the origin itself.
pub fn point_mass_potential_m2ps2<T: Float>(r_m: &Vector3<T>, gm_m3ps2: f64) -> T {
    T::from(-gm_m3ps2) / r_m.dot(r_m).sqrt()
}
