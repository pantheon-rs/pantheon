//! Vehicle frames: body axes from attitude, flight-path axes from velocity,
//! and stability and wind axes from the aerodynamic angles.
//!
//! As in [`local_frames`](crate::local_frames), each rotation is named for
//! what it maps, and a chain is a product: a body-axis vector from ECEF
//! is `dcm_body_from_ned(..) * dcm_ned_from_ecef(..) * v_ecef`.
//!
//! | Frame | x | y | z |
//! | --- | --- | --- | --- |
//! | Body | nose | right wing | belly |
//! | Flight path | along the velocity | horizontal, to the right | completes the triad (down in level flight) |
//! | Stability | the air velocity's projection on the body x-z plane | body y | completes the triad |
//! | Wind | along the air velocity | completes the triad | stability z |
//!
//! ```
//! use atlas::linalg::Vector3;
//! use vulcan::vehicle_frames::{dcm_path_from_ned, flight_path_angles_rad};
//!
//! // Climbing north-east at 30° up.
//! let v_ned_mps = Vector3::new(100.0, 100.0, -(2.0_f64 * 100.0 * 100.0).sqrt() * 30.0_f64.to_radians().tan());
//! let (gamma, chi) = flight_path_angles_rad(&v_ned_mps);
//! assert!((gamma - 30.0_f64.to_radians()).abs() < 1e-15);
//! assert!((chi - 45.0_f64.to_radians()).abs() < 1e-15);
//! // In flight-path axes the velocity lies along x.
//! let v_path = dcm_path_from_ned(&v_ned_mps) * v_ned_mps;
//! assert!((v_path - Vector3::new(v_ned_mps.norm(), 0.0, 0.0)).amax() < 1e-12);
//! ```

use atlas::linalg::{Matrix3, Vector3};
use atlas::rotation::rotation_matrix_from_euler_angles;
use atlas::{Float, if_else, lt};

/// Below this speed, in m/s, flight-path angles are taken as zero.
const STILL_MPS: f64 = 1e-10;

/// Rotation from NED to body axes for Z-Y-X Euler angles: yaw, then
/// pitch, then roll, `(R_z(ψ) R_y(θ) R_x(φ))ᵀ`.
///
/// The body-to-NED attitude as a quaternion is
/// [`Quaternion::from_euler(roll, pitch, yaw)`](atlas::quaternion::Quaternion::from_euler).
pub fn dcm_body_from_ned<T: Float>(roll_rad: T, pitch_rad: T, yaw_rad: T) -> Matrix3<T> {
    rotation_matrix_from_euler_angles(roll_rad, pitch_rad, yaw_rad).transpose()
}

/// Flight-path angle `γ` (positive climbing) and course `χ` (clockwise
/// from north) of NED velocity `v_ned_mps`:
/// `γ = atan2(-v_d, sqrt(v_n² + v_e²))`, `χ = atan2(v_e, v_n)`, in rad.
///
/// Both are zero below a speed of 1e-10 m/s, and `χ` is zero in vertical
/// flight; stand-in inputs keep the derivatives finite there.
pub fn flight_path_angles_rad<T: Float>(v_ned_mps: &Vector3<T>) -> (T, T) {
    let (vn, ve, vd) = (v_ned_mps.x, v_ned_mps.y, v_ned_mps.z);
    let horizontal2 = vn * vn + ve * ve;
    let still2 = T::from(STILL_MPS * STILL_MPS);
    let still = lt(horizontal2 + vd * vd, still2);
    let vertical = lt(horizontal2, still2);
    // Stand-ins: a level northward velocity at rest, a northward
    // horizontal component in vertical flight.
    let horizontal = if_else(vertical, T::one(), horizontal2).sqrt();
    let horizontal = if_else(vertical, T::zero(), horizontal);
    let gamma = if_else(still, T::zero(), -vd).atan2(if_else(still, T::one(), horizontal));
    let chi = if_else(vertical, T::zero(), ve).atan2(if_else(vertical, T::one(), vn));
    (gamma, chi)
}

/// Rotation from NED to flight-path axes of NED velocity `v_ned_mps`.
///
/// Its x axis is along the velocity, y horizontal and to the right, and z
/// completes the triad. It is [`dcm_body_from_ned`] at roll 0 and the
/// [flight-path angles](flight_path_angles_rad) `γ`, `χ`, so at rest it
/// is NED and in vertical flight its heading is north.
pub fn dcm_path_from_ned<T: Float>(v_ned_mps: &Vector3<T>) -> Matrix3<T> {
    let (gamma, chi) = flight_path_angles_rad(v_ned_mps);
    dcm_body_from_ned(T::zero(), gamma, chi)
}

/// Rotation from body to stability axes at angle of attack `alpha_rad`: a
/// rotation by `-α` about body y. Its rows are `(cos α, 0, sin α)`,
/// `(0, 1, 0)` and `(-sin α, 0, cos α)`.
pub fn dcm_stability_from_body<T: Float>(alpha_rad: T) -> Matrix3<T> {
    let (s, c) = (alpha_rad.sin(), alpha_rad.cos());
    let (o, z) = (T::one(), T::zero());
    Matrix3::new(c, z, s, z, o, z, -s, z, c)
}

/// Rotation from body to wind axes at angle of attack `alpha_rad` and
/// sideslip `beta_rad`.
///
/// It is the stability axes, then a rotation by `β` about stability z. It
/// takes the air velocity
/// `V (cos α cos β, sin β, sin α cos β)` to `(V, 0, 0)`.
pub fn dcm_wind_from_body<T: Float>(alpha_rad: T, beta_rad: T) -> Matrix3<T> {
    let (s, c) = (beta_rad.sin(), beta_rad.cos());
    let (o, z) = (T::one(), T::zero());
    Matrix3::new(c, s, z, -s, c, z, z, z, o) * dcm_stability_from_body(alpha_rad)
}
