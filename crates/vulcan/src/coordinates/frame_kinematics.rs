//! Kinematics of the Earth-fixed and local frames: inertial velocity,
//! Coriolis and centrifugal accelerations, the rotation rates of the NED
//! frame, and range and range rate.
//!
//! The Earth turns at `ω` about ECEF z, so its rate in ECEF is
//! `ω_ie = (0, 0, ω)`. The rotation from ECEF to an inertial frame at a
//! given time comes from the caller (the Earth rotation model); these
//! functions take it as a matrix.
//!
//! ```
//! use atlas::linalg::Vector3;
//! use vulcan::earth::WGS84;
//! use vulcan::frame_kinematics::inertial_velocity_ecef_mps;
//!
//! // A point at rest on the equator moves east at ω a ≈ 465 m/s.
//! let r_ecef_m = Vector3::new(WGS84.a_m, 0.0, 0.0);
//! let v = inertial_velocity_ecef_mps(&r_ecef_m, &Vector3::zeros(), &WGS84);
//! assert!((v.y - 465.1).abs() < 0.1);
//! ```

use atlas::linalg::{Matrix3, Vector3};
use atlas::{Float, if_else, lt};

use crate::earth::EarthModel;
use crate::geodetic::{meridian_radius_m, prime_vertical_radius_m};

/// Below this range, in m, range rate is taken as zero.
const COINCIDENT_M: f64 = 1e-10;

/// The Earth's rotation rate in ECEF, `(0, 0, ω)`, in rad/s.
pub fn earth_rate_ecef_radps<T: Float>(earth: &EarthModel) -> Vector3<T> {
    Vector3::new(T::zero(), T::zero(), T::from(earth.omega_radps))
}

/// The Earth's rotation rate in the NED frame at geodetic latitude
/// `lat_rad`, `(ω cos φ, 0, -ω sin φ)`, in rad/s.
pub fn earth_rate_ned_radps<T: Float>(lat_rad: T, earth: &EarthModel) -> Vector3<T> {
    Vector3::new(lat_rad.cos(), T::zero(), -lat_rad.sin()) * T::from(earth.omega_radps)
}

/// Velocity relative to inertial space, in ECEF axes, of a point at
/// `r_ecef_m` moving at `v_ecef_mps` relative to the Earth:
/// `v + ω_ie × r`, in m/s.
pub fn inertial_velocity_ecef_mps<T: Float>(
    r_ecef_m: &Vector3<T>,
    v_ecef_mps: &Vector3<T>,
    earth: &EarthModel,
) -> Vector3<T> {
    v_ecef_mps + earth_rate_ecef_radps(earth).cross(r_ecef_m)
}

/// Inertial velocity `C (v + ω_ie × r)` of a point at `r_ecef_m` moving
/// at `v_ecef_mps` relative to the Earth, where `dcm_eci_from_ecef` is the
/// Earth's attitude at that time, in m/s.
pub fn eci_velocity_mps<T: Float>(
    dcm_eci_from_ecef: &Matrix3<T>,
    r_ecef_m: &Vector3<T>,
    v_ecef_mps: &Vector3<T>,
    earth: &EarthModel,
) -> Vector3<T> {
    dcm_eci_from_ecef * inertial_velocity_ecef_mps(r_ecef_m, v_ecef_mps, earth)
}

/// Earth-relative velocity, in ECEF axes, of a point at `r_eci_m` moving
/// at `v_eci_mps` in inertial space: `Cᵀ v - ω_ie × Cᵀ r`, the inverse of
/// [`eci_velocity_mps`], in m/s.
pub fn ecef_velocity_mps<T: Float>(
    dcm_eci_from_ecef: &Matrix3<T>,
    r_eci_m: &Vector3<T>,
    v_eci_mps: &Vector3<T>,
    earth: &EarthModel,
) -> Vector3<T> {
    let to_ecef = dcm_eci_from_ecef.transpose();
    to_ecef * v_eci_mps - earth_rate_ecef_radps(earth).cross(&(to_ecef * r_eci_m))
}

/// Coriolis acceleration of a body moving at `v_ecef_mps` relative to the
/// Earth, `-2 ω_ie × v`, in ECEF, in m/s².
pub fn coriolis_mps2<T: Float>(v_ecef_mps: &Vector3<T>, earth: &EarthModel) -> Vector3<T> {
    earth_rate_ecef_radps(earth).cross(v_ecef_mps) * T::from(-2.0)
}

/// Centrifugal acceleration at `r_ecef_m`, `-ω_ie × (ω_ie × r)`, in ECEF,
/// in m/s²: `ω² (x, y, 0)`, away from the polar axis.
pub fn centrifugal_mps2<T: Float>(r_ecef_m: &Vector3<T>, earth: &EarthModel) -> Vector3<T> {
    let w = earth_rate_ecef_radps(earth);
    -w.cross(&w.cross(r_ecef_m))
}

/// Rotation rate of the NED frame relative to the Earth, the transport
/// rate, in NED axes, in rad/s.
///
/// For NED velocity `v_ned_mps` at geodetic latitude `lat_rad` and height
/// `alt_m` (Groves, *Principles of GNSS, Inertial, and Multisensor
/// Integrated Navigation Systems*, 2nd ed., eq. 5.44),
/// `ω_en = (v_e / (N + h), -v_n / (M + h), -v_e tan φ / (N + h))`, with
/// `N` and `M` the prime-vertical and meridian radii. It is
/// singular at the poles, where the NED frame is.
pub fn transport_rate_ned_radps<T: Float>(
    v_ned_mps: &Vector3<T>,
    lat_rad: T,
    alt_m: T,
    earth: &EarthModel,
) -> Vector3<T> {
    let east_radius = prime_vertical_radius_m(lat_rad, earth) + alt_m;
    let north_radius = meridian_radius_m(lat_rad, earth) + alt_m;
    let (vn, ve) = (v_ned_mps.x, v_ned_mps.y);
    Vector3::new(
        ve / east_radius,
        -vn / north_radius,
        -(ve * lat_rad.tan()) / east_radius,
    )
}

/// Rotation rate of the NED frame relative to inertial space, in NED
/// axes: the [Earth's rate](earth_rate_ned_radps) plus the
/// [transport rate](transport_rate_ned_radps), in rad/s.
pub fn ned_rate_inertial_radps<T: Float>(
    v_ned_mps: &Vector3<T>,
    lat_rad: T,
    alt_m: T,
    earth: &EarthModel,
) -> Vector3<T> {
    earth_rate_ned_radps(lat_rad, earth)
        + transport_rate_ned_radps(v_ned_mps, lat_rad, alt_m, earth)
}

/// Distance between two points, `|r_to - r_from|`, in m.
///
/// It is zero where the two coincide, with zero derivatives there: the
/// norm has no derivative at the origin, so the traced square root would
/// otherwise give `0/0`.
pub fn range_m<T: Float>(r_from_m: &Vector3<T>, r_to_m: &Vector3<T>) -> T {
    let d = r_to_m - r_from_m;
    let range2 = d.dot(&d);
    let coincident = lt(range2, T::from(COINCIDENT_M * COINCIDENT_M));
    if_else(
        coincident,
        T::zero(),
        if_else(coincident, T::one(), range2).sqrt(),
    )
}

/// Rate of change of the range from an observer to a target,
/// `(Δr · Δv) / |Δr|`, in m/s; positive when opening.
///
/// The observer is at `r_observer_m` moving at `v_observer_mps`, the
/// target at `r_target_m` moving at `v_target_mps`. It is zero where the
/// two coincide, with finite derivatives there.
pub fn range_rate_mps<T: Float>(
    r_target_m: &Vector3<T>,
    v_target_mps: &Vector3<T>,
    r_observer_m: &Vector3<T>,
    v_observer_mps: &Vector3<T>,
) -> T {
    let dr = r_target_m - r_observer_m;
    let dv = v_target_mps - v_observer_mps;
    let range2 = dr.dot(&dr);
    let coincident = lt(range2, T::from(COINCIDENT_M * COINCIDENT_M));
    let range = if_else(coincident, T::one(), range2).sqrt();
    if_else(coincident, T::zero(), dr.dot(&dv) / range)
}
