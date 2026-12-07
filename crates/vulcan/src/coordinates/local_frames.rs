//! Rotations between the Earth-fixed frame (ECEF) and local frames, and
//! positions in them.
//!
//! Each rotation is a direction cosine matrix named for what it maps:
//! `dcm_ned_from_ecef` takes a vector's ECEF components to its NED
//! components, and its rows are the NED axes written in ECEF. The reverse
//! is the transpose, and a chain of frames is a product:
//!
//! ```
//! use atlas::linalg::Vector3;
//! use vulcan::local_frames::{dcm_ned_from_ecef, dcm_rail_from_ned};
//!
//! let (lat, lon) = (28.5_f64.to_radians(), (-80.6_f64).to_radians());
//! // A rail pointing east, 85° up.
//! let dcm_rail_from_ecef =
//!     dcm_rail_from_ned(90.0_f64.to_radians(), 85.0_f64.to_radians()) * dcm_ned_from_ecef(lat, lon);
//! // The rail's axis in ECEF is the first row.
//! let along_rail_ecef = dcm_rail_from_ecef.transpose() * Vector3::x();
//! // Mostly up: the local vertical is (cos φ cos λ, cos φ sin λ, sin φ).
//! let up_ecef = Vector3::new(lat.cos() * lon.cos(), lat.cos() * lon.sin(), lat.sin());
//! assert!((along_rail_ecef.dot(&up_ecef) - 85.0_f64.to_radians().sin()).abs() < 1e-15);
//! ```
//!
//! | Frame | x | y | z |
//! | --- | --- | --- | --- |
//! | NED | north | east | down, along the ellipsoid normal |
//! | ENU | east | north | up |
//! | Geocentric NED | north | east | down, toward the Earth's center |
//! | Rail | along the rail | right of it, horizontal | completes the triad (down at zero elevation) |
//! | CDA | cross-range, right of down-range | down-range | up |
//!
//! The NED and ENU axes and their rotations from ECEF are those of P. D.
//! Groves, *Principles of GNSS, Inertial, and Multisensor Integrated
//! Navigation Systems*, 2nd ed. (2013), ch. 2; the rail and CDA frames
//! are built from them by the elementary rotations given on each
//! function, as in the C++ Vulcan.

use atlas::Float;
use atlas::linalg::{Matrix3, Vector3};

use crate::earth::EarthModel;
use crate::geodetic::{Lla, ecef_from_lla, lla_from_ecef, spherical_from_ecef};

/// Rotation from ECEF to the north-east-down frame at geodetic latitude
/// `lat_rad` and longitude `lon_rad`.
///
/// Its rows are north
/// `(-sin φ cos λ, -sin φ sin λ, cos φ)`, east `(-sin λ, cos λ, 0)` and down
/// `(-cos φ cos λ, -cos φ sin λ, -sin φ)` (Groves ch. 2).
///
/// With geocentric latitude in place of geodetic it is the geocentric NED
/// frame, whose down axis points at the Earth's center.
pub fn dcm_ned_from_ecef<T: Float>(lat_rad: T, lon_rad: T) -> Matrix3<T> {
    let (sin_lat, cos_lat) = (lat_rad.sin(), lat_rad.cos());
    let (sin_lon, cos_lon) = (lon_rad.sin(), lon_rad.cos());
    Matrix3::new(
        -sin_lat * cos_lon,
        -sin_lat * sin_lon,
        cos_lat,
        -sin_lon,
        cos_lon,
        T::zero(),
        -cos_lat * cos_lon,
        -cos_lat * sin_lon,
        -sin_lat,
    )
}

/// Rotation from ECEF to the east-north-up frame at geodetic latitude
/// `lat_rad` and longitude `lon_rad`; its rows are east, north and up.
pub fn dcm_enu_from_ecef<T: Float>(lat_rad: T, lon_rad: T) -> Matrix3<T> {
    dcm_enu_from_ned::<T>() * dcm_ned_from_ecef(lat_rad, lon_rad)
}

/// Rotation from NED to ENU: swap the horizontal axes and flip the
/// vertical one. It is its own inverse.
pub fn dcm_enu_from_ned<T: Float>() -> Matrix3<T> {
    let (o, z) = (T::one(), T::zero());
    Matrix3::new(z, o, z, o, z, z, z, z, -o)
}

/// Rotation from ECEF to the NED frame at Earth-fixed position
/// `r_ecef_m`, with its geodetic latitude and longitude on `earth`.
pub fn dcm_ned_from_ecef_at<T: Float>(r_ecef_m: &Vector3<T>, earth: &EarthModel) -> Matrix3<T> {
    let lla = lla_from_ecef(r_ecef_m, earth);
    dcm_ned_from_ecef(lla.lat_rad, lla.lon_rad)
}

/// Rotation from ECEF to the ENU frame at Earth-fixed position `r_ecef_m`.
pub fn dcm_enu_from_ecef_at<T: Float>(r_ecef_m: &Vector3<T>, earth: &EarthModel) -> Matrix3<T> {
    let lla = lla_from_ecef(r_ecef_m, earth);
    dcm_enu_from_ecef(lla.lat_rad, lla.lon_rad)
}

/// Rotation from ECEF to the geocentric NED frame at Earth-fixed position
/// `r_ecef_m`: down is `-r / |r|`, and north is in the meridian plane.
///
/// It differs from NED by the angle between the geodetic and geocentric
/// latitudes. On the ellipsoid surface that is at most 11.5′ on WGS 84;
/// below the surface it grows, to several degrees deep inside the Earth.
pub fn dcm_geocentric_ned_from_ecef_at<T: Float>(r_ecef_m: &Vector3<T>) -> Matrix3<T> {
    let spherical = spherical_from_ecef(r_ecef_m);
    dcm_ned_from_ecef(spherical.lat_gc_rad, spherical.lon_rad)
}

/// Rotation from NED to the frame of a launch rail at `azimuth_rad`
/// (clockwise from north) and `elevation_rad` (above the horizon).
///
/// It yaws by the azimuth, then pitches up by the elevation. Its rows are
/// the rail
/// `(cos e cos A, cos e sin A, -sin e)`, its right
/// `(-sin A, cos A, 0)`, and `(sin e cos A, sin e sin A, cos e)`.
pub fn dcm_rail_from_ned<T: Float>(azimuth_rad: T, elevation_rad: T) -> Matrix3<T> {
    let (sin_az, cos_az) = (azimuth_rad.sin(), azimuth_rad.cos());
    let (sin_el, cos_el) = (elevation_rad.sin(), elevation_rad.cos());
    Matrix3::new(
        cos_el * cos_az,
        cos_el * sin_az,
        -sin_el,
        -sin_az,
        cos_az,
        T::zero(),
        sin_el * cos_az,
        sin_el * sin_az,
        cos_el,
    )
}

/// Rotation from NED to the cross-range, down-range, altitude frame of
/// down-range bearing `bearing_rad` (clockwise from north).
///
/// Its rows are cross-range, to the right of down-range, `(-sin β, cos β, 0)`;
/// down-range `(cos β, sin β, 0)`; and up `(0, 0, -1)`. The triad is
/// right-handed.
pub fn dcm_cda_from_ned<T: Float>(bearing_rad: T) -> Matrix3<T> {
    let (sin_b, cos_b) = (bearing_rad.sin(), bearing_rad.cos());
    let (o, z) = (T::one(), T::zero());
    Matrix3::new(-sin_b, cos_b, z, cos_b, sin_b, z, z, z, -o)
}

/// Position of Earth-fixed point `r_ecef_m` in the NED frame with origin
/// `origin` on `earth`, in m: `C_ned←ecef (r - r_origin)`, with
/// `C_ned←ecef` from [`dcm_ned_from_ecef`].
pub fn ned_from_ecef_m<T: Float>(
    r_ecef_m: &Vector3<T>,
    origin: &Lla<T>,
    earth: &EarthModel,
) -> Vector3<T> {
    dcm_ned_from_ecef(origin.lat_rad, origin.lon_rad) * (r_ecef_m - ecef_from_lla(origin, earth))
}

/// Earth-fixed position of point `r_ned_m` of the NED frame with origin
/// `origin` on `earth`, in m: `r_origin + C_ned←ecefᵀ r_ned`, the inverse
/// of [`ned_from_ecef_m`].
pub fn ecef_from_ned_m<T: Float>(
    r_ned_m: &Vector3<T>,
    origin: &Lla<T>,
    earth: &EarthModel,
) -> Vector3<T> {
    ecef_from_lla(origin, earth)
        + dcm_ned_from_ecef(origin.lat_rad, origin.lon_rad).transpose() * r_ned_m
}

/// Position of Earth-fixed point `r_ecef_m` in the ENU frame with origin
/// `origin` on `earth`, in m: `C_enu←ecef (r - r_origin)`, with
/// `C_enu←ecef` from [`dcm_enu_from_ecef`].
pub fn enu_from_ecef_m<T: Float>(
    r_ecef_m: &Vector3<T>,
    origin: &Lla<T>,
    earth: &EarthModel,
) -> Vector3<T> {
    dcm_enu_from_ned::<T>() * ned_from_ecef_m(r_ecef_m, origin, earth)
}

/// Earth-fixed position of point `r_enu_m` of the ENU frame with origin
/// `origin` on `earth`, in m: the inverse of [`enu_from_ecef_m`].
pub fn ecef_from_enu_m<T: Float>(
    r_enu_m: &Vector3<T>,
    origin: &Lla<T>,
    earth: &EarthModel,
) -> Vector3<T> {
    ecef_from_ned_m(&(dcm_enu_from_ned::<T>() * r_enu_m), origin, earth)
}

/// Cross-range, down-range and altitude of Earth-fixed point `r_ecef_m`
/// from origin `origin` along bearing `bearing_rad`, in the tangent plane
/// at the origin, in m.
///
/// It is [`dcm_cda_from_ned`] applied to [`ned_from_ecef_m`].
pub fn cda_from_ecef_m<T: Float>(
    r_ecef_m: &Vector3<T>,
    origin: &Lla<T>,
    bearing_rad: T,
    earth: &EarthModel,
) -> Vector3<T> {
    dcm_cda_from_ned(bearing_rad) * ned_from_ecef_m(r_ecef_m, origin, earth)
}

/// Earth-fixed position of cross-range, down-range and altitude `r_cda_m`
/// from origin `origin` along bearing `bearing_rad`, in m: the inverse of
/// [`cda_from_ecef_m`].
pub fn ecef_from_cda_m<T: Float>(
    r_cda_m: &Vector3<T>,
    origin: &Lla<T>,
    bearing_rad: T,
    earth: &EarthModel,
) -> Vector3<T> {
    ecef_from_ned_m(
        &(dcm_cda_from_ned(bearing_rad).transpose() * r_cda_m),
        origin,
        earth,
    )
}
