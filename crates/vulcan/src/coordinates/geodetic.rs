//! Geodetic and geocentric coordinates on a reference ellipsoid.
//!
//! - [`Lla`]: geodetic latitude, longitude and height above the
//!   ellipsoid. [`lla_from_ecef`] is Vermeille's closed form, with no
//!   iteration and no branch on values, so it traces.
//! - [`Spherical`]: geocentric latitude, longitude and distance from the
//!   Earth's center.
//! - Geodetic and geocentric latitude, and the radii of curvature `N` and
//!   `M`.
//!
//! Longitude is positive east, in `[-π, π]`. Where it is undefined, on
//! the polar axis, it is 0.
//!
//! The ellipsoid relations (the forward conversion, the latitudes and the
//! radii of curvature) are those of P. D. Groves, *Principles of GNSS,
//! Inertial, and Multisensor Integrated Navigation Systems*, 2nd ed.
//! (2013), ch. 2; the inverse is Vermeille's, cited on
//! [`lla_from_ecef`].
//!
//! ```
//! use vulcan::earth::WGS84;
//! use vulcan::geodetic::{Lla, ecef_from_lla, lla_from_ecef};
//!
//! // EPSG Guidance Note 7-2, §2.2.1: 53°48'33.82"N 2°07'46.38"E, 73 m.
//! let lat_rad = (53.0_f64 + 48.0 / 60.0 + 33.82 / 3600.0).to_radians();
//! let lon_rad = (2.0_f64 + 7.0 / 60.0 + 46.38 / 3600.0).to_radians();
//! let r_ecef_m = ecef_from_lla(&Lla { lat_rad, lon_rad, alt_m: 73.0 }, &WGS84);
//! assert!((r_ecef_m.x - 3_771_793.97).abs() < 0.01);
//! assert!((r_ecef_m.y - 140_253.34).abs() < 0.01);
//! assert!((r_ecef_m.z - 5_124_304.35).abs() < 0.01);
//!
//! let back = lla_from_ecef(&r_ecef_m, &WGS84);
//! assert!((back.lat_rad - lat_rad).abs() < 1e-15);
//! assert!((back.alt_m - 73.0).abs() < 1e-8);
//! ```

use atlas::linalg::Vector3;
use atlas::{Float, if_else, lt};

use crate::earth::EarthModel;

/// Below this distance from the polar axis, in m, longitude is set to 0.
const POLE_DISTANCE_M: f64 = 1e-9;

/// A geodetic position: latitude, longitude and height above the
/// ellipsoid.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Lla<T> {
    /// Geodetic latitude, the angle of the ellipsoid normal above the
    /// equator, in rad, in `[-π/2, π/2]`.
    pub lat_rad: T,
    /// Longitude, positive east, in rad.
    pub lon_rad: T,
    /// Height above the ellipsoid along its normal, in m.
    pub alt_m: T,
}

/// A geocentric position: latitude of the position vector, longitude and
/// distance from the Earth's center.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Spherical<T> {
    /// Geocentric latitude, the angle of the position vector above the
    /// equator, in rad, in `[-π/2, π/2]`.
    pub lat_gc_rad: T,
    /// Longitude, positive east, in rad.
    pub lon_rad: T,
    /// Distance from the Earth's center, in m.
    pub radius_m: T,
}

/// The distance from the polar axis, `sqrt(x² + y²)`, and the longitude,
/// both with a finite derivative on the axis, where the longitude is 0.
fn axis_distance_and_longitude<T: Float>(r_ecef_m: &Vector3<T>) -> (T, T) {
    let (x, y) = (r_ecef_m.x, r_ecef_m.y);
    let rho2 = x * x + y * y;
    let on_axis = lt(rho2, T::from(POLE_DISTANCE_M * POLE_DISTANCE_M));
    // Stand-ins on the axis keep every arm finite.
    let rho = if_else(on_axis, T::zero(), if_else(on_axis, T::one(), rho2).sqrt());
    let lon = if_else(on_axis, T::zero(), y).atan2(if_else(on_axis, T::one(), x));
    (rho, lon)
}

/// Earth-fixed position of a geodetic position on `earth`, in m:
///
/// `x = (N + h) cos φ cos λ`, `y = (N + h) cos φ sin λ`,
/// `z = (N (1 - e²) + h) sin φ`, with `N` the
/// [prime-vertical radius](prime_vertical_radius_m) (Groves ch. 2).
pub fn ecef_from_lla<T: Float>(lla: &Lla<T>, earth: &EarthModel) -> Vector3<T> {
    let (sin_lat, cos_lat) = (lla.lat_rad.sin(), lla.lat_rad.cos());
    let (sin_lon, cos_lon) = (lla.lon_rad.sin(), lla.lon_rad.cos());
    let n = prime_vertical_radius_m(lla.lat_rad, earth);
    let horizontal = (n + lla.alt_m) * cos_lat;
    Vector3::new(
        horizontal * cos_lon,
        horizontal * sin_lon,
        (n * (1.0 - earth.e2) + lla.alt_m) * sin_lat,
    )
}

/// Geodetic position of Earth-fixed position `r_ecef_m` on `earth`.
///
/// Vermeille's closed form (H. Vermeille, "Direct transformation from
/// geocentric coordinates to geodetic coordinates", Journal of Geodesy 76,
/// 2002, 451-454), with `p = (x² + y²) / a²`,
/// `q = (1 - e²) z² / a²`, `r = (p + q - e⁴) / 6`, `s = e⁴ p q / (4 r³)`,
/// `t = ∛(1 + s + sqrt(s (2 + s)))`, `u = r (1 + t + 1/t)`,
/// `v = sqrt(u² + e⁴ q)`, `w = e² (u + v - q) / (2v)`,
/// `k = sqrt(u + v + w²) - w`, `D = k sqrt(x² + y²) / (k + e²)`:
///
/// `φ = 2 atan2(z, D + sqrt(D² + z²))`, `h = (k + e² - 1) / k · sqrt(D² + z²)`.
///
/// It is exact up to rounding (about 1e-15 rad and 1e-8 m) where `r > 0`,
/// that is `x² + y² + (1 - e²) z² > e⁴ a²`: every point more than
/// `e² a / sqrt(1 - e²)`, 42.8 km on WGS 84, from the Earth's center, from
/// deep below the surface to beyond geostationary orbit. Inside that
/// region, near the center, the latitude and altitude are NaN.
#[allow(
    clippy::many_single_char_names,
    clippy::suspicious_operation_groupings,
    reason = "the paper's names and formulas"
)]
pub fn lla_from_ecef<T: Float>(r_ecef_m: &Vector3<T>, earth: &EarthModel) -> Lla<T> {
    let (a, e2) = (earth.a_m, earth.e2);
    let e4 = e2 * e2;
    let z = r_ecef_m.z;
    let (rho, lon_rad) = axis_distance_and_longitude(r_ecef_m);
    let p = rho * rho / (a * a);
    let q = z * z * ((1.0 - e2) / (a * a));
    let r = (p + q - e4) / 6.0;
    // Outside the domain a stand-in keeps every arm finite, and the
    // result is NaN.
    let in_domain = lt(T::zero(), r);
    let r = if_else(in_domain, r, T::one());
    let s = p * q * e4 / (r * r * r * 4.0);
    let u = r * one_plus_t_plus_recip(s);
    let v = (u * u + q * e4).sqrt();
    let w = (u + v - q) * e2 / (v * 2.0);
    let k = (u + v + w * w).sqrt() - w;
    let d = k * rho / (k + e2);
    let dz = (d * d + z * z).sqrt();
    let nan = T::from(f64::NAN);
    Lla {
        lat_rad: if_else(in_domain, z.atan2(d + dz) * 2.0, nan),
        lon_rad,
        alt_m: if_else(in_domain, (k + (e2 - 1.0)) / k * dz, nan),
    }
}

/// `1 + t + 1/t` with `t = ∛(1 + s + sqrt(s (2 + s)))`, for `s >= 0`.
///
/// `t + 1/t = 2 cosh(acosh(1 + s) / 3)` is smooth in `s`, but `sqrt(s)`
/// is not at 0, where the equator and the poles put `s`; its traced
/// derivative there is NaN. Below [`SERIES_BELOW`], which covers every
/// point less than about 1400 km below the surface, the series
/// `t + 1/t = 2 + 2s/9 - 8s²/243 + 56s³/6561 - 160s⁴/59049` stands in,
/// with a truncation error under 1e-18.
fn one_plus_t_plus_recip<T: Float>(s: T) -> T {
    let small = lt(s, T::from(SERIES_BELOW));
    let series =
        s * (s * (s * (s * (-160.0 / 59_049.0) + 56.0 / 6_561.0) - 8.0 / 243.0) + 2.0 / 9.0) + 3.0;
    // A stand-in keeps the closed form's arm finite where the series rules.
    let s = if_else(small, T::one(), s);
    let t = (s + 1.0 + (s * (s + 2.0)).sqrt()).cbrt();
    if_else(small, series, t + 1.0 + T::one() / t)
}

/// Below this `s`, [`one_plus_t_plus_recip`] uses its series.
const SERIES_BELOW: f64 = 1e-3;

/// Earth-fixed position of a geocentric position, in m:
/// `ρ (cos φ' cos λ, cos φ' sin λ, sin φ')`, spherical coordinates.
pub fn ecef_from_spherical<T: Float>(spherical: &Spherical<T>) -> Vector3<T> {
    let (sin_lat, cos_lat) = (spherical.lat_gc_rad.sin(), spherical.lat_gc_rad.cos());
    let (sin_lon, cos_lon) = (spherical.lon_rad.sin(), spherical.lon_rad.cos());
    Vector3::new(cos_lat * cos_lon, cos_lat * sin_lon, sin_lat) * spherical.radius_m
}

/// Geocentric position of Earth-fixed position `r_ecef_m`:
/// `φ' = atan2(z, sqrt(x² + y²))`, `λ = atan2(y, x)`, `ρ = |r|`.
pub fn spherical_from_ecef<T: Float>(r_ecef_m: &Vector3<T>) -> Spherical<T> {
    let z = r_ecef_m.z;
    let (rho, lon_rad) = axis_distance_and_longitude(r_ecef_m);
    Spherical {
        lat_gc_rad: z.atan2(rho),
        lon_rad,
        radius_m: rho.hypot(z),
    }
}

/// Geocentric latitude of a point on the ellipsoid surface at geodetic
/// latitude `lat_rad`, `atan2((1 - e²) sin φ, cos φ)`, in rad.
///
/// It is `tan φ' = (1 - e²) tan φ` (Groves ch. 2), written to be exact at
/// the poles, where `tan φ` is not.
pub fn geocentric_latitude_rad<T: Float>(lat_rad: T, earth: &EarthModel) -> T {
    (lat_rad.sin() * (1.0 - earth.e2)).atan2(lat_rad.cos())
}

/// Geodetic latitude of a point on the ellipsoid surface at geocentric
/// latitude `lat_gc_rad`, `atan2(sin φ', (1 - e²) cos φ')`, in rad: the
/// inverse of [`geocentric_latitude_rad`] (Groves ch. 2).
pub fn geodetic_latitude_rad<T: Float>(lat_gc_rad: T, earth: &EarthModel) -> T {
    lat_gc_rad.sin().atan2(lat_gc_rad.cos() * (1.0 - earth.e2))
}

/// Radius of curvature in the prime vertical at geodetic latitude
/// `lat_rad`, `N = a / sqrt(1 - e² sin² φ)`, in m.
///
/// It is the distance along the normal from the surface to the polar
/// axis: Groves's transverse radius `R_E` (ch. 2).
pub fn prime_vertical_radius_m<T: Float>(lat_rad: T, earth: &EarthModel) -> T {
    let sin_lat = lat_rad.sin();
    T::from(earth.a_m) / (T::one() - sin_lat * sin_lat * earth.e2).sqrt()
}

/// Radius of curvature in the meridian at geodetic latitude `lat_rad`,
/// `M = a (1 - e²) / (1 - e² sin² φ)^{3/2}`, in m (Groves ch. 2, the
/// meridian radius `R_N`).
pub fn meridian_radius_m<T: Float>(lat_rad: T, earth: &EarthModel) -> T {
    let sin_lat = lat_rad.sin();
    let w2 = T::one() - sin_lat * sin_lat * earth.e2;
    T::from(earth.a_m * (1.0 - earth.e2)) / (w2 * w2.sqrt())
}
