//! Reference ellipsoids of the Earth.
//!
//! An [`EarthModel`] holds an ellipsoid's four defining parameters (`a`,
//! `f`, `ω`, `GM`) and the quantities derived from them, computed at compile
//! time. The constants are plain `f64`, as ellipsoid parameters are never
//! traced; model code multiplies them into `T: Float` values.
//!
//! ```
//! use vulcan::earth::{EarthModel, GRS80, WGS84};
//!
//! // WGS 84 and GRS 80 differ only in the fourth digit of 1/f's fraction,
//! // which moves the polar radius by about 0.1 mm.
//! assert!((WGS84.b_m - GRS80.b_m).abs() < 1.1e-4);
//!
//! // Any other ellipsoid from its defining parameters, at compile time.
//! const INTERNATIONAL_1924: EarthModel =
//!     EarthModel::new(6_378_388.0, 1.0 / 297.0, 7.292_115e-5, 3.986_004_418e14);
//! assert!(INTERNATIONAL_1924.e2 > WGS84.e2);
//! ```

/// A reference ellipsoid: its defining parameters and derived quantities.
///
/// Build one with [`EarthModel::new`], which computes the derived fields
/// from the defining ones; the fields are public for reading, and a struct
/// literal can make them disagree. The flattening must be in `[0, 1)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EarthModel {
    /// Semi-major axis (equatorial radius) `a`, in m.
    pub a_m: f64,
    /// Flattening `f = (a - b) / a`.
    pub f: f64,
    /// Rotation rate `ω`, in rad/s.
    pub omega_radps: f64,
    /// Gravitational parameter `GM`, in m³/s².
    pub gm_m3ps2: f64,
    /// Semi-minor axis (polar radius) `b = a (1 - f)`, in m.
    pub b_m: f64,
    /// First eccentricity squared, `e² = f (2 - f)`.
    pub e2: f64,
    /// Second eccentricity squared, `e'² = e² / (1 - e²)`.
    pub e_prime2: f64,
}

impl EarthModel {
    /// The ellipsoid with semi-major axis `a_m`, flattening `f`, rotation
    /// rate `omega_radps` and gravitational parameter `gm_m3ps2`; the
    /// derived quantities are computed from them.
    pub const fn new(a_m: f64, f: f64, omega_radps: f64, gm_m3ps2: f64) -> Self {
        let e2 = f * (2.0 - f);
        Self {
            a_m,
            f,
            omega_radps,
            gm_m3ps2,
            b_m: a_m * (1.0 - f),
            e2,
            e_prime2: e2 / (1.0 - e2),
        }
    }

    /// The arithmetic mean radius `R₁ = (2a + b) / 3`, in m (IUGG; Moritz,
    /// "Geodetic Reference System 1980", J. Geodesy 74, 2000).
    pub const fn mean_radius_m(&self) -> f64 {
        (2.0 * self.a_m + self.b_m) / 3.0
    }
}

/// WGS 84, the ellipsoid of GPS (NGA.STND.0036 1.0.0, 2014): `a =
/// 6378137 m`, `1/f = 298.257223563`, `ω = 7.292115e-5 rad/s`, `GM =
/// 3.986004418e14 m³/s²`.
pub const WGS84: EarthModel = EarthModel::new(
    6_378_137.0,
    1.0 / 298.257_223_563,
    7.292_115e-5,
    3.986_004_418e14,
);

/// GRS 80, the ellipsoid of ITRF and NAD 83 (Moritz, J. Geodesy 74, 2000).
///
/// `a = 6378137 m`, `1/f = 298.257222101`, `ω = 7.292115e-5 rad/s`, `GM =
/// 3.986005e14 m³/s²`. Moritz defines it by `J₂`; this `1/f` is the
/// derived value he tabulates.
pub const GRS80: EarthModel = EarthModel::new(
    6_378_137.0,
    1.0 / 298.257_222_101,
    7.292_115e-5,
    3.986_005e14,
);

/// A sphere of WGS 84's mean radius `R₁ = 6371008.7714 m`, with its
/// rotation rate and `GM`.
pub const SPHERICAL: EarthModel = EarthModel::new(
    WGS84.mean_radius_m(),
    0.0,
    WGS84.omega_radps,
    WGS84.gm_m3ps2,
);
