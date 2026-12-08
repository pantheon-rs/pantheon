//! Analytical ephemerides of the Sun and the Moon: geocentric, geometric
//! positions in GCRS from TT, and in ITRS through an
//! [`OrientationClock`].
//!
//! | Body | Theory | Error against JPL DE441, 2020–2030 |
//! | --- | --- | --- |
//! | Sun | The Astronomical Almanac's low-precision formulas, aberration removed | 40″ in direction, 12,500 km in distance |
//! | Moon | Meeus ch. 47: ELP-2000/82 abridged to 60 + 60 terms | 12″ in direction, 20 km in position |
//!
//! Both theories give mean ecliptic coordinates of date; the IAU 2006
//! precession ([`dcm_ecliptic_from_gcrs`]) takes them to GCRS. Time is TT
//! in seconds since J2000.0 as a generic float, so positions trace; TDB
//! differs by under 2 ms, far below either theory's error.
//!
//! The C++ Vulcan used the same Sun formulas and six of the Moon's terms
//! but returned the coordinates of date as J2000, which put the Sun 0.4°
//! and the Moon 4,000 km off by 2030.
//!
//! ```
//! use vulcan::constants::sun::AU_M;
//! use vulcan::ephemeris::{moon_position_gcrs_m, sun_position_gcrs_m};
//!
//! // 2024-01-01 12:00 TT, 8766 days after J2000.0.
//! let t = 8_766.0 * 86_400.0;
//! let sun = sun_position_gcrs_m(t);
//! // Near perihelion, 0.983 AU away.
//! assert!((sun.norm() / AU_M - 0.983).abs() < 1e-3);
//! let moon = moon_position_gcrs_m(t);
//! assert!((356e6..407e6).contains(&moon.norm()));
//! ```

use atlas::Float;
use atlas::linalg::Vector3;

use super::moon_series::{LATITUDE, LONGITUDE_DISTANCE};
use crate::constants::sun::AU_M;
use crate::constants::time::{SECONDS_PER_DAY, SECONDS_PER_JULIAN_CENTURY};
use crate::earth_orientation::{EarthOrientation, OrientationClock, dcm_ecliptic_from_gcrs};

/// Radians per degree.
const RAD_PER_DEG: f64 = core::f64::consts::PI / 180.0;
/// Radians per arcsecond.
const RAD_PER_ARCSEC: f64 = RAD_PER_DEG / 3_600.0;
/// The constant of annual aberration, in arcseconds per AU of distance.
const ABERRATION_ARCSEC: f64 = 20.4898;

/// The Sun's geometric ecliptic longitude of date, in rad, and its
/// distance, in AU.
///
/// The Astronomical Almanac's low-precision formulas (2020, section C),
/// as Vallado (2013, algorithm 29) gives them, with `T` in Julian
/// centuries of TT: mean longitude `L = 280.460° + 36000.771° T`, mean
/// anomaly `g = 357.529 109 2° + 35999.050 34° T`,
/// `λ = L + 1.914 666 471° sin g + 0.019 994 643° sin 2g`, and
/// `r = 1.000 140 612 − 0.016 708 617 cos g − 0.000 139 589 cos 2g` AU.
/// That `λ` is apparent; the aberration `20.4898″ / r` is added back.
fn sun_ecliptic<T: Float>(centuries: T) -> (T, T) {
    let mean_longitude = (centuries * 36_000.771 + 280.460) * RAD_PER_DEG;
    let anomaly = (centuries * 35_999.050_34 + 357.529_109_2) * RAD_PER_DEG;
    let r_au =
        -(anomaly.cos() * 0.016_708_617) - (anomaly * 2.0).cos() * 0.000_139_589 + 1.000_140_612;
    let longitude = mean_longitude
        + (anomaly.sin() * 1.914_666_471 + (anomaly * 2.0).sin() * 0.019_994_643) * RAD_PER_DEG
        + T::from(ABERRATION_ARCSEC * RAD_PER_ARCSEC) / r_au;
    (longitude, r_au)
}

/// The Sun's geocentric position in GCRS, in m, at `tt_secs_since_j2000`
/// seconds of TT since J2000.0 (2000-01-01 12:00 TT).
pub fn sun_position_gcrs_m<T: Float>(tt_secs_since_j2000: T) -> Vector3<T> {
    let centuries = tt_secs_since_j2000 / SECONDS_PER_JULIAN_CENTURY;
    let (longitude, r_au) = sun_ecliptic(centuries);
    let r_m = r_au * AU_M;
    let r_ecliptic = Vector3::new(longitude.cos() * r_m, longitude.sin() * r_m, T::zero());
    dcm_ecliptic_from_gcrs(centuries).transpose() * r_ecliptic
}

/// The unit vector from the Earth to the Sun in GCRS.
pub fn sun_unit_gcrs<T: Float>(tt_secs_since_j2000: T) -> Vector3<T> {
    let r = sun_position_gcrs_m(tt_secs_since_j2000);
    r / r.dot(&r).sqrt()
}

/// The Sun's distance from the Earth's center, in m.
pub fn sun_distance_m<T: Float>(tt_secs_since_j2000: T) -> T {
    let (_, r_au) = sun_ecliptic(tt_secs_since_j2000 / SECONDS_PER_JULIAN_CENTURY);
    r_au * AU_M
}

/// The Sun's right ascension and declination in GCRS, in rad: right
/// ascension in `(-π, π]`, declination in `[-π/2, π/2]`.
pub fn sun_ra_dec_rad<T: Float>(tt_secs_since_j2000: T) -> (T, T) {
    ra_dec_rad(&sun_position_gcrs_m(tt_secs_since_j2000))
}

/// A row of Meeus's lunar tables: multiples of `D, M, M', F`, then the
/// sine and cosine coefficients.
pub(super) struct LunarTerm {
    multiples: [i8; 4],
    sine: f64,
    cosine: f64,
}

/// A [`LunarTerm`], for the tables.
pub(super) const fn lunar_term(multiples: [i8; 4], sine: f64, cosine: f64) -> LunarTerm {
    LunarTerm {
        multiples,
        sine,
        cosine,
    }
}

/// `c₀ + c₁T + c₂T² + c₃T³ + c₄T⁴` degrees, in rad: Meeus's quartics for
/// the lunar arguments (eqs. 47.1–47.5), whose `c₃` and `c₄` he gives as
/// reciprocals.
fn lunar_argument<T: Float>(t: T, c: [f64; 5]) -> T {
    let [c0, c1, c2, c3, c4] = c;
    (T::from(c0) + t * (T::from(c1) + t * (T::from(c2) + t * (t * c4 + c3)))) * RAD_PER_DEG
}

/// The Moon's geocentric position in GCRS, in m, at `tt_secs_since_j2000`
/// seconds of TT since J2000.0.
///
/// Meeus, *Astronomical Algorithms*, 2nd ed. (1998), ch. 47: the mean
/// longitude `L'`, elongation `D`, the Sun's and Moon's anomalies `M`,
/// `M'` and the argument of latitude `F` as quartics in `T`; the 60 terms
/// of tables 47.A and 47.B with `E = 1 − 0.002 516 T − 0.000 007 4 T²`
/// per power of `M`; and the additive terms in `A₁ = 119.75° + 131.849° T`
/// (Venus), `A₂ = 53.09° + 479264.290° T` (Jupiter) and
/// `A₃ = 313.45° + 481266.484° T` (the Earth's flattening). Longitude
/// `L' + Σl`, latitude `Σb`, distance `385 000.56 km + Σr`, in the mean
/// ecliptic of date: nutation is left out, so the position is geometric.
pub fn moon_position_gcrs_m<T: Float>(tt_secs_since_j2000: T) -> Vector3<T> {
    let t = tt_secs_since_j2000 / SECONDS_PER_JULIAN_CENTURY;
    let l_prime = lunar_argument(
        t,
        [
            218.316_447_7,
            481_267.881_234_21,
            -0.001_578_6,
            1.0 / 538_841.0,
            -1.0 / 65_194_000.0,
        ],
    );
    let elongation = lunar_argument(
        t,
        [
            297.850_192_1,
            445_267.111_403_4,
            -0.001_881_9,
            1.0 / 545_868.0,
            -1.0 / 113_065_000.0,
        ],
    );
    let sun_anomaly = lunar_argument(
        t,
        [
            357.529_109_2,
            35_999.050_290_9,
            -0.000_153_6,
            1.0 / 24_490_000.0,
            0.0,
        ],
    );
    let moon_anomaly = lunar_argument(
        t,
        [
            134.963_396_4,
            477_198.867_505_5,
            0.008_741_4,
            1.0 / 69_699.0,
            -1.0 / 14_712_000.0,
        ],
    );
    let latitude_argument = lunar_argument(
        t,
        [
            93.272_095_0,
            483_202.017_523_3,
            -0.003_653_9,
            -1.0 / 3_526_000.0,
            1.0 / 863_310_000.0,
        ],
    );
    let a1 = (t * 131.849 + 119.75) * RAD_PER_DEG;
    let a2 = (t * 479_264.290 + 53.09) * RAD_PER_DEG;
    let a3 = (t * 481_266.484 + 313.45) * RAD_PER_DEG;
    let e = t * (t * -0.000_007_4 - 0.002_516) + 1.0;
    let arguments = [elongation, sun_anomaly, moon_anomaly, latitude_argument];

    // Each term's argument and its eccentricity factor `E^|m|`.
    let phase = |term: &LunarTerm| {
        let mut argument = T::zero();
        for (&x, &n) in arguments.iter().zip(&term.multiples) {
            argument += x * f64::from(n);
        }
        let factor = match term.multiples[1].unsigned_abs() {
            0 => T::one(),
            1 => e,
            _ => e * e,
        };
        (argument, factor)
    };
    let (mut sum_l, mut sum_r, mut sum_b) = (T::zero(), T::zero(), T::zero());
    for term in &LONGITUDE_DISTANCE {
        let (argument, factor) = phase(term);
        sum_l += argument.sin() * factor * term.sine;
        sum_r += argument.cos() * factor * term.cosine;
    }
    for term in &LATITUDE {
        let (argument, factor) = phase(term);
        sum_b += argument.sin() * factor * term.sine;
    }
    sum_l += a1.sin() * 3_958.0 + (l_prime - latitude_argument).sin() * 1_962.0 + a2.sin() * 318.0;
    sum_b += -(l_prime.sin() * 2_235.0)
        + a3.sin() * 382.0
        + (a1 - latitude_argument).sin() * 175.0
        + (a1 + latitude_argument).sin() * 175.0
        + (l_prime - moon_anomaly).sin() * 127.0
        - (l_prime + moon_anomaly).sin() * 115.0;

    let longitude = l_prime + sum_l * (1e-6 * RAD_PER_DEG);
    let latitude = sum_b * (1e-6 * RAD_PER_DEG);
    let r_m = sum_r + 385_000_560.0;
    let (cos_b, sin_b) = (latitude.cos(), latitude.sin());
    let r_ecliptic = Vector3::new(
        cos_b * longitude.cos() * r_m,
        cos_b * longitude.sin() * r_m,
        sin_b * r_m,
    );
    dcm_ecliptic_from_gcrs(t).transpose() * r_ecliptic
}

/// The Moon's distance from the Earth's center, in m.
pub fn moon_distance_m<T: Float>(tt_secs_since_j2000: T) -> T {
    let r = moon_position_gcrs_m(tt_secs_since_j2000);
    r.dot(&r).sqrt()
}

/// TT seconds since J2000.0 at `secs_since_zero` after `clock`'s epoch.
fn clock_tt_secs<T: Float>(clock: &OrientationClock, secs_since_zero: T) -> T {
    secs_since_zero + clock.tt_at_zero().days_since_j2000() * SECONDS_PER_DAY
}

/// The Sun's position in ITRS (ECEF), in m, `secs_since_zero` seconds
/// after `clock`'s epoch, with the Earth's orientation at fidelity
/// `model`.
pub fn sun_position_itrs_m<T: Float>(
    clock: &OrientationClock,
    model: EarthOrientation,
    secs_since_zero: T,
) -> Vector3<T> {
    let r_gcrs = sun_position_gcrs_m(clock_tt_secs(clock, secs_since_zero));
    clock.dcm_itrs_from_gcrs(model, secs_since_zero) * r_gcrs
}

/// The unit vector from the Earth to the Sun in ITRS (ECEF), as
/// [`sun_position_itrs_m`].
pub fn sun_unit_itrs<T: Float>(
    clock: &OrientationClock,
    model: EarthOrientation,
    secs_since_zero: T,
) -> Vector3<T> {
    let u_gcrs = sun_unit_gcrs(clock_tt_secs(clock, secs_since_zero));
    clock.dcm_itrs_from_gcrs(model, secs_since_zero) * u_gcrs
}

/// The Moon's position in ITRS (ECEF), in m, as [`sun_position_itrs_m`].
pub fn moon_position_itrs_m<T: Float>(
    clock: &OrientationClock,
    model: EarthOrientation,
    secs_since_zero: T,
) -> Vector3<T> {
    let r_gcrs = moon_position_gcrs_m(clock_tt_secs(clock, secs_since_zero));
    clock.dcm_itrs_from_gcrs(model, secs_since_zero) * r_gcrs
}

/// Right ascension in `(-π, π]` and declination of a position, in rad.
fn ra_dec_rad<T: Float>(r: &Vector3<T>) -> (T, T) {
    let rho = r.x.hypot(r.y);
    (r.y.atan2(r.x), r.z.atan2(rho))
}
