//! The Earth rotation angle about ECEF z, which turns ECEF into an
//! inertial frame: `r_eci = R_z(−θ) r_ecef`.
//!
//! Two models, picked by the simulation:
//!
//! - [`EarthRotation::ConstantRate`]: `θ = θ₀ + ω t`, with the model
//!   Earth's rate; the usual choice for flights of hours, and consistent
//!   with the ellipsoid's `ω` used for Coriolis terms.
//! - [`EarthRotation::Gmst82`]: Greenwich mean sidereal time by the IAU
//!   1982 formula (Aoki et al. 1982; ERFA `eraGmst82`), from a UT1 date.
//!   Good to about 0.1″ in the decades around 2000; precession and
//!   nutation for the full IAU 2006/2000A frame are a separate model.
//!
//! The time is a generic float, seconds since the model's zero, so an
//! optimizer can vary it.
//!
//! ```
//! use core::f64::consts::TAU;
//! use vulcan::earth::WGS84;
//! use vulcan::earth_rotation::EarthRotation;
//!
//! // One sidereal day turns the Earth once.
//! let earth = EarthRotation::constant_rate(&WGS84, 0.0);
//! let sidereal_day_s = TAU / WGS84.omega_radps;
//! let angle: f64 = earth.angle_rad(sidereal_day_s + 1.0);
//! assert!((angle - WGS84.omega_radps).abs() < 1e-12);
//! ```

use core::f64::consts::TAU;

use atlas::Float;

use crate::angle::wrap_to_2pi;
use crate::constants::time::{
    DAYS_PER_JULIAN_CENTURY, SECONDS_PER_DAY, SECONDS_PER_JULIAN_CENTURY,
};
use crate::earth::EarthModel;
use crate::julian_date::JulianDate;

/// How the Earth turns.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum EarthRotation {
    /// `θ = θ₀ + ω t`.
    ConstantRate {
        /// `ω`, in rad/s.
        rate_radps: f64,
        /// `θ₀`, the angle at `t = 0`, in rad.
        angle_at_zero_rad: f64,
    },
    /// IAU 1982 Greenwich mean sidereal time, `t` seconds of UT1 after
    /// `ut1_at_zero`.
    ///
    /// UT1 follows the Earth's rotation and differs from UTC by under
    /// 0.9 s; UTC in its place, from
    /// [`Epoch::utc_jd`](crate::epoch::Epoch::utc_jd), errs by up to
    /// about 14″.
    Gmst82 {
        /// The UT1 Julian date at `t = 0`.
        ut1_at_zero: JulianDate,
    },
}

impl EarthRotation {
    /// Constant rotation at `earth`'s rate, from `angle_at_zero_rad`.
    pub const fn constant_rate(earth: &EarthModel, angle_at_zero_rad: f64) -> Self {
        Self::ConstantRate {
            rate_radps: earth.omega_radps,
            angle_at_zero_rad,
        }
    }

    /// The rotation angle `secs_since_zero` seconds after the model's
    /// zero, in `[0, 2π)` rad.
    ///
    /// For [`Gmst82`](Self::Gmst82), with `T` Julian centuries of UT1
    /// since J2000.0 and `f` seconds of UT1 since the day's start,
    ///
    /// ```text
    /// GMST = 24110.54841 s − 43200 s + 8640184.812866 s T
    ///        + 0.093104 s T² − 6.2 µs T³ + f
    /// ```
    ///
    /// in seconds of time, `2π / 86400` rad each (ERFA `eraGmst82`).
    pub fn angle_rad<T: Float>(&self, secs_since_zero: T) -> T {
        match *self {
            Self::ConstantRate {
                rate_radps,
                angle_at_zero_rad,
            } => wrap_to_2pi(T::from(angle_at_zero_rad) + T::from(rate_radps) * secs_since_zero),
            Self::Gmst82 { ut1_at_zero } => gmst82_rad(ut1_at_zero, secs_since_zero),
        }
    }
}

/// IAU 1982 GMST, in `[0, 2π)`, `secs` seconds of UT1 after
/// `ut1_at_zero` (ERFA `eraGmst82`).
pub(crate) fn gmst82_rad<T: Float>(ut1_at_zero: JulianDate, secs: T) -> T {
    const A: f64 = 24_110.548_41 - SECONDS_PER_DAY / 2.0;
    const B: f64 = 8_640_184.812_866;
    const C: f64 = 0.093_104;
    const D: f64 = -6.2e-6;
    let centuries = T::from(ut1_at_zero.days_since_j2000() / DAYS_PER_JULIAN_CENTURY)
        + secs / T::from(SECONDS_PER_JULIAN_CENTURY);
    // Seconds since the start of the zero's Julian day (noon), kept apart
    // from the century term as ERFA does.
    let day_s = SECONDS_PER_DAY * ((ut1_at_zero.day % 1.0) + (ut1_at_zero.fraction % 1.0));
    let gmst_s = (T::from(A)
        + (T::from(B) + (T::from(C) + T::from(D) * centuries) * centuries) * centuries)
        + (T::from(day_s) + secs);
    wrap_to_2pi(gmst_s * T::from(TAU / SECONDS_PER_DAY))
}
