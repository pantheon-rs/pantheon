//! Julian dates as two-part sums, and Julian centuries.
//!
//! A Julian date near the present is about 2.46 million days, where one
//! unit in the last place of an `f64` is 40 µs: too coarse for a
//! millisecond loop. As in SOFA and ERFA, a [`JulianDate`] is the sum of
//! two `f64`s, split however the caller likes; [`Epoch`](crate::epoch::Epoch)
//! hands them out as a day-boundary part and a fraction of the day, which
//! together resolve well below a nanosecond.
//!
//! ```
//! use vulcan::julian_date::JulianDate;
//!
//! // 2000-01-01 18:00 as MJD 51544 plus a quarter day.
//! let jd = JulianDate::from_mjd(51_544.0, 0.75);
//! assert_eq!(jd.mjd(), 51_544.75);
//! assert_eq!(jd.days_since_j2000(), 0.25);
//! ```

use atlas::Float;

use crate::constants::time::{
    DAYS_PER_JULIAN_CENTURY, JD_J2000, JD_MJD_ZERO, SECONDS_PER_JULIAN_CENTURY,
};

/// A Julian date, `day + fraction` days, in whichever time scale the
/// caller names.
///
/// The split is free: `(2451545.0, 0.25)`, `(2451545.25, 0.0)` and
/// `(2400000.5, 51544.75)` are the same date. Precision is best with a
/// large first part and a small second, the split [`Epoch`]'s readouts
/// use.
///
/// [`Epoch`]: crate::epoch::Epoch
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct JulianDate {
    /// The first part, in days.
    pub day: f64,
    /// The second part, in days.
    pub fraction: f64,
}

impl JulianDate {
    /// The Julian date `day + fraction`.
    pub const fn new(day: f64, fraction: f64) -> Self {
        Self { day, fraction }
    }

    /// The Julian date of modified Julian date `mjd + fraction`, split as
    /// `(2400000.5 + mjd, fraction)`; exact for an integer `mjd`.
    pub fn from_mjd(mjd: f64, fraction: f64) -> Self {
        Self {
            day: JD_MJD_ZERO + mjd,
            fraction,
        }
    }

    /// The Julian date as one `f64`, rounded to about 40 µs today.
    pub fn jd(self) -> f64 {
        self.day + self.fraction
    }

    /// The modified Julian date, `JD − 2400000.5`, as one `f64`.
    pub fn mjd(self) -> f64 {
        (self.day - JD_MJD_ZERO) + self.fraction
    }

    /// Days since J2000.0, `JD − 2451545.0`, as one `f64`. The epoch is
    /// taken off the large part first, which is exact for a split such as
    /// [`Epoch`](crate::epoch::Epoch)'s.
    pub fn days_since_j2000(self) -> f64 {
        (self.day - JD_J2000) + self.fraction
    }

    /// Julian centuries of 36 525 days since J2000.0.
    pub fn centuries_since_j2000(self) -> f64 {
        self.days_since_j2000() / DAYS_PER_JULIAN_CENTURY
    }
}

/// Julian centuries since J2000.0 from seconds since it, `t / 3 155 760 000`:
/// the argument of the IAU's polynomial models, generic so that a model's
/// time can be traced.
pub fn julian_centuries<T: Float>(secs_since_j2000: T) -> T {
    secs_since_j2000 / T::from(SECONDS_PER_JULIAN_CENTURY)
}
