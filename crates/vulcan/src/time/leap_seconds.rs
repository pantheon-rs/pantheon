//! Leap seconds: `TAI − UTC` by UTC date, from the IERS table.
//!
//! Since 1972-01-01 UTC has run at the TAI rate, a whole number of seconds
//! behind, and the IERS steps it by a leap second at the end of a June or
//! December when Earth rotation calls for one. [`TABLE`] holds every step
//! from the IERS file `Leap_Second.dat` (Bulletin C 72, July 2026), which
//! announces no leap second before it expires on [`EXPIRES_MJD`].
//!
//! Dates before 1972, when `TAI − UTC` was not whole seconds, and dates
//! from the expiry on, when a leap second may yet be announced, are
//! [`TimeError`]s, not extrapolations. `just leap-seconds`, which CI runs
//! weekly, fails once the table has expired, so updating it is a
//! deliberate change: append any new step to [`TABLE`] and move
//! [`EXPIRES_MJD`] to the new file's date.
//!
//! ```
//! use vulcan::calendar::Date;
//! use vulcan::leap_seconds::{ends_with_leap_second, tai_minus_utc_s};
//!
//! let date = Date::new(2016, 12, 31).unwrap();
//! assert_eq!(tai_minus_utc_s(date), Ok(36));
//! assert_eq!(ends_with_leap_second(date), Ok(true));
//! assert_eq!(tai_minus_utc_s(Date::new(2017, 1, 1).unwrap()), Ok(37));
//! ```

use crate::calendar::Date;
use crate::epoch::TimeError;

/// A step of `TAI − UTC`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LeapSecond {
    /// The modified Julian date of the UTC midnight the step takes effect.
    pub mjd: i64,
    /// `TAI − UTC` from then on, in s.
    pub tai_minus_utc_s: i32,
}

/// The modified Julian date of the UTC day from which [`TABLE`] no longer
/// says whether a leap second is due: 2027-06-28.
pub const EXPIRES_MJD: i64 = 61_584;

/// Every value of `TAI − UTC` since 1972, from IERS `Leap_Second.dat`.
pub const TABLE: [LeapSecond; 28] = [
    step(41_317, 10), // 1972-01-01
    step(41_499, 11), // 1972-07-01
    step(41_683, 12), // 1973-01-01
    step(42_048, 13), // 1974-01-01
    step(42_413, 14), // 1975-01-01
    step(42_778, 15), // 1976-01-01
    step(43_144, 16), // 1977-01-01
    step(43_509, 17), // 1978-01-01
    step(43_874, 18), // 1979-01-01
    step(44_239, 19), // 1980-01-01
    step(44_786, 20), // 1981-07-01
    step(45_151, 21), // 1982-07-01
    step(45_516, 22), // 1983-07-01
    step(46_247, 23), // 1985-07-01
    step(47_161, 24), // 1988-01-01
    step(47_892, 25), // 1990-01-01
    step(48_257, 26), // 1991-01-01
    step(48_804, 27), // 1992-07-01
    step(49_169, 28), // 1993-07-01
    step(49_534, 29), // 1994-07-01
    step(50_083, 30), // 1996-01-01
    step(50_630, 31), // 1997-07-01
    step(51_179, 32), // 1999-01-01
    step(53_736, 33), // 2006-01-01
    step(54_832, 34), // 2009-01-01
    step(56_109, 35), // 2012-07-01
    step(57_204, 36), // 2015-07-01
    step(57_754, 37), // 2017-01-01
];

const fn step(mjd: i64, tai_minus_utc_s: i32) -> LeapSecond {
    LeapSecond {
        mjd,
        tai_minus_utc_s,
    }
}

/// `TAI − UTC`, in s, during the UTC day `date`; a day that ends with a
/// leap second has the value from before it.
///
/// # Errors
///
/// [`TimeError::BeforeUtc`] before 1972-01-01, and
/// [`TimeError::PastLeapSeconds`] from [`EXPIRES_MJD`] on.
pub const fn tai_minus_utc_s(date: Date) -> Result<i32, TimeError> {
    match step_index(date.mjd()) {
        Ok(i) => Ok(TABLE[i].tai_minus_utc_s),
        Err(e) => Err(e),
    }
}

/// Whether the UTC day `date` ends with a leap second, 23:59:60.
///
/// # Errors
///
/// As [`tai_minus_utc_s`]: the day must be covered by the table.
pub const fn ends_with_leap_second(date: Date) -> Result<bool, TimeError> {
    let mjd = date.mjd();
    match step_index(mjd) {
        Ok(i) => Ok(i + 1 < TABLE.len() && TABLE[i + 1].mjd == mjd + 1),
        Err(e) => Err(e),
    }
}

/// The next UTC day after `date` that ends with a leap second, or
/// `None` if none is announced before [`EXPIRES_MJD`].
///
/// # Errors
///
/// [`TimeError::PastLeapSeconds`] if `date` is on or after [`EXPIRES_MJD`],
/// where the table cannot say.
pub const fn next_leap_second(date: Date) -> Result<Option<Date>, TimeError> {
    let mjd = date.mjd();
    if mjd >= EXPIRES_MJD {
        return Err(TimeError::PastLeapSeconds);
    }
    let mut i = 1;
    while i < TABLE.len() {
        // The day before a step ends with its leap second.
        if TABLE[i].mjd - 1 > mjd {
            return Ok(Date::from_mjd(TABLE[i].mjd - 1));
        }
        i += 1;
    }
    Ok(None)
}

/// The index of the step in force on the UTC day `mjd`.
pub(crate) const fn step_index(mjd: i64) -> Result<usize, TimeError> {
    if mjd < TABLE[0].mjd {
        return Err(TimeError::BeforeUtc);
    }
    if mjd >= EXPIRES_MJD {
        return Err(TimeError::PastLeapSeconds);
    }
    let mut i = TABLE.len() - 1;
    while TABLE[i].mjd > mjd {
        i -= 1;
    }
    Ok(i)
}
