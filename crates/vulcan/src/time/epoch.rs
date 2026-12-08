//! An instant in time, read in every time scale: TAI, TT, GPS, UTC and
//! TDB, as Julian dates, calendar dates and GPS weeks.
//!
//! An [`Epoch`] is atlas's integer-nanosecond [`Time`] of TAI since
//! 2000-01-01 12:00:00 TAI, so a millisecond loop over centuries steps
//! exactly and two runs agree bit for bit. The scales relate as
//!
//! - `TT = TAI + 32.184 s` and `GPS = TAI − 19 s`, exactly (IERS
//!   Conventions 2010, chapter 10; IS-GPS-200);
//! - `UTC = TAI − ΔAT`, with `ΔAT` the whole seconds of the
//!   [leap-second table](crate::leap_seconds), 23:59:60 included;
//! - `TDB ≈ TT + 1.657 ms sin g + 13.85 µs sin 2g`, the two-term series of
//!   the Astronomical Almanac, to about 35 µs ([`tdb_minus_tt_s`]).
//!
//! Model code takes elapsed time as a generic float: an epoch fixes the
//! start, and [`Epoch::secs_since`] or [`Epoch::tt_since_j2000`] gives the
//! seconds a model, or an optimizer, varies.
//!
//! ```
//! use vulcan::calendar::Date;
//! use vulcan::epoch::{Epoch, UtcTime};
//!
//! let launch = Epoch::from_utc(UtcTime::new(Date::new(2024, 3, 1).unwrap(), 12, 0, 0, 0))
//!     .unwrap();
//! // 37 leap seconds in 2024, and TT 32.184 s ahead of TAI.
//! assert_eq!(launch.tai_minus_utc_s(), Ok(37));
//! let tt = launch.tt_jd();
//! assert_eq!(tt.day, 2_460_370.5);
//! assert!((tt.fraction * 86_400.0 - (43_200.0 + 37.0 + 32.184)).abs() < 1e-9);
//! // GPS week 2303, Friday noon.
//! let gps = launch.gps_week();
//! assert_eq!((gps.week, gps.seconds_of_week.as_nanos()), (2_303, 475_218_000_000_000));
//! ```

use atlas::Float;
use atlas::time::{NANOS_PER_SECOND, Time};

use crate::calendar::{Date, Weekday};
use crate::julian_date::JulianDate;
use crate::leap_seconds::{self, TABLE};

/// Nanoseconds per day.
const DAY_NS: i64 = 86_400 * NANOS_PER_SECOND;
/// Nanoseconds per GPS week.
const WEEK_NS: i64 = 7 * DAY_NS;
/// `TT − TAI`, in ns.
const TT_MINUS_TAI_NS: i64 = 32_184_000_000;
/// `TAI − GPS`, in ns.
const TAI_MINUS_GPS_NS: i64 = 19 * NANOS_PER_SECOND;
/// The MJD of the day whose noon is the epoch's zero.
const MJD_J2000_DAY: i64 = 51_544;
/// The GPS epoch, 1980-01-06 00:00:00 UTC (00:00:19 TAI), in ns of TAI
/// since the zero: MJD 44 244.
const GPS_EPOCH_NS: i64 = ((44_244 - MJD_J2000_DAY) * 86_400 - 43_200 + 19) * NANOS_PER_SECOND;
/// The farthest an epoch may be from the zero, about 270 years, so that
/// shifting between scales never overflows.
const LIMIT_NS: i64 = 8_500_000_000 * NANOS_PER_SECOND;

/// Why a time could not be converted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TimeError {
    /// A clock field out of range, or 23:59:60 on a day without a leap
    /// second.
    InvalidTime,
    /// A UTC time before 1972-01-01, when `TAI − UTC` was not whole
    /// seconds.
    BeforeUtc,
    /// A UTC time on or after the leap-second table's
    /// [expiry](crate::leap_seconds::EXPIRES_MJD).
    PastLeapSeconds,
    /// A value that is not finite, or further than about 270 years from
    /// 2000.
    OutOfRange,
}

/// A UTC calendar date and time of day; `second` is 60 during a leap
/// second.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct UtcTime {
    /// The UTC date.
    pub date: Date,
    /// Hour, 0 to 23.
    pub hour: u8,
    /// Minute, 0 to 59.
    pub minute: u8,
    /// Second, 0 to 59, or 60 in a leap second.
    pub second: u8,
    /// Nanoseconds into the second, below 10⁹.
    pub nanosecond: u32,
}

impl UtcTime {
    /// `date` at `hour:minute:second` and `nanosecond`; checked when it
    /// becomes an [`Epoch`].
    pub const fn new(date: Date, hour: u8, minute: u8, second: u8, nanosecond: u32) -> Self {
        Self {
            date,
            hour,
            minute,
            second,
            nanosecond,
        }
    }
}

/// ISO 8601 in UTC, to the nanosecond: `2016-12-31T23:59:60.250000000Z`.
impl core::fmt::Display for UtcTime {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "{:04}-{:02}-{:02}T{:02}:{:02}:{:02}.{:09}Z",
            self.date.year(),
            self.date.month(),
            self.date.day(),
            self.hour,
            self.minute,
            self.second,
            self.nanosecond
        )
    }
}

/// A GPS week number and the time into the week, from Sunday 00:00:00 GPS.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct GpsWeek {
    /// Weeks since the GPS epoch, 1980-01-06, not wrapped at 1024.
    pub week: i64,
    /// Time into the week, `0..7 days` when read from an [`Epoch`].
    pub seconds_of_week: Time,
}

impl GpsWeek {
    /// The full week from a week number broadcast modulo `modulus` (1024
    /// in the legacy navigation message, 8192 in CNAV), taken as the one
    /// nearest to the week of `near`; `None` for a modulus below 1.
    ///
    /// A receiver's own clock or the last known fix makes a good `near`:
    /// it must be within half a modulus, about ten years for 1024.
    pub const fn resolve(
        truncated_week: i64,
        modulus: i64,
        seconds_of_week: Time,
        near: Epoch,
    ) -> Option<Self> {
        if modulus < 1 {
            return None;
        }
        let reference = near.gps_week().week;
        // The offset from the reference to the truncated week, in
        // [-modulus/2, modulus/2).
        // Both reduced first, so nothing can overflow.
        let half = modulus / 2;
        let difference = truncated_week.rem_euclid(modulus) - reference.rem_euclid(modulus);
        let offset = (difference + half).rem_euclid(modulus) - half;
        Some(Self {
            week: reference + offset,
            seconds_of_week,
        })
    }

    /// The day of the week; day 0 is Sunday.
    pub const fn weekday(self) -> Weekday {
        Weekday::from_days_after_sunday(self.seconds_of_week.as_nanos().div_euclid(DAY_NS))
    }

    /// The time into the day, GPS.
    pub const fn time_of_day(self) -> Time {
        Time::from_nanos(self.seconds_of_week.as_nanos().rem_euclid(DAY_NS))
    }
}

/// An instant, as TAI since 2000-01-01 12:00:00 TAI, within about 270
/// years of it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Epoch {
    tai_ns: i64,
}

impl Epoch {
    /// 2000-01-01 12:00:00 TAI, the zero. J2000.0 itself is 12:00:00 TT,
    /// 32.184 s earlier.
    pub const TAI_J2000: Self = Self { tai_ns: 0 };

    /// The epoch `tai` after 2000-01-01 12:00:00 TAI, or `None` past
    /// about 270 years.
    pub const fn from_tai_since_j2000(tai: Time) -> Option<Self> {
        Self::from_ns(tai.as_nanos() as i128)
    }

    /// TAI since 2000-01-01 12:00:00 TAI.
    pub const fn tai_since_j2000(self) -> Time {
        Time::from_nanos(self.tai_ns)
    }

    /// The epoch `tt` after J2000.0, 2000-01-01 12:00:00 TT, or `None`
    /// past about 270 years.
    pub const fn from_tt_since_j2000(tt: Time) -> Option<Self> {
        Self::from_ns(tt.as_nanos() as i128 - TT_MINUS_TAI_NS as i128)
    }

    /// TT since J2000.0, 2000-01-01 12:00:00 TT: the time argument of the
    /// IAU's Earth rotation, precession and ephemeris models.
    pub const fn tt_since_j2000(self) -> Time {
        Time::from_nanos(self.tai_ns + TT_MINUS_TAI_NS)
    }

    /// The epoch `gps` after the GPS epoch, 1980-01-06 00:00:00 UTC, or
    /// `None` past about 270 years from 2000.
    pub const fn from_gps_since_gps_epoch(gps: Time) -> Option<Self> {
        Self::from_ns(gps.as_nanos() as i128 + GPS_EPOCH_NS as i128)
    }

    /// GPS time since the GPS epoch, 1980-01-06 00:00:00 UTC.
    pub const fn gps_since_gps_epoch(self) -> Time {
        Time::from_nanos(self.tai_ns - GPS_EPOCH_NS)
    }

    /// The epoch at GPS week `gps.week` and `gps.seconds_of_week` into it
    /// (which may run past a week), or `None` past about 270 years.
    pub const fn from_gps_week(gps: GpsWeek) -> Option<Self> {
        Self::from_ns(
            GPS_EPOCH_NS as i128
                + gps.week as i128 * WEEK_NS as i128
                + gps.seconds_of_week.as_nanos() as i128,
        )
    }

    /// The GPS week and the time into it.
    pub const fn gps_week(self) -> GpsWeek {
        let gps = self.tai_ns - GPS_EPOCH_NS;
        GpsWeek {
            week: gps.div_euclid(WEEK_NS),
            seconds_of_week: Time::from_nanos(gps.rem_euclid(WEEK_NS)),
        }
    }

    /// The epoch at Julian date `jd` in TAI.
    ///
    /// # Errors
    ///
    /// [`TimeError::OutOfRange`] if `jd` is not finite or past about 270
    /// years from 2000.
    pub fn from_tai_jd(jd: JulianDate) -> Result<Self, TimeError> {
        Self::from_jd(jd, 0)
    }

    /// The epoch at Julian date `jd` in TT.
    ///
    /// # Errors
    ///
    /// As [`from_tai_jd`](Self::from_tai_jd).
    pub fn from_tt_jd(jd: JulianDate) -> Result<Self, TimeError> {
        Self::from_jd(jd, TT_MINUS_TAI_NS)
    }

    /// The epoch at Julian date `jd` in GPS time.
    ///
    /// # Errors
    ///
    /// As [`from_tai_jd`](Self::from_tai_jd).
    pub fn from_gps_jd(jd: JulianDate) -> Result<Self, TimeError> {
        Self::from_jd(jd, -TAI_MINUS_GPS_NS)
    }

    /// The Julian date in TAI, split at the day's midnight.
    pub fn tai_jd(self) -> JulianDate {
        julian(self.tai_ns)
    }

    /// The Julian date in TT, split at the day's midnight.
    pub fn tt_jd(self) -> JulianDate {
        julian(self.tai_ns + TT_MINUS_TAI_NS)
    }

    /// The Julian date in GPS time, split at the day's midnight.
    pub fn gps_jd(self) -> JulianDate {
        julian(self.tai_ns - TAI_MINUS_GPS_NS)
    }

    /// The Julian date in TDB, by [`tdb_minus_tt_s`], to about 35 µs,
    /// split at the TDB day's midnight: within 1.7 ms of a TT midnight
    /// the correction moves the instant into the neighbouring day.
    pub fn tdb_jd(self) -> JulianDate {
        let tt = self.tt_jd();
        let tt_s = self.tt_since_j2000().as_secs_f64();
        let fraction = tt.fraction + tdb_minus_tt_s(tt_s) / 86_400.0;
        let carry = Float::floor(fraction);
        JulianDate::new(tt.day + carry, fraction - carry)
    }

    /// Julian centuries of TT since J2000.0.
    pub fn tt_centuries_since_j2000(self) -> f64 {
        crate::julian_date::julian_centuries(self.tt_since_j2000().as_secs_f64())
    }

    /// The epoch at a UTC date and time.
    ///
    /// # Errors
    ///
    /// [`TimeError::InvalidTime`] for a clock field out of range or a
    /// second 60 that is not a leap second; [`TimeError::BeforeUtc`] and
    /// [`TimeError::PastLeapSeconds`] outside the leap-second table.
    pub const fn from_utc(utc: UtcTime) -> Result<Self, TimeError> {
        let leap_day = match leap_seconds::ends_with_leap_second(utc.date) {
            Ok(leap) => leap,
            Err(e) => return Err(e),
        };
        let leap_second = utc.hour == 23 && utc.minute == 59 && utc.second == 60 && leap_day;
        if utc.hour > 23
            || utc.minute > 59
            || (utc.second > 59 && !leap_second)
            || utc.nanosecond as i64 >= NANOS_PER_SECOND
        {
            return Err(TimeError::InvalidTime);
        }
        let offset = match leap_seconds::tai_minus_utc_s(utc.date) {
            Ok(s) => s as i64,
            Err(e) => return Err(e),
        };
        let second_of_day = utc.hour as i64 * 3_600 + utc.minute as i64 * 60 + utc.second as i64;
        // Elapsed UTC seconds within the day are SI seconds, the leap
        // second included, so TAI is the day's start plus them.
        let tai_ns = (utc.date.mjd() - MJD_J2000_DAY) * DAY_NS - DAY_NS / 2
            + (second_of_day + offset) * NANOS_PER_SECOND
            + utc.nanosecond as i64;
        Ok(Self { tai_ns })
    }

    /// The UTC date and time; `second` is 60 during a leap second.
    ///
    /// # Errors
    ///
    /// [`TimeError::BeforeUtc`] and [`TimeError::PastLeapSeconds`] outside
    /// the leap-second table.
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)] // Fields in range.
    pub const fn to_utc(self) -> Result<UtcTime, TimeError> {
        let (offset, in_leap) = match leap_offset(self.tai_ns) {
            Ok(found) => found,
            Err(e) => return Err(e),
        };
        // UTC nanoseconds since the zero day's midnight; a leap second is
        // read as the second before it, and labelled 60 below.
        let mut utc = self.tai_ns + DAY_NS / 2 - offset * NANOS_PER_SECOND;
        if in_leap {
            utc -= NANOS_PER_SECOND;
        }
        let Some(date) = Date::from_mjd(MJD_J2000_DAY + utc.div_euclid(DAY_NS)) else {
            return Err(TimeError::OutOfRange);
        };
        let of_day = utc.rem_euclid(DAY_NS);
        let second_of_day = of_day / NANOS_PER_SECOND;
        Ok(UtcTime {
            date,
            hour: (second_of_day / 3_600) as u8,
            minute: (second_of_day / 60 % 60) as u8,
            second: (second_of_day % 60) as u8 + in_leap as u8,
            nanosecond: (of_day % NANOS_PER_SECOND) as u32,
        })
    }

    /// `TAI − UTC`, in s, at this instant; during a leap second, the value
    /// before it.
    ///
    /// # Errors
    ///
    /// As [`to_utc`](Self::to_utc).
    pub const fn tai_minus_utc_s(self) -> Result<i32, TimeError> {
        match leap_offset(self.tai_ns) {
            #[allow(clippy::cast_possible_truncation)] // A table value.
            Ok((offset, _)) => Ok(offset as i32),
            Err(e) => Err(e),
        }
    }

    /// The Julian date in UTC, split at the day's midnight, with the
    /// fraction of a leap-second day over its 86 401 s: SOFA's quasi-JD
    /// (`eraUtctai`).
    ///
    /// # Errors
    ///
    /// As [`to_utc`](Self::to_utc).
    #[allow(clippy::cast_precision_loss)] // Below 2⁵³.
    pub fn utc_jd(self) -> Result<JulianDate, TimeError> {
        let utc = self.to_utc()?;
        let length_s = utc_day_length_s(utc.date)?;
        let of_day_ns =
            (i64::from(utc.hour) * 3_600 + i64::from(utc.minute) * 60 + i64::from(utc.second))
                * NANOS_PER_SECOND
                + i64::from(utc.nanosecond);
        Ok(JulianDate::from_mjd(
            utc.date.mjd() as f64,
            of_day_ns as f64 / (length_s as f64 * 1e9),
        ))
    }

    /// The epoch at SOFA quasi-JD `jd` in UTC (see [`utc_jd`](Self::utc_jd)).
    ///
    /// # Errors
    ///
    /// [`TimeError::OutOfRange`] for a non-finite or far `jd`, and the
    /// errors of [`from_utc`](Self::from_utc).
    pub fn from_utc_jd(jd: JulianDate) -> Result<Self, TimeError> {
        let (mjd, fraction) = split_days(jd, crate::constants::time::JD_MJD_ZERO)?;
        let date = Date::from_mjd(mjd).ok_or(TimeError::OutOfRange)?;
        let midnight = Self::from_utc(UtcTime::new(date, 0, 0, 0, 0))?;
        #[allow(clippy::cast_precision_loss)]
        let length_s = utc_day_length_s(date)? as f64;
        let of_day = Time::from_secs_f64(fraction * length_s).ok_or(TimeError::OutOfRange)?;
        midnight.checked_add(of_day).ok_or(TimeError::OutOfRange)
    }

    /// `self + span`, or `None` past about 270 years from 2000.
    pub const fn checked_add(self, span: Time) -> Option<Self> {
        Self::from_ns(self.tai_ns as i128 + span.as_nanos() as i128)
    }

    /// The time from `earlier` to `self`, exact; `None` only for epochs
    /// more than about 290 years apart.
    pub const fn since(self, earlier: Self) -> Option<Time> {
        match self.tai_ns.checked_sub(earlier.tai_ns) {
            Some(ns) => Some(Time::from_nanos(ns)),
            None => None,
        }
    }

    /// Seconds from `earlier` to `self`: the elapsed time model code takes
    /// as a float. The difference is exact before the conversion, as in
    /// [`Time::as_secs_f64`].
    #[allow(clippy::cast_precision_loss)] // The one rounding.
    pub fn secs_since(self, earlier: Self) -> f64 {
        let ns = i128::from(self.tai_ns) - i128::from(earlier.tai_ns);
        let second = i128::from(NANOS_PER_SECOND);
        (ns / second) as f64 + (ns % second) as f64 / 1e9
    }

    #[allow(clippy::cast_possible_truncation)] // In range by the guard.
    const fn from_ns(tai_ns: i128) -> Option<Self> {
        if tai_ns < -(LIMIT_NS as i128) || tai_ns > LIMIT_NS as i128 {
            return None;
        }
        Some(Self {
            tai_ns: tai_ns as i64,
        })
    }

    /// The epoch at `jd` in a scale `scale_minus_tai_ns` ahead of TAI.
    fn from_jd(jd: JulianDate, scale_minus_tai_ns: i64) -> Result<Self, TimeError> {
        let (days, fraction) = split_days(jd, crate::constants::time::JD_J2000)?;
        let of_day = Time::from_secs_f64(fraction * 86_400.0).ok_or(TimeError::OutOfRange)?;
        Self::from_ns(
            i128::from(days) * i128::from(DAY_NS) + i128::from(of_day.as_nanos())
                - i128::from(scale_minus_tai_ns),
        )
        .ok_or(TimeError::OutOfRange)
    }
}

/// `TDB − TT`, in s, at `tt_secs_since_j2000` seconds of TT after J2000.0:
/// `1.657 ms sin g + 13.85 µs sin 2g` with the Earth's mean anomaly
/// `g = 357.53° + 0.985 600 28° d`, `d` in days.
///
/// The two leading terms of the Fairhead and Bretagnon series, from the
/// Astronomical Almanac (and USNO Circular 179, eq. 2.6); within about
/// 35 µs of ERFA's full `eraDtdb` at the geocenter over 1950 to 2050.
pub fn tdb_minus_tt_s<T: Float>(tt_secs_since_j2000: T) -> T {
    let days = tt_secs_since_j2000 / T::from(86_400.0);
    let g = crate::angle::deg_to_rad(T::from(357.53) + T::from(0.985_600_28) * days);
    T::from(0.001_657) * g.sin() + T::from(0.000_013_85) * (g + g).sin()
}

/// `TAI − UTC` at `tai_ns`, and whether `tai_ns` is inside a leap second.
const fn leap_offset(tai_ns: i64) -> Result<(i64, bool), TimeError> {
    // TAI of the UTC midnight where step `i` takes effect.
    const fn start(i: usize) -> i64 {
        (TABLE[i].mjd - MJD_J2000_DAY) * DAY_NS - DAY_NS / 2
            + TABLE[i].tai_minus_utc_s as i64 * NANOS_PER_SECOND
    }
    if tai_ns < start(0) {
        return Err(TimeError::BeforeUtc);
    }
    let last = TABLE.len() - 1;
    let expiry = (leap_seconds::EXPIRES_MJD - MJD_J2000_DAY) * DAY_NS - DAY_NS / 2
        + TABLE[last].tai_minus_utc_s as i64 * NANOS_PER_SECOND;
    if tai_ns >= expiry {
        return Err(TimeError::PastLeapSeconds);
    }
    let mut i = last;
    while i > 0 && start(i) > tai_ns {
        i -= 1;
    }
    let offset = TABLE[i].tai_minus_utc_s as i64;
    let in_leap = i < last && {
        let step = TABLE[i + 1].tai_minus_utc_s as i64 - offset;
        tai_ns >= start(i + 1) - step * NANOS_PER_SECOND
    };
    Ok((offset, in_leap))
}

/// Seconds in the UTC day `date`: 86 401 if it ends with a leap second.
fn utc_day_length_s(date: Date) -> Result<i64, TimeError> {
    Ok(if leap_seconds::ends_with_leap_second(date)? {
        86_401
    } else {
        86_400
    })
}

/// The Julian date `ns` after 2000-01-01 12:00 in some scale, split at
/// midnight: `(2400000.5 + MJD, fraction of the day)`.
#[allow(clippy::cast_precision_loss)] // Day counts and day nanoseconds are below 2⁵³.
fn julian(ns: i64) -> JulianDate {
    let from_midnight = ns + DAY_NS / 2;
    JulianDate::from_mjd(
        (MJD_J2000_DAY + from_midnight.div_euclid(DAY_NS)) as f64,
        from_midnight.rem_euclid(DAY_NS) as f64 / DAY_NS as f64,
    )
}

/// `jd − origin` as whole days and a fraction in `[0, 1)`, with the large
/// parts taken off exactly; `origin` is a whole or half day.
#[allow(clippy::cast_possible_truncation)] // Whole numbers below 10¹².
fn split_days(jd: JulianDate, origin: f64) -> Result<(i64, f64), TimeError> {
    // Far enough for any epoch, near enough that the casts are exact.
    const FAR_DAYS: f64 = 1e12;
    let parts = [jd.day, jd.fraction, origin];
    if parts
        .iter()
        .any(|p| !p.is_finite() || Float::abs(*p) > FAR_DAYS)
    {
        return Err(TimeError::OutOfRange);
    }
    let (a, b, o) = (
        Float::floor(jd.day),
        Float::floor(jd.fraction),
        Float::floor(origin),
    );
    // Each difference is exact: a number less its floor.
    let fraction = (jd.day - a) + (jd.fraction - b) - (origin - o);
    let carry = Float::floor(fraction);
    let whole = a as i64 + b as i64 - o as i64 + carry as i64;
    Ok((whole, fraction - carry))
}
