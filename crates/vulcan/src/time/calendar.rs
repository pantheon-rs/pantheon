//! Gregorian calendar dates as whole numbers: validation, leap years, day
//! of year, weekday, and the modified Julian day number.
//!
//! Dates are proleptic Gregorian from 4800 BC (year −4799), as in ERFA's
//! `eraCal2jd`, to year 99 999. The day number is the modified Julian date
//! (MJD) of the date's midnight, `JD − 2 400 000.5`, an integer; the
//! conversions are the integer algorithms of ERFA's `eraCal2jd` and
//! `eraJd2cal` (Fliegel and Van Flandern, 1968), exact over the whole
//! range.
//!
//! ```
//! use vulcan::calendar::{Date, Weekday};
//!
//! let j2000 = Date::new(2000, 1, 1).unwrap();
//! assert_eq!(j2000.mjd(), 51_544);
//! assert_eq!(j2000.weekday(), Weekday::Saturday);
//! assert_eq!(Date::from_mjd(51_544), Some(j2000));
//! assert_eq!(Date::new(2023, 2, 29), None);
//! ```

/// The first year of the calendar, 4800 BC.
pub const YEAR_MIN: i32 = -4_799;
/// The last year of the calendar.
pub const YEAR_MAX: i32 = 99_999;
/// The MJD of [`YEAR_MIN`]-01-01.
pub const MJD_MIN: i64 = -2_431_739;
/// The MJD of [`YEAR_MAX`]-12-31.
pub const MJD_MAX: i64 = 35_845_308;

/// A valid date of the proleptic Gregorian calendar between [`YEAR_MIN`]
/// and [`YEAR_MAX`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Date {
    year: i32,
    month: u8,
    day: u8,
}

/// A day of the week.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Weekday {
    /// Day 0 of the GPS week.
    Sunday,
    /// Day 1.
    Monday,
    /// Day 2.
    Tuesday,
    /// Day 3.
    Wednesday,
    /// Day 4.
    Thursday,
    /// Day 5.
    Friday,
    /// Day 6.
    Saturday,
}

impl Weekday {
    /// The weekday `days` days after a Sunday (negative counts back).
    pub const fn from_days_after_sunday(days: i64) -> Self {
        match days.rem_euclid(7) {
            0 => Self::Sunday,
            1 => Self::Monday,
            2 => Self::Tuesday,
            3 => Self::Wednesday,
            4 => Self::Thursday,
            5 => Self::Friday,
            _ => Self::Saturday,
        }
    }

    /// Days since Sunday, `0..7`: Sunday is 0, as in the GPS week.
    pub const fn days_from_sunday(self) -> u8 {
        self as u8
    }
}

/// Whether `year` has 366 days: divisible by 4, and not by 100 unless also
/// by 400.
pub const fn is_leap_year(year: i32) -> bool {
    year % 4 == 0 && (year % 100 != 0 || year % 400 == 0)
}

/// The number of days in `month` (1 to 12) of `year`, or `None` for a
/// month out of range.
pub const fn days_in_month(year: i32, month: u8) -> Option<u8> {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => Some(31),
        4 | 6 | 9 | 11 => Some(30),
        2 if is_leap_year(year) => Some(29),
        2 => Some(28),
        _ => None,
    }
}

/// Days before the first of `month` in a common year, `month` in 1..=12.
const DAYS_BEFORE_MONTH: [u16; 12] = [0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334];

impl Date {
    /// The date `year-month-day`, or `None` if it is not a date of the
    /// calendar (month out of 1 to 12, day past the month's end, year out
    /// of range).
    pub const fn new(year: i32, month: u8, day: u8) -> Option<Self> {
        if year < YEAR_MIN || year > YEAR_MAX {
            return None;
        }
        match days_in_month(year, month) {
            Some(last) if day >= 1 && day <= last => Some(Self { year, month, day }),
            _ => None,
        }
    }

    /// The year; 0 is 1 BC.
    pub const fn year(self) -> i32 {
        self.year
    }

    /// The month, 1 to 12.
    pub const fn month(self) -> u8 {
        self.month
    }

    /// The day of the month, from 1.
    pub const fn day(self) -> u8 {
        self.day
    }

    /// The modified Julian date of this date's midnight (ERFA `eraCal2jd`).
    pub const fn mjd(self) -> i64 {
        let (year, month, day) = (self.year as i64, self.month as i64, self.day as i64);
        // -1 for January and February, which count with the year before.
        let my = (month - 14) / 12;
        let ypmy = year + my;
        (1_461 * (ypmy + 4_800)) / 4 + (367 * (month - 2 - 12 * my)) / 12
            - (3 * ((ypmy + 4_900) / 100)) / 4
            + day
            - 2_432_076
    }

    /// The date whose midnight is modified Julian date `mjd`, or `None`
    /// below [`MJD_MIN`] or above [`MJD_MAX`] (ERFA `eraJd2cal`).
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)] // In range by the guard.
    pub const fn from_mjd(mjd: i64) -> Option<Self> {
        if mjd < MJD_MIN || mjd > MJD_MAX {
            return None;
        }
        // The Julian day number of the date's noon, shifted.
        let mut l = mjd + 2_400_001 + 68_569;
        let n = (4 * l) / 146_097;
        l -= (146_097 * n + 3) / 4;
        let i = (4_000 * (l + 1)) / 1_461_001;
        l -= (1_461 * i) / 4 - 31;
        let k = (80 * l) / 2_447;
        let day = l - (2_447 * k) / 80;
        let l = k / 11;
        let month = k + 2 - 12 * l;
        let year = 100 * (n - 49) + i + l;
        Some(Self {
            year: year as i32,
            month: month as u8,
            day: day as u8,
        })
    }

    /// The day of the year, from 1 on January 1.
    pub const fn day_of_year(self) -> u16 {
        let leap = if self.month > 2 && is_leap_year(self.year) {
            1
        } else {
            0
        };
        DAYS_BEFORE_MONTH[(self.month - 1) as usize % 12] + leap + self.day as u16
    }

    /// The date that is day `day_of_year` (from 1) of `year`, or `None` if
    /// the year has no such day or is out of range.
    #[allow(clippy::cast_possible_truncation)] // A day of the month fits.
    pub const fn from_day_of_year(year: i32, day_of_year: u16) -> Option<Self> {
        let leap = is_leap_year(year) as u16;
        if day_of_year == 0 || day_of_year > 365 + leap {
            return None;
        }
        let mut month: u8 = 12;
        while month > 1 {
            let before = DAYS_BEFORE_MONTH[(month - 1) as usize] + if month > 2 { leap } else { 0 };
            if day_of_year > before {
                return Self::new(year, month, (day_of_year - before) as u8);
            }
            month -= 1;
        }
        Self::new(year, 1, day_of_year as u8)
    }

    /// The decimal year at `fraction_of_day` (0 to 1) into this date,
    /// `year + (day_of_year − 1 + fraction) / days_in_year`, as the
    /// geomagnetic models take it.
    pub fn decimal_year(self, fraction_of_day: f64) -> f64 {
        let days = if is_leap_year(self.year) {
            366.0
        } else {
            365.0
        };
        f64::from(self.year) + (f64::from(self.day_of_year() - 1) + fraction_of_day) / days
    }

    /// The day of the week.
    pub const fn weekday(self) -> Weekday {
        // MJD 0, 1858-11-17, was a Wednesday.
        Weekday::from_days_after_sunday(self.mjd() + 3)
    }
}
