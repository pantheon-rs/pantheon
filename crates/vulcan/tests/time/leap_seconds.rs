//! The leap-second table: its shape, the IERS dates, its expiry, and
//! refusals outside it.

use std::time::{SystemTime, UNIX_EPOCH};

use vulcan::calendar::Date;
use vulcan::epoch::TimeError;
use vulcan::leap_seconds::{
    EXPIRES_MJD, TABLE, ends_with_leap_second, next_leap_second, tai_minus_utc_s,
};

const fn date(year: i32, month: u8, day: u8) -> Date {
    match Date::new(year, month, day) {
        Some(date) => date,
        None => panic!("not a date"),
    }
}

/// The MJD of 1970-01-01.
const MJD_UNIX_EPOCH: i64 = 40_587;

#[test]
fn the_table_has_not_expired() {
    // Fails once IERS's file is past its expiry: fetch the new
    // Leap_Second.dat, append any new step and move EXPIRES_MJD.
    let now_s = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_secs();
    let today = MJD_UNIX_EPOCH + i64::try_from(now_s / 86_400).unwrap();
    assert!(
        today < EXPIRES_MJD,
        "the leap-second table expired on MJD {EXPIRES_MJD}"
    );
}

#[test]
fn steps_are_one_second_at_june_or_december_ends() {
    assert_eq!(TABLE[0].mjd, date(1972, 1, 1).mjd());
    assert_eq!(TABLE[0].tai_minus_utc_s, 10);
    assert_eq!(TABLE[27].mjd, date(2017, 1, 1).mjd());
    assert_eq!(TABLE[27].tai_minus_utc_s, 37);
    for pair in TABLE.windows(2) {
        assert_eq!(pair[1].tai_minus_utc_s - pair[0].tai_minus_utc_s, 1);
        let start = Date::from_mjd(pair[1].mjd).unwrap();
        assert_eq!(start.day(), 1, "{start:?}");
        assert!(matches!(start.month(), 1 | 7), "{start:?}");
    }
    assert!(EXPIRES_MJD > TABLE[27].mjd);
}

#[test]
fn offsets_by_utc_date() {
    let cases = [
        (date(1972, 1, 1), 10),
        (date(1972, 6, 15), 10),
        (date(1972, 6, 30), 10),
        (date(1972, 7, 1), 11),
        (date(1999, 1, 1), 32),
        (date(2005, 12, 31), 32),
        (date(2006, 1, 1), 33),
        (date(2024, 7, 15), 37),
        (date(2027, 6, 27), 37),
    ];
    for (d, offset) in cases {
        assert_eq!(tai_minus_utc_s(d), Ok(offset), "{d:?}");
    }
}

#[test]
fn dates_outside_the_table_are_errors() {
    // The C++ Vulcan returned 10 s for 1970; UTC then ran at another rate.
    assert_eq!(tai_minus_utc_s(date(1970, 1, 1)), Err(TimeError::BeforeUtc));
    assert_eq!(
        tai_minus_utc_s(date(1971, 12, 31)),
        Err(TimeError::BeforeUtc)
    );
    assert_eq!(
        tai_minus_utc_s(date(2027, 6, 28)),
        Err(TimeError::PastLeapSeconds)
    );
    assert_eq!(
        ends_with_leap_second(date(2030, 1, 1)),
        Err(TimeError::PastLeapSeconds)
    );
    assert_eq!(
        next_leap_second(date(2027, 6, 28)),
        Err(TimeError::PastLeapSeconds)
    );
}

#[test]
fn leap_second_days_are_the_days_before_each_step() {
    let mut count = 0;
    for mjd in TABLE[0].mjd..EXPIRES_MJD {
        let d = Date::from_mjd(mjd).unwrap();
        if ends_with_leap_second(d).unwrap() {
            count += 1;
            assert!(TABLE.iter().any(|s| s.mjd == mjd + 1), "{d:?}");
        }
    }
    assert_eq!(count, 27);
    assert_eq!(ends_with_leap_second(date(2016, 12, 31)), Ok(true));
    assert_eq!(ends_with_leap_second(date(2016, 12, 30)), Ok(false));
    assert_eq!(ends_with_leap_second(date(2017, 1, 1)), Ok(false));
}

#[test]
fn the_next_leap_second_is_found_or_none() {
    assert_eq!(
        next_leap_second(date(1960, 1, 1)),
        Ok(Some(date(1972, 6, 30)))
    );
    assert_eq!(
        next_leap_second(date(1972, 6, 29)),
        Ok(Some(date(1972, 6, 30)))
    );
    assert_eq!(
        next_leap_second(date(1972, 6, 30)),
        Ok(Some(date(1972, 12, 31)))
    );
    assert_eq!(
        next_leap_second(date(2012, 1, 1)),
        Ok(Some(date(2012, 6, 30)))
    );
    assert_eq!(next_leap_second(date(2016, 12, 31)), Ok(None));
    assert_eq!(next_leap_second(date(2026, 12, 8)), Ok(None));
}
