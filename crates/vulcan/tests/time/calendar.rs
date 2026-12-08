//! Calendar dates against ERFA's `eraCal2jd` and `eraJd2cal`, and the
//! C++ Vulcan's leap-year and day-of-year cases.

use vulcan::calendar::{
    Date, MJD_MAX, MJD_MIN, Weekday, YEAR_MAX, YEAR_MIN, days_in_month, is_leap_year,
};

use super::erfa_reference::{CAL2JD, JD2CAL};

#[test]
fn modified_julian_dates_match_erfa() {
    for &(year, month, day, mjd) in CAL2JD {
        let date = Date::new(year, month, day).unwrap();
        assert_eq!(date.mjd(), mjd, "{date:?}");
        assert_eq!(Date::from_mjd(mjd), Some(date), "{mjd}");
    }
    for &(mjd, year, month, day) in JD2CAL {
        assert_eq!(Date::from_mjd(mjd), Date::new(year, month, day), "{mjd}");
    }
}

#[test]
fn every_day_round_trips_through_its_mjd() {
    // Consecutive days have consecutive day numbers across four centuries
    // and the proleptic years around 0.
    for start in [-2_431_739, -680_000, 40_000, 140_000] {
        let mut previous = Date::from_mjd(start - 1).unwrap_or(Date::new(YEAR_MIN, 1, 1).unwrap());
        for mjd in start..start + 146_097 {
            let date = Date::from_mjd(mjd).unwrap();
            assert_eq!(date.mjd(), mjd);
            assert!(
                mjd == MJD_MIN || date > previous,
                "{date:?} after {previous:?}"
            );
            previous = date;
        }
    }
}

#[test]
fn the_range_is_closed() {
    assert_eq!(Date::new(YEAR_MIN, 1, 1).map(Date::mjd), Some(MJD_MIN));
    assert_eq!(Date::new(YEAR_MAX, 12, 31).map(Date::mjd), Some(MJD_MAX));
    assert_eq!(Date::from_mjd(MJD_MIN - 1), None);
    assert_eq!(Date::from_mjd(MJD_MAX + 1), None);
    assert_eq!(Date::new(YEAR_MIN - 1, 12, 31), None);
    assert_eq!(Date::new(YEAR_MAX + 1, 1, 1), None);
}

#[test]
fn invalid_dates_are_refused() {
    for (year, month, day) in [
        (2023, 2, 29),
        (1900, 2, 29),
        (2024, 2, 30),
        (2024, 4, 31),
        (2024, 0, 1),
        (2024, 13, 1),
        (2024, 1, 0),
        (2024, 1, 32),
    ] {
        assert_eq!(Date::new(year, month, day), None, "{year}-{month}-{day}");
    }
    assert!(Date::new(2000, 2, 29).is_some());
    assert_eq!(days_in_month(2024, 13), None);
}

#[test]
fn leap_years_follow_the_gregorian_rule() {
    assert!(is_leap_year(2000));
    assert!(!is_leap_year(1900));
    assert!(is_leap_year(2004));
    assert!(!is_leap_year(2001));
    assert!(is_leap_year(2024));
    assert!(is_leap_year(0));
    assert!(is_leap_year(-4));
    assert!(!is_leap_year(-100));
    for year in 1900..2100 {
        let days = Date::new(year + 1, 1, 1).unwrap().mjd() - Date::new(year, 1, 1).unwrap().mjd();
        assert_eq!(days, if is_leap_year(year) { 366 } else { 365 }, "{year}");
    }
}

#[test]
fn day_of_year_counts_from_january_first() {
    let doy = |y, m, d| Date::new(y, m, d).unwrap().day_of_year();
    assert_eq!(doy(2024, 1, 1), 1);
    assert_eq!(doy(2024, 2, 29), 60);
    assert_eq!(doy(2024, 3, 1), 61);
    assert_eq!(doy(2023, 3, 1), 60);
    assert_eq!(doy(2024, 12, 31), 366);
    assert_eq!(doy(2023, 12, 31), 365);
    for year in [1900, 2023, 2024] {
        let first = Date::new(year, 1, 1).unwrap().mjd();
        let length = if is_leap_year(year) { 366 } else { 365 };
        for n in 1..=length {
            let date = Date::from_day_of_year(year, n).unwrap();
            assert_eq!(date.mjd(), first + i64::from(n) - 1, "{year} day {n}");
            assert_eq!(date.day_of_year(), n);
        }
        assert_eq!(Date::from_day_of_year(year, 0), None);
        assert_eq!(Date::from_day_of_year(year, length + 1), None);
    }
    assert_eq!(Date::from_day_of_year(YEAR_MAX + 1, 1), None);
}

#[test]
fn weekdays_follow_known_dates() {
    let weekday = |y, m, d| Date::new(y, m, d).unwrap().weekday();
    assert_eq!(weekday(1858, 11, 17), Weekday::Wednesday);
    assert_eq!(weekday(1980, 1, 6), Weekday::Sunday); // The GPS epoch.
    assert_eq!(weekday(2000, 1, 1), Weekday::Saturday);
    assert_eq!(weekday(1970, 1, 1), Weekday::Thursday);
    assert_eq!(weekday(2026, 12, 8), Weekday::Tuesday);
    assert_eq!(Weekday::from_days_after_sunday(-1), Weekday::Saturday);
    assert_eq!(Weekday::from_days_after_sunday(15), Weekday::Monday);
    assert_eq!(Weekday::Saturday.days_from_sunday(), 6);
}
