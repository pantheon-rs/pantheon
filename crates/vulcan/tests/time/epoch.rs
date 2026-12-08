//! Epochs: UTC, TAI and TT against ERFA, leap seconds read back as
//! 23:59:60, GPS weeks and their rollovers, TDB against ERFA's full
//! series, and nanosecond round trips.

#![allow(clippy::float_cmp)] // Exact conversions are compared exactly.

use atlas::time::Time;
use mercury::model;
use mercury::testing::{Options, assert_differentiable};
use vulcan::calendar::{Date, Weekday};
use vulcan::epoch::{Epoch, GpsWeek, TimeError, UtcTime, tdb_minus_tt_s};
use vulcan::julian_date::{JulianDate, julian_centuries};

use super::erfa_reference::{DTDB, UTC_JD, UTC_TAI_TT};

const fn utc(y: i32, mo: u8, d: u8, h: u8, mi: u8, s: u8, ns: u32) -> UtcTime {
    match Date::new(y, mo, d) {
        Some(date) => UtcTime::new(date, h, mi, s, ns),
        None => panic!("not a date"),
    }
}

/// `a − b` in seconds, two-part Julian dates subtracted part by part.
fn jd_diff_s(a: JulianDate, b: JulianDate) -> f64 {
    ((a.day - b.day) + (a.fraction - b.fraction)) * 86_400.0
}

#[test]
fn utc_to_tai_and_tt_match_erfa() {
    for &(y, mo, d, h, mi, s, ns, a1, a2, t1, t2) in UTC_TAI_TT {
        let utc = utc(y, mo, d, h, mi, s, ns);
        let epoch = Epoch::from_utc(utc).unwrap();
        // ERFA's two-part sum resolves about 10 ps; its float seconds
        // field, about 1 ns.
        let tai = jd_diff_s(epoch.tai_jd(), JulianDate::new(a1, a2));
        let tt = jd_diff_s(epoch.tt_jd(), JulianDate::new(t1, t2));
        assert!(tai.abs() < 2e-9, "{utc}: TAI off by {tai} s");
        assert!(tt.abs() < 2e-9, "{utc}: TT off by {tt} s");
        // And back, exactly, leap seconds included.
        assert_eq!(epoch.to_utc(), Ok(utc), "{utc}");
        // From the JDs ERFA gave.
        for back in [
            Epoch::from_tai_jd(JulianDate::new(a1, a2)),
            Epoch::from_tt_jd(JulianDate::new(t1, t2)),
        ] {
            let off = back.unwrap().since(epoch).unwrap().as_nanos();
            assert!(off.abs() <= 1, "{utc}: {off} ns from the JD");
        }
    }
}

#[test]
fn utc_quasi_julian_dates_match_erfa() {
    for (&(y, mo, d, h, mi, s, ns, ..), &(u1, u2)) in UTC_TAI_TT.iter().zip(UTC_JD) {
        let epoch = Epoch::from_utc(utc(y, mo, d, h, mi, s, ns)).unwrap();
        let ours = epoch.utc_jd().unwrap();
        let off_s = jd_diff_s(ours, JulianDate::new(u1, u2));
        assert!(off_s.abs() < 2e-9, "{y}-{mo}-{d} {h}:{mi}:{s}: {off_s} s");
        let back = Epoch::from_utc_jd(JulianDate::new(u1, u2)).unwrap();
        assert!(back.since(epoch).unwrap().as_nanos().abs() <= 1);
    }
}

#[test]
fn a_leap_second_reads_as_second_sixty() {
    let before = Epoch::from_utc(utc(2016, 12, 31, 23, 59, 59, 0)).unwrap();
    let second = Time::from_secs(1).unwrap();
    let mut t = before;
    let mut seen = Vec::new();
    for _ in 0..3 {
        let u = t.to_utc().unwrap();
        seen.push((u.date.day(), u.hour, u.minute, u.second));
        t = t.checked_add(second).unwrap();
    }
    assert_eq!(seen, [(31, 23, 59, 59), (31, 23, 59, 60), (1, 0, 0, 0)]);
    let leap = Epoch::from_utc(utc(2016, 12, 31, 23, 59, 60, 500_000_000)).unwrap();
    assert_eq!(leap.tai_minus_utc_s(), Ok(36));
    assert_eq!(
        leap.to_utc().unwrap().to_string(),
        "2016-12-31T23:59:60.500000000Z"
    );
    // The leap day is 86 401 s long.
    let midnight = |y, m, d| Epoch::from_utc(utc(y, m, d, 0, 0, 0, 0)).unwrap();
    assert_eq!(
        midnight(2017, 1, 1).secs_since(midnight(2016, 12, 31)),
        86_401.0
    );
    assert_eq!(
        midnight(2016, 12, 31).secs_since(midnight(2016, 12, 30)),
        86_400.0
    );
}

#[test]
fn invalid_utc_times_are_refused() {
    let bad = [
        utc(2016, 12, 30, 23, 59, 60, 0), // No leap second that day.
        utc(2016, 12, 31, 23, 58, 60, 0),
        utc(2016, 12, 31, 24, 0, 0, 0),
        utc(2016, 12, 31, 12, 60, 0, 0),
        utc(2016, 12, 31, 12, 0, 0, 1_000_000_000),
    ];
    for u in bad {
        assert_eq!(Epoch::from_utc(u), Err(TimeError::InvalidTime), "{u:?}");
    }
    assert_eq!(
        Epoch::from_utc(utc(1971, 12, 31, 23, 59, 59, 0)),
        Err(TimeError::BeforeUtc)
    );
    assert_eq!(
        Epoch::from_utc(utc(2027, 6, 28, 0, 0, 0, 0)),
        Err(TimeError::PastLeapSeconds)
    );
}

#[test]
fn utc_readback_is_refused_outside_the_table() {
    let first = Epoch::from_utc(utc(1972, 1, 1, 0, 0, 0, 0)).unwrap();
    let just_before = first.checked_add(Time::from_nanos(-1)).unwrap();
    assert_eq!(just_before.to_utc(), Err(TimeError::BeforeUtc));
    assert_eq!(just_before.utc_jd(), Err(TimeError::BeforeUtc));
    let last = Epoch::from_utc(utc(2027, 6, 27, 23, 59, 59, 999_999_999)).unwrap();
    assert!(last.to_utc().is_ok());
    let past = last.checked_add(Time::from_nanos(1)).unwrap();
    assert_eq!(past.to_utc(), Err(TimeError::PastLeapSeconds));
    assert_eq!(past.tai_minus_utc_s(), Err(TimeError::PastLeapSeconds));
    // TAI, TT and GPS need no table.
    assert_eq!(past.tai_jd().day, 2_400_000.5 + 61_584.0);
}

#[test]
fn scales_are_fixed_offsets_of_tai() {
    let epoch = Epoch::from_utc(utc(2024, 7, 15, 12, 30, 0, 0)).unwrap();
    let tai = epoch.tai_jd();
    assert!((jd_diff_s(epoch.tt_jd(), tai) - 32.184).abs() < 1e-9);
    assert!((jd_diff_s(epoch.gps_jd(), tai) + 19.0).abs() < 1e-9);
    assert!((jd_diff_s(epoch.utc_jd().unwrap(), tai) + 37.0).abs() < 1e-9);
    assert_eq!(
        epoch.tt_since_j2000().as_nanos() - epoch.tai_since_j2000().as_nanos(),
        32_184_000_000
    );
    for back in [
        Epoch::from_gps_jd(epoch.gps_jd()),
        Epoch::from_tt_jd(epoch.tt_jd()),
        Epoch::from_tai_jd(epoch.tai_jd()),
    ] {
        assert!(back.unwrap().since(epoch).unwrap().as_nanos().abs() <= 1);
    }
    assert_eq!(
        Epoch::from_tt_since_j2000(epoch.tt_since_j2000()),
        Some(epoch)
    );
    assert_eq!(
        Epoch::from_tai_since_j2000(epoch.tai_since_j2000()),
        Some(epoch)
    );
    assert_eq!(
        Epoch::from_gps_since_gps_epoch(epoch.gps_since_gps_epoch()),
        Some(epoch)
    );
}

#[test]
fn j2000_is_noon_tt() {
    let j2000 = Epoch::from_tt_jd(JulianDate::new(2_451_545.0, 0.0)).unwrap();
    assert_eq!(j2000.tt_since_j2000(), Time::ZERO);
    assert_eq!(j2000.tt_centuries_since_j2000(), 0.0);
    // 11:58:55.816 UTC, 32 leap seconds and 32.184 s before noon TT.
    assert_eq!(j2000.to_utc(), Ok(utc(2000, 1, 1, 11, 58, 55, 816_000_000)));
    assert_eq!(Epoch::TAI_J2000.tai_jd(), JulianDate::new(2_451_544.5, 0.5));
    let century = Epoch::from_tt_jd(JulianDate::new(2_451_545.0, 36_525.0)).unwrap();
    assert!((century.tt_centuries_since_j2000() - 1.0).abs() < 1e-15);
}

#[test]
fn julian_dates_resolve_nanoseconds_where_one_f64_cannot() {
    let epoch = Epoch::from_utc(utc(2026, 12, 8, 5, 57, 13, 123_456_789)).unwrap();
    let step = Time::from_nanos(1_000);
    let next = epoch.checked_add(step).unwrap();
    // One f64 JD rounds a microsecond away.
    assert_eq!(epoch.tt_jd().jd(), next.tt_jd().jd());
    // The two-part date keeps it.
    let seen = jd_diff_s(next.tt_jd(), epoch.tt_jd());
    assert!((seen - 1e-6).abs() < 1e-11, "{seen}");
}

#[test]
fn any_split_of_a_julian_date_gives_the_same_epoch() {
    let epoch = Epoch::from_tt_jd(JulianDate::new(2_460_370.5, 0.25)).unwrap();
    for jd in [
        JulianDate::new(2_460_370.75, 0.0),
        JulianDate::new(0.0, 2_460_370.75),
        JulianDate::new(2_400_000.5, 60_370.25),
        JulianDate::new(2_460_371.0, -0.25),
        JulianDate::new(2_460_370.0, 0.75),
    ] {
        assert_eq!(Epoch::from_tt_jd(jd), Ok(epoch), "{jd:?}");
    }
}

#[test]
fn far_or_non_finite_julian_dates_are_refused() {
    for jd in [
        JulianDate::new(f64::NAN, 0.0),
        JulianDate::new(2_451_545.0, f64::INFINITY),
        JulianDate::new(1e13, 0.0),
        JulianDate::new(2_451_545.0 + 120_000.0, 0.0),
        JulianDate::new(2_451_545.0 - 120_000.0, 0.0),
    ] {
        assert_eq!(Epoch::from_tai_jd(jd), Err(TimeError::OutOfRange), "{jd:?}");
        assert!(Epoch::from_utc_jd(jd).is_err(), "{jd:?}");
    }
    assert!(Epoch::from_tai_jd(JulianDate::new(2_451_545.0 + 90_000.0, 0.0)).is_ok());
}

#[test]
fn the_range_is_about_270_years_either_way() {
    let limit = Time::from_secs(8_500_000_000).unwrap();
    assert!(Epoch::from_tai_since_j2000(limit).is_some());
    let past = limit.checked_add(Time::from_nanos(1)).unwrap();
    assert_eq!(Epoch::from_tai_since_j2000(past), None);
    assert_eq!(Epoch::from_tai_since_j2000(Time::MIN), None);
    let far = Epoch::from_tai_since_j2000(limit).unwrap();
    assert_eq!(far.checked_add(Time::from_nanos(1)), None);
    // Readouts at the edge do not overflow.
    let _ = (
        far.tt_jd(),
        far.gps_jd(),
        far.gps_week(),
        far.tt_since_j2000(),
    );
    let near = Epoch::from_tai_since_j2000(Time::from_secs(-8_500_000_000).unwrap()).unwrap();
    assert_eq!(far.since(near), None);
    assert_eq!(far.secs_since(near), 17e9);
    assert_eq!(near.secs_since(far), -17e9);
    assert_eq!(near.to_utc(), Err(TimeError::BeforeUtc));
}

#[test]
fn gps_weeks_count_from_the_gps_epoch() {
    let gps_epoch = Epoch::from_utc(utc(1980, 1, 6, 0, 0, 0, 0)).unwrap();
    assert_eq!(gps_epoch.gps_since_gps_epoch(), Time::ZERO);
    assert_eq!(
        gps_epoch.gps_week(),
        GpsWeek {
            week: 0,
            seconds_of_week: Time::ZERO
        }
    );
    // The two rollovers of the 10-bit week, at UTC midnight less the
    // leap seconds since 1980: 13 in 1999, 18 in 2019.
    let rollover_1999 = Epoch::from_utc(utc(1999, 8, 21, 23, 59, 47, 0)).unwrap();
    assert_eq!(rollover_1999.gps_week().week, 1_024);
    assert_eq!(rollover_1999.gps_week().seconds_of_week, Time::ZERO);
    let rollover_2019 = Epoch::from_utc(utc(2019, 4, 6, 23, 59, 42, 0)).unwrap();
    assert_eq!(rollover_2019.gps_week().week, 2_048);
    // 2024-07-15 12:30 UTC, a Monday: week 2323.
    let gps = Epoch::from_utc(utc(2024, 7, 15, 12, 30, 0, 0))
        .unwrap()
        .gps_week();
    assert_eq!(gps.week, 2_323);
    assert_eq!(gps.weekday(), Weekday::Monday);
    assert_eq!(
        gps.time_of_day(),
        Time::from_secs(12 * 3_600 + 30 * 60 + 18).unwrap()
    );
    assert_eq!(
        gps.seconds_of_week,
        Time::from_secs(86_400 + 12 * 3_600 + 30 * 60 + 18).unwrap()
    );
    // GPS − UTC is TAI − UTC − 19 s.
    assert_eq!(
        Epoch::from_gps_week(gps)
            .unwrap()
            .tai_minus_utc_s()
            .unwrap()
            - 19,
        18
    );
}

#[test]
fn gps_weeks_round_trip_and_normalize() {
    let epoch = Epoch::from_utc(utc(2026, 12, 8, 5, 57, 13, 123_456_789)).unwrap();
    let gps = epoch.gps_week();
    assert_eq!(Epoch::from_gps_week(gps), Some(epoch));
    // Seconds past a week roll into the next.
    let spilled = GpsWeek {
        week: gps.week - 1,
        seconds_of_week: gps
            .seconds_of_week
            .checked_add(Time::from_secs(604_800).unwrap())
            .unwrap(),
    };
    assert_eq!(Epoch::from_gps_week(spilled), Some(epoch));
    assert_eq!(
        Epoch::from_gps_week(GpsWeek {
            week: i64::MAX,
            seconds_of_week: Time::ZERO
        }),
        None
    );
}

#[test]
fn truncated_weeks_resolve_to_the_nearest_full_week() {
    let sow = Time::from_secs(1_000).unwrap();
    let at = |y, m, d| Epoch::from_utc(utc(y, m, d, 0, 0, 0, 0)).unwrap();
    let cases = [
        // (broadcast week mod 1024, receiver's idea of now, full week)
        (0, at(2019, 4, 10), 2_048),
        (1_023, at(2019, 4, 10), 2_047), // Just before the rollover.
        (0, at(2019, 3, 1), 2_048),      // A clock a little behind.
        (300, at(2024, 7, 15), 2_348),
        (299, at(2024, 7, 15), 2_347),
        (1_000, at(2001, 1, 1), 1_000),
        (24, at(1999, 9, 1), 1_048),
    ];
    for (truncated, near, full) in cases {
        let resolved = GpsWeek::resolve(truncated, 1_024, sow, near).unwrap();
        assert_eq!(resolved.week, full, "{truncated} near {near:?}");
        assert_eq!(resolved.week.rem_euclid(1_024), truncated);
        assert_eq!(resolved.seconds_of_week, sow);
    }
    // CNAV's 13-bit week.
    let resolved = GpsWeek::resolve(2_323, 8_192, sow, at(2024, 7, 15)).unwrap();
    assert_eq!(resolved.week, 2_323);
    // A week number out of the broadcast range still reduces.
    let wide = GpsWeek::resolve(i64::MAX, 1_024, sow, at(2024, 7, 15)).unwrap();
    assert_eq!(wide.week.rem_euclid(1_024), i64::MAX.rem_euclid(1_024));
    assert_eq!(GpsWeek::resolve(5, 0, sow, at(2024, 7, 15)), None);
    assert_eq!(GpsWeek::resolve(5, -1_024, sow, at(2024, 7, 15)), None);
}

#[test]
fn tdb_is_within_35_microseconds_of_erfa() {
    let mut worst = 0.0_f64;
    for &(tt_s, dtdb) in DTDB {
        worst = worst.max((tdb_minus_tt_s(tt_s) - dtdb).abs());
    }
    assert!(worst < 35e-6, "worst {worst} s");
    // The C++ Vulcan's one term alone is off by up to its dropped 14 µs.
    let epoch = Epoch::from_utc(utc(2024, 7, 15, 12, 30, 0, 0)).unwrap();
    let offset = jd_diff_s(epoch.tdb_jd(), epoch.tt_jd());
    assert!((offset - tdb_minus_tt_s(epoch.tt_since_j2000().as_secs_f64())).abs() < 1e-9);
    assert!(offset.abs() < 1.7e-3);
}

#[test]
fn tdb_julian_dates_stay_split_at_midnight_near_a_tt_midnight() {
    // TT midnights half a year apart, so TDB − TT has both signs, and the
    // nanoseconds either side of them.
    for days in [0_i64, 182, 365, 9_000] {
        let midnight_s = 43_200 + days * 86_400;
        for nanos in [-1_i64, 0, 1] {
            let t = Time::from_nanos(midnight_s * 1_000_000_000 + nanos);
            let epoch = Epoch::from_tt_since_j2000(t).unwrap();
            let tdb = epoch.tdb_jd();
            assert!(
                (0.0..1.0).contains(&tdb.fraction),
                "{days} d {nanos} ns: fraction {}",
                tdb.fraction
            );
            assert_eq!(tdb.day.fract(), 0.5);
            let tt_s = epoch.tt_since_j2000().as_secs_f64();
            let offset = jd_diff_s(tdb, epoch.tt_jd());
            assert!(
                (offset - tdb_minus_tt_s(tt_s)).abs() < 1e-9,
                "{days} d {nanos} ns"
            );
        }
    }
}

#[test]
fn elapsed_time_is_exact_before_conversion() {
    let start = Epoch::from_utc(utc(2024, 7, 15, 12, 30, 0, 0)).unwrap();
    let tick = Time::from_millis(1).unwrap();
    let mut t = start;
    for _ in 0..86_400_000 / 1_000 {
        t = t.checked_add(tick.checked_mul(1_000).unwrap()).unwrap();
    }
    assert_eq!(t.since(start).unwrap(), Time::from_secs(86_400).unwrap());
    assert_eq!(t.secs_since(start), 86_400.0);
    assert_eq!(start.secs_since(t), -86_400.0);
    assert_eq!(t.to_utc(), Ok(utc(2024, 7, 16, 12, 30, 0, 0)));
}

#[test]
fn generic_time_models_trace_and_differentiate() {
    let m = model!(|x| vec![tdb_minus_tt_s(x[0]) * 1e3, julian_centuries(x[0]),]);
    let points: [&[f64]; 3] = [&[0.0], &[7.7e8], &[-1.5e9]];
    assert_differentiable(&m, &points, &Options::default());
}
