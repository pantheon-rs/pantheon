//! Integer-nanosecond `Time`: constructors and their overflow, rounding
//! from `f64`, floor semantics for negative spans, checked arithmetic at
//! its edges, and the float views.

#![allow(clippy::float_cmp)] // Exact conversions are compared exactly.

use atlas::time::{NANOS_PER_SECOND, Time};

#[test]
fn constructors_scale_to_nanoseconds() {
    assert_eq!(Time::from_nanos(7).as_nanos(), 7);
    assert_eq!(Time::from_micros(7).map(Time::as_nanos), Some(7_000));
    assert_eq!(Time::from_millis(7).map(Time::as_nanos), Some(7_000_000));
    assert_eq!(
        Time::from_secs(-7).map(Time::as_nanos),
        Some(-7 * NANOS_PER_SECOND)
    );
    assert_eq!(
        Time::from_secs_nanos(2, -1).map(Time::as_nanos),
        Some(2 * NANOS_PER_SECOND - 1)
    );
    assert_eq!(
        Time::from_secs_nanos(1, 1_500_000_000).map(Time::as_nanos),
        Some(2_500_000_000)
    );
    assert_eq!(Time::default(), Time::ZERO);
}

#[test]
fn constructors_refuse_what_does_not_fit() {
    // i64 nanoseconds reach about ±292 years.
    let max_secs = i64::MAX / NANOS_PER_SECOND;
    assert!(Time::from_secs(max_secs).is_some());
    assert_eq!(Time::from_secs(max_secs + 1), None);
    assert_eq!(Time::from_secs(-max_secs - 1), None);
    assert_eq!(Time::from_millis(i64::MAX), None);
    assert_eq!(Time::from_micros(i64::MIN), None);
    assert_eq!(Time::from_secs_nanos(max_secs, NANOS_PER_SECOND), None);
    assert_eq!(Time::from_secs_nanos(i64::MAX, 0), None);
}

#[test]
fn from_secs_f64_rounds_to_the_nearest_nanosecond() {
    let cases = [
        (0.0, 0),
        (1.5, 1_500_000_000),
        (1e-9, 1),
        (0.4e-9, 0),
        (0.6e-9, 1),
        (-0.6e-9, -1),
        (-0.4e-9, 0),
        (-1.25, -1_250_000_000),
        (0.999_999_999_9, 1_000_000_000),
        (-0.999_999_999_9, -1_000_000_000),
    ];
    for (secs, nanos) in cases {
        assert_eq!(
            Time::from_secs_f64(secs).map(Time::as_nanos),
            Some(nanos),
            "{secs}"
        );
    }
}

#[test]
fn from_secs_f64_keeps_nanoseconds_at_large_values() {
    // Dyadic fractions are exact in f64, so the nanoseconds must come
    // back exactly however large the whole part is.
    let cases = [
        (31_557_600.125, 31_557_600, 125_000_000),
        (-31_557_600.375, -31_557_601, 625_000_000),
        (4_000_000_000.5, 4_000_000_000, 500_000_000),
    ];
    for (secs, whole, sub) in cases {
        let got = Time::from_secs_f64(secs).unwrap();
        assert_eq!(
            (got.whole_secs(), got.subsec_nanos()),
            (whole, sub),
            "{secs}"
        );
    }
    // Whole seconds near the limit convert exactly.
    assert_eq!(
        Time::from_secs_f64(9.2e9).map(Time::as_nanos),
        Some(9_200_000_000 * NANOS_PER_SECOND)
    );
    assert_eq!(
        Time::from_secs_f64(-9.2e9).map(Time::as_nanos),
        Some(-9_200_000_000 * NANOS_PER_SECOND)
    );
}

#[test]
fn from_secs_f64_refuses_non_finite_and_out_of_range() {
    for secs in [
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        9.3e9 + 1e6,
        -1e300,
    ] {
        assert_eq!(Time::from_secs_f64(secs), None, "{secs}");
    }
    // Inside the guard but past i64 nanoseconds.
    assert_eq!(Time::from_secs_f64(9.25e9), None);
}

#[test]
fn whole_and_subsecond_parts_floor_toward_negative_infinity() {
    let cases = [
        (0, 0, 0),
        (1, 0, 1),
        (1_500_000_000, 1, 500_000_000),
        (-1, -1, 999_999_999),
        (-1_000_000_000, -1, 0),
        (-1_500_000_000, -2, 500_000_000),
    ];
    for (nanos, secs, sub) in cases {
        let t = Time::from_nanos(nanos);
        assert_eq!((t.whole_secs(), t.subsec_nanos()), (secs, sub), "{nanos}");
        assert_eq!(t.whole_secs() * NANOS_PER_SECOND + t.subsec_nanos(), nanos);
    }
    for t in [Time::MIN, Time::MAX] {
        let (secs, sub) = (i128::from(t.whole_secs()), i128::from(t.subsec_nanos()));
        assert_eq!(
            secs * i128::from(NANOS_PER_SECOND) + sub,
            i128::from(t.as_nanos())
        );
        assert!((0..i128::from(NANOS_PER_SECOND)).contains(&sub));
    }
}

#[test]
fn checked_add_and_sub_stop_at_the_ends() {
    let one = Time::from_nanos(1);
    assert_eq!(Time::MAX.checked_add(one), None);
    assert_eq!(Time::MIN.checked_sub(one), None);
    assert_eq!(
        Time::MAX.checked_sub(one),
        Some(Time::from_nanos(i64::MAX - 1))
    );
    assert_eq!(Time::ZERO.checked_sub(Time::MIN), None);
    assert_eq!(one.checked_add(one), Some(Time::from_nanos(2)));
}

#[test]
fn checked_mul_counts_steps() {
    let step = Time::from_millis(1).unwrap();
    assert_eq!(step.checked_mul(1_000), Time::from_secs(1));
    assert_eq!(step.checked_mul(-3), Time::from_millis(-3));
    assert_eq!(Time::MIN.checked_mul(-1), None);
    assert_eq!(Time::from_secs(1).unwrap().checked_mul(i64::MAX), None);
}

#[test]
fn euclidean_division_splits_into_steps_and_remainder() {
    let step = Time::from_millis(10).unwrap();
    let cases = [
        (25, 2, 5),
        (-25, -3, 5),
        (30, 3, 0),
        (-30, -3, 0),
        (0, 0, 0),
    ];
    for (ms, count, rem_ms) in cases {
        let t = Time::from_millis(ms).unwrap();
        assert_eq!(t.checked_div_euclid(step), Some(count), "{ms}");
        assert_eq!(
            t.checked_rem_euclid(step),
            Time::from_millis(rem_ms),
            "{ms}"
        );
        let rebuilt = step
            .checked_mul(count)
            .unwrap()
            .checked_add(Time::from_millis(rem_ms).unwrap());
        assert_eq!(rebuilt, Some(t));
    }
    // A negative step still leaves a remainder in 0..|step|.
    let back = Time::from_millis(-10).unwrap();
    assert_eq!(
        Time::from_millis(25).unwrap().checked_rem_euclid(back),
        Time::from_millis(5)
    );
    assert_eq!(
        Time::from_millis(25).unwrap().checked_div_euclid(back),
        Some(-2)
    );
}

#[test]
fn euclidean_division_refuses_zero_and_overflow() {
    let t = Time::from_secs(1).unwrap();
    assert_eq!(t.checked_div_euclid(Time::ZERO), None);
    assert_eq!(t.checked_rem_euclid(Time::ZERO), None);
    let minus_one = Time::from_nanos(-1);
    assert_eq!(Time::MIN.checked_div_euclid(minus_one), None);
    assert_eq!(Time::MIN.checked_rem_euclid(minus_one), None);
}

#[test]
fn float_views_round_once() {
    assert_eq!(Time::from_millis(1_500).unwrap().as_secs_f64(), 1.5);
    assert_eq!(Time::from_millis(-1_500).unwrap().as_secs_f64(), -1.5);
    assert_eq!(Time::ZERO.as_secs_f64(), 0.0);
    // A nanosecond a century out is still seen, to f64's resolution there.
    let century = Time::from_secs(3_155_760_000).unwrap();
    let later = century.checked_add(Time::from_nanos(1)).unwrap();
    assert!(later.as_secs_f64() >= century.as_secs_f64());
    // The difference is exact before converting.
    assert_eq!(later.secs_since(century), Some(1e-9));
    assert_eq!(century.secs_since(later), Some(-1e-9));
    assert_eq!(Time::MAX.secs_since(Time::MIN), None);
}

#[test]
fn float_round_trips_are_exact_to_the_nanosecond_within_a_day() {
    // f64 resolves ~15 ps at 86 400 s, so every nanosecond survives.
    let mut nanos: i64 = -86_400 * NANOS_PER_SECOND;
    while nanos <= 86_400 * NANOS_PER_SECOND {
        let t = Time::from_nanos(nanos);
        assert_eq!(Time::from_secs_f64(t.as_secs_f64()), Some(t), "{nanos}");
        nanos += 7_919_843_311; // a prime stride hits varied fractions
    }
}

#[test]
fn ordering_follows_the_count() {
    let mut times = [Time::MAX, Time::from_nanos(-1), Time::ZERO, Time::MIN];
    times.sort();
    assert_eq!(
        times,
        [Time::MIN, Time::from_nanos(-1), Time::ZERO, Time::MAX]
    );
}
