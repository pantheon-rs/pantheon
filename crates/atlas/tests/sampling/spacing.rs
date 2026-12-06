//! Point distributions on `f64`, ported from Metis
//! `tests/math/test_spacing.cpp`: known values, exact endpoints,
//! monotonicity and argument checks. Mercury's tests check the traced lane
//! and its derivatives.

#![allow(clippy::float_cmp)] // Exact endpoints are the property under test.

use atlas::spacing::{SpacingError, cosine_spacing, geomspace, linspace, logspace, sinspace};

type Fill = fn(f64, f64, &mut [f64]) -> Result<(), SpacingError>;

const ALL: [(&str, Fill); 6] = [
    ("linspace", linspace),
    ("cosine_spacing", cosine_spacing),
    ("sinspace", |a, b, out| sinspace(a, b, false, out)),
    ("sinspace reversed", |a, b, out| sinspace(a, b, true, out)),
    ("logspace", logspace),
    ("geomspace", geomspace),
];

fn assert_close(got: &[f64], want: &[f64]) {
    assert_eq!(got.len(), want.len());
    for (g, w) in got.iter().zip(want) {
        assert!(
            (g - w).abs() <= 1e-12 * w.abs().max(1.0),
            "{got:?} vs {want:?}"
        );
    }
}

#[test]
fn known_values() {
    let mut five = [0.0; 5];
    linspace(0.0, 10.0, &mut five).unwrap();
    assert_eq!(five, [0.0, 2.5, 5.0, 7.5, 10.0]);
    cosine_spacing(0.0, 10.0, &mut five).unwrap();
    let half = 5.0 * core::f64::consts::FRAC_1_SQRT_2;
    assert_close(&five, &[0.0, 5.0 - half, 5.0, 5.0 + half, 10.0]);

    let mut three = [0.0; 3];
    logspace(0.0, 2.0, &mut three).unwrap();
    assert_close(&three, &[1.0, 10.0, 100.0]);
    geomspace(1.0, 100.0, &mut three).unwrap();
    assert_close(&three, &[1.0, 10.0, 100.0]);
    let mut four = [0.0; 4];
    geomspace(-1.0, -1000.0, &mut four).unwrap();
    assert_close(&four, &[-1.0, -10.0, -100.0, -1000.0]);
}

#[test]
fn sinspace_is_dense_at_one_end_and_mirrors() {
    let (mut s, mut r) = ([0.0; 10], [0.0; 10]);
    sinspace(0.0, 1.0, false, &mut s).unwrap();
    sinspace(0.0, 1.0, true, &mut r).unwrap();
    assert!(s[1] - s[0] < s[9] - s[8], "dense at the start: {s:?}");
    assert!(r[1] - r[0] > r[9] - r[8], "dense at the end: {r:?}");
    for (a, b) in s.iter().zip(r.iter().rev()) {
        assert!((a - (1.0 - b)).abs() < 1e-15);
    }
}

#[test]
fn endpoints_are_exact_and_points_monotone() {
    for (start, end) in [(0.3_f64, 7.1_f64), (2.0, -1.0)] {
        for (name, fill) in ALL {
            let (start, end) = if name == "logspace" {
                (start, end)
            } else {
                (start.abs() + 0.1, end.abs() + 0.2)
            };
            let mut v = [0.0; 7];
            fill(start, end, &mut v).unwrap();
            let (first, last) = if name == "logspace" {
                (10.0_f64.powf(start), 10.0_f64.powf(end))
            } else {
                (start, end)
            };
            if name == "logspace" {
                assert_close(&[v[0], v[6]], &[first, last]);
            } else {
                assert_eq!((v[0], v[6]), (first, last), "{name}");
            }
            let rising = last > first;
            for pair in v.windows(2) {
                assert_eq!(pair[1] > pair[0], rising, "{name}: {v:?}");
            }
        }
    }
}

#[test]
fn two_points_are_the_endpoints() {
    for (name, fill) in ALL {
        let mut v = [0.0; 2];
        fill(1.0, 2.0, &mut v).unwrap();
        if name == "logspace" {
            assert_close(&v, &[10.0, 100.0]);
        } else {
            assert_eq!(v, [1.0, 2.0], "{name}");
        }
    }
}

#[test]
fn bad_arguments_are_errors() {
    for (name, fill) in ALL {
        for n in [0, 1] {
            let mut v = vec![0.0; n];
            assert_eq!(
                fill(1.0, 2.0, &mut v),
                Err(SpacingError::TooFewPoints { got: n }),
                "{name}"
            );
        }
    }
    let mut v = [0.0; 4];
    assert_eq!(
        logspace(0.0, f64::INFINITY, &mut v),
        Err(SpacingError::NonFiniteExponent)
    );
    assert_eq!(
        logspace(f64::NAN, 1.0, &mut v),
        Err(SpacingError::NonFiniteExponent)
    );
    for (a, b) in [
        (0.0, 1.0),
        (1.0, -1.0),
        (-2.0, 3.0),
        (1.0, f64::INFINITY),
        (f64::NAN, 1.0),
    ] {
        assert_eq!(
            geomspace(a, b, &mut v),
            Err(SpacingError::InvalidGeometricEndpoints),
            "{a}, {b}"
        );
    }
    assert_eq!(
        SpacingError::TooFewPoints { got: 1 }.to_string(),
        "n must be at least 2, got 1"
    );
    assert_eq!(
        SpacingError::NonFiniteExponent.to_string(),
        "exponents must be finite"
    );
    assert_eq!(
        SpacingError::InvalidGeometricEndpoints.to_string(),
        "endpoints must be finite, nonzero and of one sign"
    );
}

#[test]
fn endpoints_are_checked_before_the_slice() {
    let mut empty: [f64; 0] = [];
    assert_eq!(
        geomspace(0.0, 1.0, &mut empty),
        Err(SpacingError::InvalidGeometricEndpoints)
    );
    assert_eq!(
        logspace(f64::NAN, 1.0, &mut empty),
        Err(SpacingError::NonFiniteExponent)
    );
    for (name, fill) in ALL {
        assert_eq!(
            fill(1.0, 2.0, &mut empty),
            Err(SpacingError::TooFewPoints { got: 0 }),
            "{name}"
        );
    }
}

#[test]
fn finite_endpoints_never_overflow_an_interior_point() {
    // `end - start` and `end / start` overflow here; the points do not.
    let mut three = [0.0; 3];
    linspace(-1e308, 1e308, &mut three).unwrap();
    assert_eq!(three, [-1e308, 0.0, 1e308]);
    geomspace(1e-300, 1e300, &mut three).unwrap();
    assert!((three[1] - 1.0).abs() < 1e-12, "{three:?}");
    geomspace(-1e300, -1e-300, &mut three).unwrap();
    assert!((three[1] + 1.0).abs() < 1e-12, "{three:?}");
    for (name, fill) in ALL {
        if name == "logspace" {
            continue;
        }
        let (a, b) = if name == "geomspace" {
            (f64::MIN_POSITIVE, f64::MAX)
        } else {
            (f64::MIN, f64::MAX)
        };
        let mut v = [0.0; 9];
        fill(a, b, &mut v).unwrap();
        assert!(v.iter().all(|x| x.is_finite()), "{name}: {v:?}");
        assert!(v.windows(2).all(|w| w[0] <= w[1]), "{name}: {v:?}");
    }
}

#[test]
fn subnormal_intervals_keep_every_bit() {
    let u = f64::from_bits(1);
    for (name, fill) in ALL {
        if name == "logspace" || name == "geomspace" {
            continue;
        }
        let mut v = [0.0; 5];
        fill(u, u, &mut v).unwrap();
        assert_eq!(v, [u; 5], "{name}");
        fill(u, 9.0 * u, &mut v).unwrap();
        assert!(v.windows(2).all(|w| w[0] <= w[1]), "{name}: {v:?}");
        assert!(
            v.iter().all(|&x| (u..=9.0 * u).contains(&x)),
            "{name}: {v:?}"
        );
    }
    let mut v = [0.0; 5];
    linspace(u, 9.0 * u, &mut v).unwrap();
    assert_eq!(v, [u, 3.0 * u, 5.0 * u, 7.0 * u, 9.0 * u]);
}
