//! Point distributions, ported from Metis `tests/math/test_spacing.cpp`.

#![allow(clippy::float_cmp)] // Exact endpoints are the property under test.

use mercury::testing::{Model, Options, assert_differentiable};
use mercury::{
    Error, Function, Result, Scalar, Sym, cosine_spacing, geomspace, linspace, logspace, sinspace,
};

type Spacing<T> = fn(T, T, usize) -> Result<Vec<T>>;

fn sinspace_reversed<T: Scalar>(a: T, b: T, n: usize) -> Result<Vec<T>> {
    sinspace(a, b, n, true)
}

fn all<T: Scalar>() -> [(&'static str, Spacing<T>); 6] {
    [
        ("linspace", linspace),
        ("cosine_spacing", cosine_spacing),
        ("sinspace", |a, b, n| sinspace(a, b, n, false)),
        ("sinspace reversed", sinspace_reversed),
        ("logspace", logspace),
        ("geomspace", geomspace),
    ]
}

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
    assert_close(
        &linspace(0.0, 10.0, 5).unwrap(),
        &[0.0, 2.5, 5.0, 7.5, 10.0],
    );
    let half = 5.0 * std::f64::consts::FRAC_1_SQRT_2;
    assert_close(
        &cosine_spacing(0.0, 10.0, 5).unwrap(),
        &[0.0, 5.0 - half, 5.0, 5.0 + half, 10.0],
    );
    assert_close(&logspace(0.0, 2.0, 3).unwrap(), &[1.0, 10.0, 100.0]);
    assert_close(&geomspace(1.0, 100.0, 3).unwrap(), &[1.0, 10.0, 100.0]);
    assert_close(
        &geomspace(-1.0, -1000.0, 4).unwrap(),
        &[-1.0, -10.0, -100.0, -1000.0],
    );

    let s = sinspace(0.0, 1.0, 10, false).unwrap();
    assert!(s[1] - s[0] < s[9] - s[8], "dense at the start: {s:?}");
    let r = sinspace(0.0, 1.0, 10, true).unwrap();
    assert!(r[1] - r[0] > r[9] - r[8], "dense at the end: {r:?}");
    // Reversing mirrors the distribution.
    for (a, b) in s.iter().zip(r.iter().rev()) {
        assert!((a - (1.0 - b)).abs() < 1e-15);
    }
}

#[test]
fn endpoints_are_exact_and_points_monotone() {
    for (start, end) in [(0.3_f64, 7.1_f64), (2.0, -1.0)] {
        for (name, space) in all::<f64>() {
            let (start, end) = if name == "logspace" {
                (start, end)
            } else {
                (start.abs() + 0.1, end.abs() + 0.2)
            };
            let v = space(start, end, 7).unwrap();
            let (first, last) = if name == "logspace" {
                (10f64.powf(start), 10f64.powf(end))
            } else {
                (start, end)
            };
            assert_eq!((v[0], v[6]), (first, last), "{name}");
            let rising = v[6] > v[0];
            assert!(
                v.windows(2).all(|w| (w[1] > w[0]) == rising),
                "{name}: {v:?}"
            );
        }
    }
}

#[test]
fn traced_endpoints_are_the_inputs() {
    for (name, _) in all::<f64>() {
        if name == "logspace" {
            continue;
        }
        let f = Function::trace("s", &[("a", 1), ("b", 1)], &["v"], |x| {
            let space = all::<Sym>().into_iter().find(|s| s.0 == name).unwrap().1;
            vec![space(x[0][0], x[1][0], 5).unwrap()]
        })
        .unwrap();
        let v = f.eval(&[&[1.7], &[3.9]]).unwrap()[0].clone().into_vec();
        assert_eq!((v[0], v[4]), (1.7, 3.9), "{name}");
    }
}

/// Endpoints known only at evaluation take the same paths as constants:
/// `end - start` overflows for the wide interval, the points do not, and a
/// subnormal interval keeps every bit.
#[test]
fn traced_wide_and_subnormal_intervals() {
    for (name, _) in all::<f64>() {
        if name == "logspace" || name == "geomspace" {
            continue;
        }
        let f = Function::trace("s", &[("a", 1), ("b", 1)], &["v"], |x| {
            let space = all::<Sym>().into_iter().find(|s| s.0 == name).unwrap().1;
            vec![space(x[0][0], x[1][0], 9).unwrap()]
        })
        .unwrap();
        let v = f.eval(&[&[-1e308], &[1e308]]).unwrap()[0]
            .clone()
            .into_vec();
        assert!(v.iter().all(|x| x.is_finite()), "{name}: {v:?}");
        assert!(v.windows(2).all(|w| w[0] <= w[1]), "{name}: {v:?}");
        if name == "linspace" {
            assert_eq!(v[4], 0.0);
        }
    }
    let f = Function::trace("g", &[("a", 1), ("b", 1)], &["v"], |x| {
        vec![geomspace(x[0][0], x[1][0], 3).unwrap()]
    })
    .unwrap();
    let v = f.eval(&[&[1e-300], &[1e300]]).unwrap()[0]
        .clone()
        .into_vec();
    assert!((v[1] - 1.0).abs() < 1e-12, "{v:?}");
    // Subnormal intervals keep every bit, traced as natively.
    let f = Function::trace("l", &[("a", 1), ("b", 1)], &["v"], |x| {
        vec![linspace(x[0][0], x[1][0], 5).unwrap()]
    })
    .unwrap();
    let u = f64::from_bits(1);
    let v = f.eval(&[&[u], &[u]]).unwrap()[0].clone().into_vec();
    assert_eq!(v, [u; 5]);
    let v = f.eval(&[&[u], &[9.0 * u]]).unwrap()[0].clone().into_vec();
    assert_eq!(v, [u, 3.0 * u, 5.0 * u, 7.0 * u, 9.0 * u]);
}

struct Spaced {
    which: usize,
    n: usize,
}

impl Model for Spaced {
    fn eval<T: Scalar>(&self, x: &[T]) -> Vec<T> {
        (all::<T>()[self.which].1)(x[0], x[1], self.n).unwrap()
    }
}

#[test]
fn native_and_traced_agree_with_exact_derivatives() {
    for which in 0..6 {
        for n in [2, 3, 8] {
            assert_differentiable(
                &Spaced { which, n },
                &[&[0.5, 2.0], &[1.5, 0.25], &[3.0, 1.0]],
                &Options::default(),
            );
        }
    }
}

const fn invalid<T>(r: &Result<T>) -> bool {
    matches!(r, Err(Error::Invalid(_)))
}

#[test]
fn rejects_too_few_points_and_invalid_ranges() {
    for (name, space) in all::<f64>() {
        assert!(invalid(&space(1.0, 2.0, 1)), "{name}");
        assert!(invalid(&space(1.0, 2.0, 0)), "{name}");
    }
    assert!(invalid(&logspace(0.0, f64::INFINITY, 4)));
    assert!(invalid(&logspace(f64::NAN, 1.0, 4)));
    assert!(invalid(&geomspace(0.0, 10.0, 4)));
    assert!(invalid(&geomspace(-1.0, 10.0, 4)));
    assert!(invalid(&geomspace(1.0, f64::INFINITY, 4)));
    // Endpoints are checked before the output is allocated, so a request
    // too large to allocate still reports them.
    assert!(invalid(&geomspace(0.0, 1.0, usize::MAX)));
    assert!(invalid(&logspace(f64::NAN, 1.0, usize::MAX)));
}

#[test]
fn rejects_invalid_constant_ranges_while_tracing() {
    Function::trace("g", &[("x", 1)], &["y"], |x| {
        let x = x[0][0];
        assert!(invalid(&geomspace(Sym::from(-1.0), Sym::from(10.0), 4)));
        assert!(invalid(&geomspace(Sym::from(0.0), x, 4)));
        assert!(invalid(&logspace(x, Sym::from(f64::INFINITY), 4)));
        // A symbolic endpoint cannot be checked and is accepted.
        vec![geomspace(Sym::from(1.0), x, 4).unwrap()]
    })
    .unwrap();
}
