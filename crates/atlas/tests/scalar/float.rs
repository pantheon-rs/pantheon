//! `Float for f64`: the semantics every lane must share (CasADi's `sign`,
//! NaN-skipping `min`/`max`, C's `fmod`, `round` and `copysign`) and libm's
//! accuracy against the platform's math library. The bits the flight
//! target must reproduce are in `tests/golden.rs`.

#![allow(clippy::float_cmp)] // Exact values are the property under test.

use atlas::Float;

// Every call names the trait (`Float::sin(x)`): `x.sin()` on a concrete
// `f64` would call the inherent std method instead.

#[test]
fn sign_follows_casadi() {
    assert_eq!(Float::sign(-3.0), -1.0);
    assert_eq!(Float::sign(2.5), 1.0);
    assert_eq!(Float::sign(f64::INFINITY), 1.0);
    // Zero and NaN return themselves, sign of zero included.
    assert!(Float::sign(0.0).is_sign_positive());
    assert!(Float::sign(-0.0).is_sign_negative());
    assert!(Float::sign(f64::NAN).is_nan());
}

#[test]
fn min_and_max_skip_nan() {
    assert_eq!(Float::min(1.0, 2.0), 1.0);
    assert_eq!(Float::max(1.0, 2.0), 2.0);
    assert_eq!(Float::min(f64::NAN, 2.0), 2.0);
    assert_eq!(Float::max(2.0, f64::NAN), 2.0);
    assert!(Float::max(f64::NAN, f64::NAN).is_nan());
}

#[test]
fn min_and_max_pick_a_signed_zero_in_either_order() {
    for (a, b) in [(0.0, -0.0), (-0.0, 0.0)] {
        assert_eq!(Float::min(a, b).to_bits(), (-0.0_f64).to_bits());
        assert_eq!(Float::max(a, b).to_bits(), 0.0_f64.to_bits());
    }
    for z in [0.0_f64, -0.0] {
        assert_eq!(Float::min(z, z).to_bits(), z.to_bits());
        assert_eq!(Float::max(z, z).to_bits(), z.to_bits());
    }
}

/// `%` through the `Float` bound.
fn rem<T: Float>(a: T, b: f64) -> T {
    a % b
}

#[test]
fn rem_is_fmod() {
    assert_eq!(rem(7.5, 2.0), 1.5);
    assert_eq!(rem(-7.5, 2.0), -1.5, "sign of the dividend");
    assert_eq!(rem(7.5, -2.0), 1.5);
    assert!(rem(1.0, 0.0).is_nan());
    assert!(rem(f64::INFINITY, 2.0).is_nan());
    assert_eq!(rem(3.0, f64::INFINITY), 3.0);
}

#[test]
fn rounding_matches_c() {
    assert_eq!(Float::round(2.5), 3.0, "half away from zero");
    assert_eq!(Float::round(-2.5), -3.0);
    assert_eq!(Float::trunc(-2.7), -2.0);
    assert_eq!(Float::floor(-2.2), -3.0);
    assert_eq!(Float::ceil(-2.7), -2.0);
    assert!(
        Float::round(-0.4).is_sign_negative(),
        "keeps the sign of zero"
    );
    assert_eq!(Float::copysign(3.0, -0.0), -3.0);
    assert_eq!(Float::copysign(-3.0, 0.0), 3.0);
}

#[test]
fn cbrt_is_the_real_cube_root() {
    assert_eq!(Float::cbrt(27.0), 3.0);
    assert_eq!(Float::cbrt(-8.0), -2.0);
    assert!(Float::cbrt(-0.0).is_sign_negative());
}

#[test]
fn integer_and_real_powers_agree() {
    for x in [0.5, 1.5, -2.0, 10.0] {
        for n in [-3, -1, 0, 1, 2, 5] {
            assert_eq!(Float::powi(x, n), Float::powf(x, f64::from(n)), "{x}^{n}");
        }
    }
    assert_eq!(Float::powi(0.0, 0), 1.0);
    assert_eq!(Float::square(3.0), 9.0);
}

#[test]
fn comparisons_return_one_or_zero() {
    assert_eq!(Float::less(1.0, 2.0), 1.0);
    assert_eq!(Float::less(2.0, 2.0), 0.0);
    assert_eq!(Float::less_eq(2.0, 2.0), 1.0);
    assert_eq!(Float::equal(2.0, 2.0), 1.0);
    assert_eq!(Float::equal(0.0, -0.0), 1.0);
    // NaN compares false every way.
    for f in [Float::less, Float::less_eq, Float::equal] {
        assert_eq!(f(f64::NAN, 1.0), 0.0);
        assert_eq!(f(1.0, f64::NAN), 0.0);
    }
}

#[test]
fn select_treats_any_nonzero_as_true() {
    for c in [1.0, -2.0, f64::INFINITY, f64::NAN] {
        assert_eq!(Float::select(c, 10.0, 20.0), 10.0, "condition {c}");
    }
    for c in [0.0, -0.0] {
        assert_eq!(Float::select(c, 10.0, 20.0), 20.0, "condition {c}");
    }
}

#[test]
fn constant_is_always_known_for_f64() {
    assert_eq!(Float::constant(1.25), Some(1.25));
    assert!(Float::constant(f64::NAN).is_some_and(f64::is_nan));
}

/// Every function next to the platform's, which is correctly rounded or
/// within an ulp or two on glibc. A wrong mapping (`ln` to `log10`, say)
/// shows up as a gross error.
#[test]
fn libm_agrees_with_the_platform() {
    type Pair = (&'static str, fn(f64) -> f64, fn(f64) -> f64);
    let unary: [Pair; 22] = [
        ("sin", Float::sin, f64::sin),
        ("cos", Float::cos, f64::cos),
        ("tan", Float::tan, f64::tan),
        ("asin", |x| Float::asin(x / 4.0), |x| (x / 4.0).asin()),
        ("acos", |x| Float::acos(x / 4.0), |x| (x / 4.0).acos()),
        ("atan", Float::atan, f64::atan),
        ("sinh", Float::sinh, f64::sinh),
        ("cosh", Float::cosh, f64::cosh),
        ("tanh", Float::tanh, f64::tanh),
        ("asinh", Float::asinh, f64::asinh),
        // Offset from 1, where acosh is ill-conditioned and libraries differ.
        (
            "acosh",
            |x| Float::acosh(x.abs() + 1.5),
            |x| (x.abs() + 1.5).acosh(),
        ),
        ("atanh", |x| Float::atanh(x / 4.0), |x| (x / 4.0).atanh()),
        ("exp", Float::exp, f64::exp),
        ("exp2", Float::exp2, f64::exp2),
        ("exp_m1", Float::exp_m1, f64::exp_m1),
        ("ln", |x| Float::ln(x.abs()), |x| x.abs().ln()),
        ("ln_1p", |x| Float::ln_1p(x.abs()), |x| x.abs().ln_1p()),
        ("log2", |x| Float::log2(x.abs()), |x| x.abs().log2()),
        ("log10", |x| Float::log10(x.abs()), |x| x.abs().log10()),
        ("sqrt", |x| Float::sqrt(x.abs()), |x| x.abs().sqrt()),
        ("cbrt", Float::cbrt, f64::cbrt),
        ("abs", Float::abs, f64::abs),
    ];
    let xs = [-3.7, -1.2, -0.3, 1e-9, 0.25, 0.9, 2.0, 3.3];
    for (name, ours, platform) in unary {
        for x in xs {
            let (a, b) = (ours(x), platform(x));
            assert!(
                (a - b).abs() <= 4.0 * f64::EPSILON * b.abs(),
                "{name}({x}): {a} vs {b}"
            );
        }
    }
    for (x, y) in [(1.0, 2.0), (-3.0, 0.5), (0.2, -0.7)] {
        let close = |a: f64, b: f64| (a - b).abs() <= 4.0 * f64::EPSILON * b.abs();
        assert!(close(Float::atan2(x, y), x.atan2(y)), "atan2({x}, {y})");
        assert!(close(Float::hypot(x, y), x.hypot(y)), "hypot({x}, {y})");
        assert!(
            close(Float::powf(x.abs(), y), x.abs().powf(y)),
            "powf({x}, {y})"
        );
    }
}
