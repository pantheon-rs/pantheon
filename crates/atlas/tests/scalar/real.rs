//! `Real for f64`: the semantics every lane must share (CasADi's `sign`,
//! NaN-skipping `min`/`max`, C's `fmod`, `round` and `copysign`), libm's
//! accuracy against the platform's math library, and golden bit patterns
//! that the flight target must reproduce.

#![allow(clippy::float_cmp)] // Exact values are the property under test.

use atlas::Real;

// Every call names the trait (`Real::sin(x)`): `x.sin()` on a concrete
// `f64` would call the inherent std method instead.

#[test]
fn sign_follows_casadi() {
    assert_eq!(Real::sign(-3.0), -1.0);
    assert_eq!(Real::sign(2.5), 1.0);
    assert_eq!(Real::sign(f64::INFINITY), 1.0);
    // Zero and NaN return themselves, sign of zero included.
    assert!(Real::sign(0.0).is_sign_positive());
    assert!(Real::sign(-0.0).is_sign_negative());
    assert!(Real::sign(f64::NAN).is_nan());
}

#[test]
fn min_and_max_skip_nan() {
    assert_eq!(Real::min(1.0, 2.0), 1.0);
    assert_eq!(Real::max(1.0, 2.0), 2.0);
    assert_eq!(Real::min(f64::NAN, 2.0), 2.0);
    assert_eq!(Real::max(2.0, f64::NAN), 2.0);
    assert!(Real::max(f64::NAN, f64::NAN).is_nan());
}

#[test]
fn min_and_max_pick_a_signed_zero_in_either_order() {
    for (a, b) in [(0.0, -0.0), (-0.0, 0.0)] {
        assert_eq!(Real::min(a, b).to_bits(), (-0.0_f64).to_bits());
        assert_eq!(Real::max(a, b).to_bits(), 0.0_f64.to_bits());
    }
    for z in [0.0_f64, -0.0] {
        assert_eq!(Real::min(z, z).to_bits(), z.to_bits());
        assert_eq!(Real::max(z, z).to_bits(), z.to_bits());
    }
}

/// `%` through the `Real` bound.
fn rem<T: Real>(a: T, b: f64) -> T {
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
    assert_eq!(Real::round(2.5), 3.0, "half away from zero");
    assert_eq!(Real::round(-2.5), -3.0);
    assert_eq!(Real::trunc(-2.7), -2.0);
    assert_eq!(Real::floor(-2.2), -3.0);
    assert_eq!(Real::ceil(-2.7), -2.0);
    assert!(
        Real::round(-0.4).is_sign_negative(),
        "keeps the sign of zero"
    );
    assert_eq!(Real::copysign(3.0, -0.0), -3.0);
    assert_eq!(Real::copysign(-3.0, 0.0), 3.0);
}

#[test]
fn cbrt_is_the_real_cube_root() {
    assert_eq!(Real::cbrt(27.0), 3.0);
    assert_eq!(Real::cbrt(-8.0), -2.0);
    assert!(Real::cbrt(-0.0).is_sign_negative());
}

#[test]
fn integer_and_real_powers_agree() {
    for x in [0.5, 1.5, -2.0, 10.0] {
        for n in [-3, -1, 0, 1, 2, 5] {
            assert_eq!(Real::powi(x, n), Real::powf(x, f64::from(n)), "{x}^{n}");
        }
    }
    assert_eq!(Real::powi(0.0, 0), 1.0);
    assert_eq!(Real::square(3.0), 9.0);
}

#[test]
fn comparisons_return_one_or_zero() {
    assert_eq!(Real::less(1.0, 2.0), 1.0);
    assert_eq!(Real::less(2.0, 2.0), 0.0);
    assert_eq!(Real::less_eq(2.0, 2.0), 1.0);
    assert_eq!(Real::equal(2.0, 2.0), 1.0);
    assert_eq!(Real::equal(0.0, -0.0), 1.0);
    // NaN compares false every way.
    for f in [Real::less, Real::less_eq, Real::equal] {
        assert_eq!(f(f64::NAN, 1.0), 0.0);
        assert_eq!(f(1.0, f64::NAN), 0.0);
    }
}

#[test]
fn select_treats_any_nonzero_as_true() {
    for c in [1.0, -2.0, f64::INFINITY, f64::NAN] {
        assert_eq!(Real::select(c, 10.0, 20.0), 10.0, "condition {c}");
    }
    for c in [0.0, -0.0] {
        assert_eq!(Real::select(c, 10.0, 20.0), 20.0, "condition {c}");
    }
}

#[test]
fn constant_is_always_known_for_f64() {
    assert_eq!(Real::constant(1.25), Some(1.25));
    assert!(Real::constant(f64::NAN).is_some_and(f64::is_nan));
}

/// Every function next to the platform's, which is correctly rounded or
/// within an ulp or two on glibc. A wrong mapping (`ln` to `log10`, say)
/// shows up as a gross error.
#[test]
fn libm_agrees_with_the_platform() {
    type Pair = (&'static str, fn(f64) -> f64, fn(f64) -> f64);
    let unary: [Pair; 22] = [
        ("sin", Real::sin, f64::sin),
        ("cos", Real::cos, f64::cos),
        ("tan", Real::tan, f64::tan),
        ("asin", |x| Real::asin(x / 4.0), |x| (x / 4.0).asin()),
        ("acos", |x| Real::acos(x / 4.0), |x| (x / 4.0).acos()),
        ("atan", Real::atan, f64::atan),
        ("sinh", Real::sinh, f64::sinh),
        ("cosh", Real::cosh, f64::cosh),
        ("tanh", Real::tanh, f64::tanh),
        ("asinh", Real::asinh, f64::asinh),
        // Offset from 1, where acosh is ill-conditioned and libraries differ.
        (
            "acosh",
            |x| Real::acosh(x.abs() + 1.5),
            |x| (x.abs() + 1.5).acosh(),
        ),
        ("atanh", |x| Real::atanh(x / 4.0), |x| (x / 4.0).atanh()),
        ("exp", Real::exp, f64::exp),
        ("exp2", Real::exp2, f64::exp2),
        ("exp_m1", Real::exp_m1, f64::exp_m1),
        ("ln", |x| Real::ln(x.abs()), |x| x.abs().ln()),
        ("ln_1p", |x| Real::ln_1p(x.abs()), |x| x.abs().ln_1p()),
        ("log2", |x| Real::log2(x.abs()), |x| x.abs().log2()),
        ("log10", |x| Real::log10(x.abs()), |x| x.abs().log10()),
        ("sqrt", |x| Real::sqrt(x.abs()), |x| x.abs().sqrt()),
        ("cbrt", Real::cbrt, f64::cbrt),
        ("abs", Real::abs, f64::abs),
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
        assert!(close(Real::atan2(x, y), x.atan2(y)), "atan2({x}, {y})");
        assert!(close(Real::hypot(x, y), x.hypot(y)), "hypot({x}, {y})");
        assert!(
            close(Real::powf(x.abs(), y), x.abs().powf(y)),
            "powf({x}, {y})"
        );
    }
}

/// Golden bit patterns of libm on this host. The flight target runs the
/// same libm code, so these must hold bit for bit there too; a cross build
/// that runs this test on ARM checks it.
#[test]
fn golden_bits() {
    let golden: [(&str, f64, u64); 6] = [
        ("sin(0.5)", Real::sin(0.5), 0x3fde_aee8_744b_05f0),
        ("cos(0.5)", Real::cos(0.5), 0x3fec_1528_065b_7d50),
        ("exp(1.5)", Real::exp(1.5), 0x4011_ed3f_e64f_c541),
        ("ln(3)", Real::ln(3.0), 0x3ff1_93ea_7aad_030a),
        ("atan2(1, 3)", Real::atan2(1.0, 3.0), 0x3fd4_978f_a326_9ee1),
        ("tanh(0.7)", Real::tanh(0.7), 0x3fe3_56fb_17af_2e90),
    ];
    for (name, value, bits) in golden {
        assert_eq!(
            value.to_bits(),
            bits,
            "{name} = {value:e} ({:#018x})",
            value.to_bits()
        );
    }
}
