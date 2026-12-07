//! Definite integrals, after Metis `quad` tests: known integrals including
//! endpoint singularities on the native lane, the traced integral against
//! it, and Leibniz's rule for derivatives with respect to the limits.

#![allow(clippy::many_single_char_names, clippy::float_cmp)] // Names as in the math; an exact node.

use std::f64::consts::PI;

use mercury::quad::{QuadOptions, quad};
use mercury::{Error, Float, Function, OdeOptions};

fn integral(f: impl FnMut(f64) -> f64, a: f64, b: f64) -> f64 {
    let opts = QuadOptions {
        abstol: 1e-12,
        reltol: 1e-12,
        ..QuadOptions::default()
    };
    let r = quad(f, a, b, &opts).unwrap();
    assert!(r.error <= 1e-12_f64.max(1e-12 * r.value.abs()));
    r.value
}

fn close(got: f64, want: f64, tol: f64) {
    assert!((got - want).abs() <= tol, "{got} vs {want}");
}

#[test]
fn metis_cases() {
    let opts = QuadOptions::default();
    let value = |f: fn(f64) -> f64, a, b| quad(f, a, b, &opts).unwrap().value;
    close(value(|_| 2.0, 0.0, 3.0), 6.0, 1e-10);
    close(value(|x| x, 0.0, 2.0), 2.0, 1e-10);
    close(value(|x| x * x, 0.0, 1.0), 1.0 / 3.0, 1e-10);
    close(value(|x| x * x * x, 0.0, 2.0), 4.0, 1e-10);
    close(value(f64::sin, 0.0, PI), 2.0, 1e-10);
    close(value(f64::exp, 0.0, 1.0), 1f64.exp_m1(), 1e-10);
    // Metis allowed 1e-4 here; adaptivity reaches the requested tolerance.
    let erf3 = 1.772_414_696_519_043_6; // √π erf(3)
    close(value(|x| (-x * x).exp(), -3.0, 3.0), erf3, 1e-8);
    close(value(|x| x * x + 1.0, 2.0, 2.0), 0.0, 0.0);
    close(value(|x| x, 2.0, 0.0), -2.0, 1e-10);
}

#[test]
fn endpoint_singularities_converge() {
    // ∫₀¹ x^{-1/2} = 2, ∫₀¹ ln x = -1, ∫₀¹ x^{-1/2} ln x = -4.
    close(integral(|x| 1.0 / x.sqrt(), 0.0, 1.0), 2.0, 1e-10);
    close(integral(f64::ln, 0.0, 1.0), -1.0, 1e-11);
    close(integral(|x| x.ln() / x.sqrt(), 0.0, 1.0), -4.0, 1e-9);
    // Both ends: ∫₋₁¹ (1 - x²)^{-1/2} = π. Floats are coarse near ±1, so
    // the default tolerances are what this reaches.
    let arcsine = quad(
        |x| 1.0 / (1.0 - x * x).sqrt(),
        -1.0,
        1.0,
        &QuadOptions::default(),
    )
    .unwrap();
    close(arcsine.value, PI, 1e-5);
    assert!((arcsine.value - PI).abs() <= arcsine.error);
    // An oscillatory integrand: ∫₀^{20π} sin(x)² = 10π.
    close(
        integral(|x| x.sin().powi(2), 0.0, 20.0 * PI),
        10.0 * PI,
        1e-10,
    );
}

#[test]
fn failures_report_where() {
    let opts = QuadOptions::default();
    // 1/x is not integrable at 0.
    match quad(|x| 1.0 / x, 0.0, 1.0, &opts) {
        Err(Error::Integration { t, .. }) => assert!(t < 1e-3, "t = {t}"),
        other => panic!("{other:?}"),
    }
    // A NaN at 0.5 is found by the 15-point rule's centre node.
    match quad(|x| if x == 0.5 { f64::NAN } else { x }, 0.0, 1.0, &opts) {
        Err(Error::Integration { t, reason }) => {
            assert!((t - 0.5).abs() < 1e-15);
            assert!(reason.contains("NaN"), "{reason}");
        }
        other => panic!("{other:?}"),
    }
    let tight = QuadOptions {
        max_intervals: 3,
        ..opts
    };
    assert!(matches!(
        quad(|x| 1.0 / x.sqrt(), 0.0, 1.0, &tight),
        Err(Error::Integration { .. })
    ));
    for bad in [
        quad(|x| x, 0.0, f64::INFINITY, &opts),
        quad(
            |x| x,
            0.0,
            1.0,
            &QuadOptions {
                reltol: 0.0,
                ..opts
            },
        ),
        quad(
            |x| x,
            0.0,
            1.0,
            &QuadOptions {
                max_intervals: 0,
                ..opts
            },
        ),
        // An infinite abstol would accept the first estimate, however wrong.
        quad(
            |x| x,
            0.0,
            1.0,
            &QuadOptions {
                abstol: f64::INFINITY,
                ..opts
            },
        ),
    ] {
        assert!(matches!(bad, Err(Error::Invalid(_))));
    }
}

/// `g(x, p) = (exp(-p₀ x), p₁ sin x)`.
fn integrand() -> Function {
    Function::trace("g", &[("x", 1), ("p", 2)], &["g"], |a| {
        let (x, p) = (a[0][0], &a[1]);
        vec![vec![(-p[0] * x).exp(), p[1] * x.sin()]]
    })
    .unwrap()
}

#[test]
fn traced_integral_matches_quad_and_obeys_leibniz() {
    let g = integrand();
    let f = Function::definite_integral("area", &g, &OdeOptions::default()).unwrap();
    assert_eq!(f.input_names(), ["a", "b", "p"]);
    assert_eq!(f.output_names(), ["g"]);
    let (a, b, p) = ([0.3], [2.1], [0.7, 1.5]);
    let value = f.eval(&[&a, &b, &p]).unwrap().remove(0);
    let native = [
        integral(|x| (-p[0] * x).exp(), a[0], b[0]),
        integral(|x| p[1] * x.sin(), a[0], b[0]),
    ];
    for i in 0..2 {
        close(value[i], native[i], 1e-8);
    }

    // ∂/∂b = g(b), ∂/∂a = -g(a).
    let g_at = |x: f64| g.eval(&[&[x], &p]).unwrap().remove(0);
    let db = f
        .jacobian(0, 1)
        .unwrap()
        .eval(&[&a, &b, &p])
        .unwrap()
        .remove(0);
    let da = f
        .jacobian(0, 0)
        .unwrap()
        .eval(&[&a, &b, &p])
        .unwrap()
        .remove(0);
    for i in 0..2 {
        close(db[i], g_at(b[0])[i], 1e-7);
        close(da[i], -g_at(a[0])[i], 1e-7);
    }

    // ∂/∂p₀ of ∫ exp(-p₀ x) is ∫ -x exp(-p₀ x); ∂/∂p₁ of ∫ p₁ sin x is ∫ sin x.
    let dp = f
        .jacobian(0, 2)
        .unwrap()
        .eval(&[&a, &b, &p])
        .unwrap()
        .remove(0);
    close(
        dp[0],
        integral(|x| -x * (-p[0] * x).exp(), a[0], b[0]),
        1e-7,
    );
    close(dp[3], integral(f64::sin, a[0], b[0]), 1e-7);
    close(dp[1], 0.0, 1e-12);
    close(dp[2], 0.0, 1e-12);
}

#[test]
fn traced_integral_without_parameters_and_reversed_limits() {
    let square =
        Function::trace("sq", &[("x", 1)], &["y"], |a| vec![vec![a[0][0] * a[0][0]]]).unwrap();
    let f = Function::definite_integral("area", &square, &OdeOptions::default()).unwrap();
    assert_eq!(f.input_names(), ["a", "b"]);
    close(f.eval(&[&[0.0], &[1.0]]).unwrap()[0][0], 1.0 / 3.0, 1e-9);
    close(f.eval(&[&[2.0], &[0.0]]).unwrap()[0][0], -8.0 / 3.0, 1e-9);
    close(f.eval(&[&[1.5], &[1.5]]).unwrap()[0][0], 0.0, 1e-15);

    let two_in = Function::trace("bad", &[("x", 2)], &["y"], |a| vec![vec![a[0][0]]]).unwrap();
    assert!(matches!(
        Function::definite_integral("area", &two_in, &OdeOptions::default()),
        Err(Error::Invalid(_))
    ));
}
