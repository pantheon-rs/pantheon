//! Smooth surrogates: ports of Metis `tests/math/test_surrogate.cpp` and
//! `test_surrogate_diff.cpp`, plus convergence to the hard functions,
//! continuity of derivatives across the former softplus threshold,
//! overflow-free evaluation at large inputs and parameter validation.

#![allow(clippy::float_cmp)] // Exact values at exactly representable points are the property under test.

use mercury::surrogate::{
    SigmoidType, blend, ks_max, sigmoid, smooth_abs, smooth_clamp, smooth_max, smooth_min, softmax,
    softmin, softplus, swish,
};
use mercury::testing::{Options, assert_differentiable, assert_dual_mode};
use mercury::{Error, Function, Sym, model};

const LN_2: f64 = std::f64::consts::LN_2;

fn close(a: f64, b: f64, tol: f64) {
    assert!((a - b).abs() <= tol, "{a} vs {b} (tol {tol})");
}

/// Value, first and second derivative of a scalar function of one variable,
/// from the traced graph's Jacobian and Hessian.
fn derivatives(f: impl Fn(Sym) -> Sym, x: f64) -> [f64; 3] {
    let g = Function::trace("f", &[("x", 1)], &["y"], |x| vec![vec![f(x[0][0])]]).unwrap();
    let value = g.eval(&[&[x]]).unwrap()[0][0];
    let d1 = g.jacobian(0, 0).unwrap().eval(&[&[x]]).unwrap()[0][0];
    let d2 = g.hessian(0, 0).unwrap().eval(&[&[x]]).unwrap()[0][0];
    [value, d1, d2]
}

/// Gradient of a scalar function of `n` variables from the traced graph.
fn gradient(f: impl Fn(&[Sym]) -> Sym, x: &[f64]) -> Vec<f64> {
    let g = Function::trace("f", &[("x", x.len())], &["y"], |v| vec![vec![f(&v[0])]]).unwrap();
    g.jacobian(0, 0).unwrap().eval(&[x]).unwrap()[0]
        .as_slice()
        .to_vec()
}

fn logistic(z: f64) -> f64 {
    1.0 / (1.0 + (-z).exp())
}

// --- Values (test_surrogate.cpp) ---

#[test]
fn softmax_and_softmin_approach_the_extremes() {
    let v = [1.0, 2.0, 3.0];
    close(softmax(&v, 0.01).unwrap(), 3.0, 1e-2);
    close(softmin(&v, 0.01).unwrap(), 1.0, 1e-2);
    let exact = 3.0 + ((-2.0_f64).exp() + (-1.0_f64).exp()).ln_1p();
    close(softmax(&v, 1.0).unwrap(), exact, 1e-14);
    close(softmin(&v, 1.0).unwrap(), 4.0 - exact, 1e-14);
    // Never below the true maximum, and at most softness * ln(n) above it.
    for s in [1e-3, 0.1, 1.0, 10.0] {
        let m = softmax(&v, s).unwrap();
        assert!(m >= 3.0 && m <= 3.0f64.mul_add(1.0, s * 3.0_f64.ln()) + 1e-12);
    }
}

#[test]
fn softplus_matches_metis_values() {
    assert_eq!(softplus(0.0, 1.0).unwrap(), LN_2);
    close(softplus(-100.0, 1.0).unwrap(), 0.0, 1e-40);
    assert_eq!(softplus(1000.0, 1.0).unwrap(), 1000.0);
    close(softplus(0.0, 4.0).unwrap(), LN_2 / 4.0, 1e-16);
    close(
        softplus(2.0, 0.5).unwrap(),
        2.0 * 1.0_f64.exp().ln_1p(),
        1e-14,
    );
}

#[test]
fn surrogates_stay_finite_at_extreme_inputs() {
    for x in [-1e300, -1e10, -800.0, 800.0, 1e10, 1e300] {
        let sp = softplus(x, 1.0).unwrap();
        assert_eq!(sp, x.max(0.0), "softplus({x})");
        assert_eq!(smooth_abs(x, 10.0).unwrap(), x.abs(), "smooth_abs({x})");
        assert_eq!(swish(x, 1.0).unwrap(), x.max(0.0), "swish({x})");
        close(
            sigmoid(x, SigmoidType::Polynomial, -1.0, 1.0),
            x.signum(),
            1e-6,
        );
    }
    // Large operands, parameters and ranges stay exact rather than
    // overflowing or cancelling.
    assert_eq!(softplus(2.0, 1e308).unwrap(), 2.0);
    assert_eq!(smooth_abs(1e308, 1.0).unwrap(), 1e308);
    assert_eq!(smooth_abs(-1e308, 1.0).unwrap(), 1e308);
    assert_eq!(smooth_max(1e308, -1e308, 1.0).unwrap(), 1e308);
    assert_eq!(smooth_min(-1e308, 1e308, 1.0).unwrap(), -1e308);
    assert_eq!(smooth_min(1e20, 1.0, 1.0).unwrap(), 1.0);
    assert_eq!(smooth_max(1.0, 1e20, 1.0).unwrap(), 1e20);
    assert_eq!(smooth_clamp(1e20, 0.0, 1.0, 1.0).unwrap(), 1.0);
    // The lower side saturates to smooth_min(0, 1).
    assert_eq!(
        smooth_clamp(-1e20, 0.0, 1.0, 1.0).unwrap(),
        -(-1.0_f64).exp().ln_1p()
    );
    assert_eq!(ks_max(&[1.0], 1e-310).unwrap(), 1.0);
    // Hardness near the top of the range keeps the value at 0 and the
    // traced derivatives finite.
    assert_eq!(smooth_abs(0.0, 1e308).unwrap(), LN_2 / 1e308);
    assert_eq!(smooth_abs(-3.0, 1e308).unwrap(), 3.0);
    let [v, _, _] = derivatives(|x| smooth_abs(x, 1e308).unwrap(), 0.0);
    assert_eq!(v, LN_2 / 1e308);
    // Derivatives pass through `2 h`, so check them one step lower.
    let [v, d1, _] = derivatives(|x| smooth_abs(x, 1e300).unwrap(), 0.0);
    assert_eq!((v, d1), (LN_2 / 1e300, 0.0));
    let [_, d1, _] = derivatives(|x| smooth_abs(x, 1e300).unwrap(), 1e-3);
    assert_eq!(d1, 1.0);
    assert_eq!(softmax(&[1.0], 1e-310).unwrap(), 1.0);
    assert_eq!(sigmoid(0.0, SigmoidType::Tanh, -1e308, 1e308), 0.0);
    assert_eq!(sigmoid(1e300, SigmoidType::Tanh, -1e308, 1e308), 1e308);
    assert_eq!(softmax(&[1e300, -1e300], 1.0).unwrap(), 1e300);
    assert_eq!(ks_max(&[800.0, 0.0], 10.0).unwrap(), 800.0);
    for x in [-800.0, 800.0] {
        let [v, d1, d2] = derivatives(|x| softplus(x, 1.0).unwrap(), x);
        assert!(v.is_finite() && d1.is_finite() && d2.is_finite(), "at {x}");
        let [v, d1, d2] = derivatives(|x| swish(x, 1.0).unwrap(), x);
        assert!(v.is_finite() && d1.is_finite() && d2.is_finite(), "at {x}");
    }
}

#[test]
fn smooth_abs_converges_and_is_flat_at_zero() {
    for x in [-3.0, -0.5, 0.25, 2.0] {
        close(smooth_abs(x, 80.0).unwrap(), f64::abs(x), 1e-12);
    }
    close(smooth_abs(0.0, 80.0).unwrap(), LN_2 / 80.0, 1e-16);
    let [v, d1, d2] = derivatives(|x| smooth_abs(x, 20.0).unwrap(), 0.0);
    close(v, LN_2 / 20.0, 1e-16);
    assert_eq!(d1, 0.0);
    close(d2, 20.0, 1e-12);
    // Exactly even.
    for x in [0.3, 0.01, 2.0, 1e-9] {
        assert_eq!(smooth_abs(-x, 7.0).unwrap(), smooth_abs(x, 7.0).unwrap());
    }
}

#[test]
fn smooth_max_and_min_converge_and_split_ties() {
    close(smooth_max(1.0, 3.0, 100.0).unwrap(), 3.0, 1e-12);
    close(smooth_max(3.0, 1.0, 100.0).unwrap(), 3.0, 1e-12);
    close(smooth_min(1.0, 3.0, 100.0).unwrap(), 1.0, 1e-12);
    close(smooth_min(3.0, 1.0, 100.0).unwrap(), 1.0, 1e-12);
    // max + min = a + b exactly in exact arithmetic.
    let (a, b) = (0.3, 0.35);
    close(
        smooth_max(a, b, 15.0).unwrap() + smooth_min(a, b, 15.0).unwrap(),
        a + b,
        1e-15,
    );
    let g = gradient(|v| smooth_max(v[0], v[1], 15.0).unwrap(), &[2.0, 2.0]);
    close(g[0], 0.5, 1e-14);
    close(g[1], 0.5, 1e-14);
    let g = gradient(|v| smooth_min(v[0], v[1], 15.0).unwrap(), &[2.0, 2.0]);
    close(g[0], 0.5, 1e-14);
    close(g[1], 0.5, 1e-14);
}

#[test]
fn smooth_clamp_converges_and_keeps_slope_inside_unit_interval() {
    for (x, want) in [(-5.0, 0.0), (0.5, 0.5), (5.0, 1.0)] {
        close(smooth_clamp(x, 0.0, 1.0, 200.0).unwrap(), want, 1e-10);
    }
    for x in [0.0, 1.0] {
        let [_, d1, _] = derivatives(
            |x| smooth_clamp(x, Sym::from(0.0), Sym::from(1.0), 20.0).unwrap(),
            x,
        );
        assert!(d1 > 0.0 && d1 < 1.0, "slope {d1} at {x}");
    }
}

#[test]
fn ks_max_converges_and_averages_ties() {
    close(ks_max(&[1.0, 2.0, 3.0], 120.0).unwrap(), 3.0, 1e-10);
    // ln(n)/rho above the maximum for n equal values.
    close(
        ks_max(&[0.0, 0.0, 0.0], 9.0).unwrap(),
        3.0_f64.ln() / 9.0,
        1e-15,
    );
    let g = gradient(|v| ks_max(v, 9.0).unwrap(), &[0.0, 0.0, 0.0]);
    for gi in g {
        close(gi, 1.0 / 3.0, 1e-14);
    }
    // The KS gradient is a probability vector.
    let g = gradient(|v| ks_max(v, 4.0).unwrap(), &[0.1, -0.7, 0.4]);
    close(g.iter().sum(), 1.0, 1e-14);
    assert!(g.iter().all(|&gi| gi > 0.0));
}

#[test]
fn sigmoids_match_their_definitions() {
    let x = 0.7;
    // Atlas's libm tanh and the platform's may differ in the last bits.
    close(sigmoid(x, SigmoidType::Tanh, -1.0, 1.0), x.tanh(), 4e-16);
    close(
        sigmoid(x, SigmoidType::Logistic, 0.0, 1.0),
        logistic(x),
        1e-15,
    );
    close(
        sigmoid(x, SigmoidType::Arctan, -1.0, 1.0),
        (std::f64::consts::FRAC_PI_2 * x).atan() * std::f64::consts::FRAC_2_PI,
        1e-15,
    );
    close(
        sigmoid(x, SigmoidType::Polynomial, -1.0, 1.0),
        x / (1.0 + x * x).sqrt(),
        1e-15,
    );
    for kind in [
        SigmoidType::Tanh,
        SigmoidType::Logistic,
        SigmoidType::Arctan,
        SigmoidType::Polynomial,
    ] {
        assert_eq!(sigmoid(0.0, kind, 2.0, 6.0), 4.0, "{kind:?}");
        close(sigmoid(1e9, kind, 2.0, 6.0), 6.0, 1e-8);
        close(sigmoid(-1e9, kind, 2.0, 6.0), 2.0, 1e-8);
    }
    assert_eq!(SigmoidType::default(), SigmoidType::Tanh);
}

#[test]
fn swish_and_blend_match_metis_values() {
    assert_eq!(swish(0.0, 1.0).unwrap(), 0.0);
    close(swish(2.0, 1.0).unwrap(), 2.0 * logistic(2.0), 1e-15);
    close(swish(-1.5, 3.0).unwrap(), -1.5 * logistic(-4.5), 1e-15);
    assert_eq!(blend(0.0, 10.0, 0.0), 5.0);
    close(blend(50.0, 10.0, 0.0), 10.0, 1e-12);
    close(blend(-50.0, 10.0, 0.0), 0.0, 1e-12);
}

// --- Smoothness (test_surrogate_diff.cpp) ---

#[test]
fn softplus_derivatives_are_continuous_across_the_old_threshold() {
    // Metis switched to the identity at beta * x > 2 (x = 2/3 for beta = 3),
    // which made the second derivative jump. The exact derivatives are
    // sigma(beta x) and beta sigma (1 - sigma).
    let beta = 3.0;
    let mut xs = vec![-2.0, -1e-9, 0.0, 1e-9, 0.5, 2.0 / 3.0, 1.0, 5.0];
    xs.extend([-1e-12, 1e-12].map(|e| 2.0 / 3.0 + e));
    for x in xs {
        let [v, d1, d2] = derivatives(|x| softplus(x, beta).unwrap(), x);
        let s = logistic(beta * x);
        close(v, softplus(x, beta).unwrap(), 0.0);
        close(d1, s, 1e-12);
        close(d2, beta * s * (1.0 - s), 1e-12);
        // Finite differences of the native value agree.
        let h = 1e-5;
        let fd = (softplus(x + h, beta).unwrap() - softplus(x - h, beta).unwrap()) / (2.0 * h);
        close(fd, s, 1e-9);
        let fd2 = (softplus(x + h, beta).unwrap() - 2.0 * softplus(x, beta).unwrap()
            + softplus(x - h, beta).unwrap())
            / (h * h);
        close(fd2, beta * s * (1.0 - s), 1e-4);
    }
}

#[test]
fn surrogates_are_dual_mode_and_differentiable() {
    let options = Options::default();
    let points: [&[f64]; 6] = [
        &[0.0, 0.0, 0.0],
        &[0.3, -0.2, 1.1],
        &[-1.4, 2.5, 0.7],
        &[2.0 / 3.0, 0.1, -0.4],
        &[5.0, 5.0, -5.0],
        &[-0.01, 0.02, 0.0],
    ];
    let m = model!(|x| vec![
        mercury::surrogate::softplus(x[0], 3.0).unwrap(),
        mercury::surrogate::softmax(x, 0.5).unwrap(),
        mercury::surrogate::softmin(x, 0.5).unwrap(),
        mercury::surrogate::ks_max(x, 4.0).unwrap(),
        mercury::surrogate::smooth_abs(x[0], 5.0).unwrap(),
        mercury::surrogate::smooth_max(x[0], x[1], 5.0).unwrap(),
        mercury::surrogate::smooth_min(x[0], x[1], 5.0).unwrap(),
        mercury::surrogate::smooth_clamp(x[0], x[1], x[1] + T::from(1.0), 5.0).unwrap(),
        mercury::surrogate::swish(x[2], 1.5).unwrap(),
        mercury::surrogate::blend(x[0], x[1], x[2]),
    ]);
    assert_dual_mode(&m, &points, &options);
    assert_differentiable(&m, &points, &options);
    for kind in [
        SigmoidType::Tanh,
        SigmoidType::Logistic,
        SigmoidType::Arctan,
        SigmoidType::Polynomial,
    ] {
        struct Sig(SigmoidType);
        impl mercury::testing::Model for Sig {
            fn eval<T: mercury::Scalar>(&self, x: &[T]) -> Vec<T> {
                vec![sigmoid(x[0], self.0, -2.0, 3.0)]
            }
        }
        assert_dual_mode(&Sig(kind), &points, &options);
        assert_differentiable(&Sig(kind), &points, &options);
    }
}

// --- Validation ---

#[test]
fn invalid_parameters_are_errors() {
    let invalid = |r: mercury::Result<f64>| assert!(matches!(r, Err(Error::Invalid(_))), "{r:?}");
    for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        invalid(softplus(1.0, bad));
        invalid(softmax(&[1.0], bad));
        invalid(softmin(&[1.0], bad));
        invalid(ks_max(&[1.0], bad));
        invalid(smooth_abs(1.0, bad));
        invalid(smooth_max(1.0, 2.0, bad));
        invalid(smooth_min(1.0, 2.0, bad));
        invalid(smooth_clamp(1.0, 0.0, 2.0, bad));
        invalid(swish(1.0, bad));
    }
    invalid(softmax::<f64>(&[], 1.0));
    invalid(softmin::<f64>(&[], 1.0));
    invalid(ks_max::<f64>(&[], 1.0));
}
