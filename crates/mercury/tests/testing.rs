//! The test harness: it catches wrong derivatives and lane disagreements, and
//! passes on Metis's arithmetic differentiability tests
//! (`tests/math/test_arithmetic_diff.cpp`).

use mercury::testing::{
    Failure, Model, Options, assert_differentiable, assert_dual_mode, verify_differentiable,
    verify_dual_mode,
};
use mercury::{Error, Scalar, eq, if_else, model};

fn opts() -> Options {
    Options::default()
}

/// Equals `x²` at `x = 1` and `1 + 3(x - 1)` elsewhere. The two pieces meet
/// at 1, so values agree on both lanes, but CasADi differentiates the
/// selected piece (slope 2) while the function's actual slope there is 3.
struct WrongDerivative;

impl Model for WrongDerivative {
    fn eval<T: Scalar>(&self, x: &[T]) -> Vec<T> {
        let x = x[0];
        vec![if_else(eq(x, T::from(1.0)), x * x, (x - 1.0) * 3.0 + 1.0)]
    }
}

/// Breaks the write-once contract on purpose: the native lane is off by
/// `offset`, or returns an extra output.
struct LaneSkew {
    offset: f64,
    extra_native_output: bool,
}

impl Model for LaneSkew {
    fn eval<T: Scalar>(&self, x: &[T]) -> Vec<T> {
        let native = std::any::type_name::<T>() == "f64";
        let mut y = vec![x[0] * 2.0, x[0].sin()];
        if native {
            y[1] = y[1] + self.offset;
            if self.extra_native_output {
                y.push(x[0]);
            }
        }
        y
    }
}

#[test]
fn catches_a_wrong_derivative() {
    let failure = verify_differentiable(&WrongDerivative, &[&[0.5], &[1.0], &[2.0]], &opts())
        .expect_err("the analytic slope at 1 is wrong");
    let Failure::Jacobian {
        point,
        analytic,
        finite_difference,
        worst,
        ..
    } = &failure
    else {
        panic!("expected a Jacobian failure, got {failure}");
    };
    assert_eq!(point, &[1.0]);
    assert_eq!(*worst, (0, 0));
    assert!((analytic[(0, 0)] - 2.0).abs() < 1e-12);
    assert!((finite_difference[(0, 0)] - 3.0).abs() < 1e-6);
    let message = failure.to_string();
    assert!(message.contains("x = [1.0]"), "{message}");
    assert!(message.contains("analytic:\n    [2.0]"), "{message}");
    assert!(
        message.contains("finite difference:\n    [3.0"),
        "{message}"
    );
    // Values agree on both lanes, so only the derivative check catches it.
    assert_dual_mode(&WrongDerivative, &[&[1.0]], &opts());
}

#[test]
#[should_panic(expected = "Jacobian differs from finite differences at x = [1.0]")]
fn assert_differentiable_panics_with_the_failure() {
    assert_differentiable(&WrongDerivative, &[&[1.0]], &opts());
}

#[test]
fn catches_native_and_traced_disagreement() {
    let skew = LaneSkew {
        offset: 1e-9,
        extra_native_output: false,
    };
    let failure = verify_dual_mode(&skew, &[&[0.0], &[0.5]], &opts()).unwrap_err();
    let Failure::Values {
        point,
        worst,
        native,
        traced,
        ..
    } = &failure
    else {
        panic!("expected a value failure, got {failure}");
    };
    assert_eq!(point, &[0.0]);
    assert_eq!(*worst, Some(1));
    assert_eq!(native.len(), traced.len());
    let message = failure.to_string();
    assert!(
        message.contains("y[1] native 1e-9 vs traced 0.0"),
        "{message}"
    );

    // The same skew passes under a looser tolerance, and the report shows it.
    let mut loose = opts();
    loose.values.abs = 1e-8;
    let report = verify_dual_mode(&skew, &[&[0.0], &[0.5]], &loose).unwrap();
    assert!((report.max_abs_error - 1e-9).abs() < 1e-15);
    assert!(report.max_rel_error > 0.0);
}

#[test]
fn catches_a_different_number_of_outputs() {
    let skew = LaneSkew {
        offset: 0.0,
        extra_native_output: true,
    };
    let failure = verify_dual_mode(&skew, &[&[0.5]], &opts()).unwrap_err();
    assert!(
        matches!(failure, Failure::Values { worst: None, .. }),
        "{failure}"
    );
    assert!(
        failure
            .to_string()
            .contains("native gives 3 outputs, traced 2")
    );
}

#[test]
fn rejects_unusable_points() {
    let m = model!(|x| vec![x[0]]);
    assert!(matches!(
        verify_dual_mode(&m, &[], &opts()),
        Err(Failure::Error {
            point: None,
            error: Error::Invalid(_)
        })
    ));
    assert!(matches!(
        verify_differentiable(&m, &[&[1.0], &[1.0, 2.0]], &opts()),
        Err(Failure::Error {
            error: Error::Shape {
                expected: 1,
                got: 2,
                ..
            },
            ..
        })
    ));
}

#[test]
fn non_finite_values_match_like_for_like_but_never_as_derivatives() {
    let m = model!(|x| vec![x[0].ln()]);
    // ln(0) = -inf and ln(-1) = NaN on both lanes.
    assert_dual_mode(&m, &[&[0.0], &[-1.0]], &opts());
    assert!(matches!(
        verify_differentiable(&m, &[&[-1.0]], &opts()),
        Err(Failure::Jacobian { .. })
    ));
}

#[test]
fn reports_errors_for_vector_models() {
    let m = model!(|x| vec![x[0] * x[1], x[0].sin() + x[1] * x[1]]);
    let report = assert_differentiable(&m, &[&[0.3, -2.0], &[1.5, 4.0]], &opts());
    assert!(report.values.max_abs_error <= 1e-15, "{report:?}");
    assert!(report.jacobian.max_rel_error < 1e-8, "{report:?}");
}

// Metis `ArithmeticDiffTests`, for the operations Mercury has. log2, exp2,
// cbrt, square, expm1, log1p, fmod, round, trunc and copysign arrive with
// the remaining Scalar primitives.

#[track_caller]
fn differentiable(m: &impl Model, points: &[&[f64]]) {
    assert_differentiable(m, points, &opts());
}

#[test]
fn metis_sqrt() {
    differentiable(
        &model!(|x| vec![x[0].sqrt()]),
        &[&[0.25], &[1.0], &[4.0], &[16.0]],
    );
}

#[test]
fn metis_pow() {
    let m = model!(|x| vec![x[0].powf(T::from(3.0))]);
    differentiable(&m, &[&[0.5], &[1.0], &[2.0], &[-1.5]]);
}

#[test]
fn metis_pow_both_args() {
    let m = model!(|x| vec![x[0].powf(x[1])]);
    differentiable(&m, &[&[2.0, 3.0], &[1.5, 2.5], &[3.0, 0.5]]);
}

#[test]
fn metis_exp() {
    differentiable(
        &model!(|x| vec![x[0].exp()]),
        &[&[-1.0], &[0.0], &[1.0], &[2.0]],
    );
}

#[test]
fn metis_log() {
    differentiable(
        &model!(|x| vec![x[0].ln()]),
        &[&[0.1], &[0.5], &[1.0], &[5.0]],
    );
}

#[test]
fn metis_hypot() {
    let m = model!(|x| vec![x[0].hypot(x[1])]);
    differentiable(&m, &[&[3.0, 4.0], &[1.0, 1.0], &[5.0, 12.0]]);
}

#[test]
fn metis_hyperbolic() {
    let m = model!(|x| vec![x[0].sinh(), x[0].cosh(), x[0].tanh()]);
    differentiable(&m, &[&[-2.0], &[-1.0], &[0.0], &[0.5], &[1.5], &[2.0]]);
}

#[test]
fn metis_log10() {
    differentiable(
        &model!(|x| vec![x[0].log10()]),
        &[&[0.1], &[1.0], &[5.0], &[10.0]],
    );
}

#[test]
fn metis_quadratic_composition() {
    let m = model!(|x| vec![x[0].powf(T::from(2.0)) * 3.0 + x[0] * 2.0 + 1.0]);
    differentiable(&m, &[&[-2.0], &[0.0], &[1.0], &[3.0]]);
}

#[test]
fn metis_exp_sin_composition() {
    let m = model!(|x| vec![x[0].sin().exp()]);
    differentiable(&m, &[&[0.0], &[0.5], &[1.0], &[2.0]]);
}

#[test]
fn metis_multi_input_composition() {
    let m = model!(|x| vec![x[0].powf(T::from(2.0)) * x[1].exp() + (x[0] + 1.0).ln()]);
    differentiable(&m, &[&[1.0, 0.0], &[2.0, -0.5], &[0.5, 1.0]]);
}

#[test]
fn metis_dual_mode_arithmetic() {
    assert_dual_mode(
        &model!(|x| vec![x[0].abs(), x[0].sign()]),
        &[&[-3.0], &[-0.5], &[0.5], &[3.0]],
        &opts(),
    );
    assert_dual_mode(
        &model!(|x| vec![x[0].floor(), x[0].ceil()]),
        &[&[0.5], &[1.7], &[-2.3]],
        &opts(),
    );
}
