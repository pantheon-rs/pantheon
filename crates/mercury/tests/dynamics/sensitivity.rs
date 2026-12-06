//! Sensitivity regime selection, after Metis `select_sensitivity_regime`
//! and `sensitivity_jacobian`: the documented thresholds, and the same
//! Jacobian of an ODE solve from every regime.

#![allow(clippy::many_single_char_names, clippy::similar_names)] // Names as in the math.

use mercury::{
    AdMode, CheckpointInterpolation, Checkpointing, Error, Function, OdeOptions, OdeSolver,
    SensitivityRegime, SensitivitySwitchOptions, select_sensitivity_regime,
};

fn regime(params: usize, outputs: usize, horizon: usize, stiff: bool) -> SensitivityRegime {
    select_sensitivity_regime(
        params,
        outputs,
        horizon,
        stiff,
        &SensitivitySwitchOptions::default(),
    )
    .unwrap()
    .regime
}

#[test]
fn recommendations_follow_the_thresholds() {
    use SensitivityRegime::{Adjoint, CheckpointedAdjoint, Forward};
    // Few parameters, more outputs.
    assert_eq!(regime(4, 12, 1, false), Forward);
    assert_eq!(regime(20, 20, 1, false), Forward);
    // Above the forward threshold but not output-limited or parameter-heavy.
    assert_eq!(regime(30, 40, 1, false), Forward);
    // Output-limited.
    assert_eq!(regime(5, 2, 1, false), Adjoint);
    assert_eq!(regime(50, 10, 1, false), Adjoint);
    // Parameter-heavy even with more outputs.
    assert_eq!(regime(120, 200, 1, false), Adjoint);
    assert_eq!(regime(120, 200, 5000, false), Adjoint);
    // Long horizons checkpoint output-limited adjoints only.
    assert_eq!(regime(120, 2, 199, false), Adjoint);
    assert_eq!(regime(120, 2, 200, false), CheckpointedAdjoint);
    assert_eq!(regime(4, 12, 5000, false), Forward);

    let opts = SensitivitySwitchOptions::default();
    let stiff = select_sensitivity_regime(120, 2, 400, true, &opts).unwrap();
    assert_eq!(stiff.ad_mode(), AdMode::Reverse);
    assert_eq!(stiff.directions(), 2);
    assert_eq!(
        stiff.checkpointing,
        Some(Checkpointing {
            steps: 20,
            interpolation: CheckpointInterpolation::Polynomial
        })
    );
    let very_long = select_sensitivity_regime(120, 2, 1000, false, &opts).unwrap();
    assert_eq!(
        very_long.checkpointing,
        Some(Checkpointing {
            steps: 50,
            interpolation: CheckpointInterpolation::Hermite
        })
    );
    let forward = select_sensitivity_regime(4, 12, 1, false, &opts).unwrap();
    assert_eq!(
        (forward.ad_mode(), forward.directions()),
        (AdMode::Forward, 4)
    );
    assert_eq!(forward.checkpointing, None);
}

#[test]
fn bad_counts_and_thresholds_are_rejected() {
    let opts = SensitivitySwitchOptions::default();
    for (p, o, h) in [(0, 1, 1), (1, 0, 1), (1, 1, 0)] {
        assert!(matches!(
            select_sensitivity_regime(p, o, h, false, &opts),
            Err(Error::Invalid(_))
        ));
    }
    for bad in [
        SensitivitySwitchOptions {
            checkpoint_steps: 0,
            ..opts
        },
        SensitivitySwitchOptions {
            forward_parameter_threshold: 101,
            ..opts
        },
        SensitivitySwitchOptions {
            checkpoint_horizon_threshold: 1001,
            ..opts
        },
    ] {
        assert!(matches!(
            select_sensitivity_regime(1, 1, 1, false, &bad),
            Err(Error::Invalid(_))
        ));
    }
}

/// `q' = v`, `v' = -k q`.
fn oscillator() -> Function {
    Function::trace("osc", &[("t", 1), ("x", 2), ("k", 1)], &["xdot"], |a| {
        let (x, k) = (&a[1], a[2][0]);
        vec![vec![x[1], -k * x[0]]]
    })
    .unwrap()
}

const T: f64 = 2.0;
const P: [f64; 3] = [0.7, -0.3, 2.5];

/// The final state of the oscillator as a function of `p = (q0, v0, k)`.
fn final_state(options: &OdeOptions) -> Function {
    let solve = Function::integrator("solve", &oscillator(), 0.0, &[T], options).unwrap();
    Function::trace("final", &[("p", 3)], &["x"], |a| {
        let p = &a[0];
        vec![solve.call(&[&p[..2], &p[2..]]).unwrap().remove(0)]
    })
    .unwrap()
}

/// `d(q, v)(T) / d(q0, v0, k)`, column-major.
fn analytic_jacobian() -> Vec<f64> {
    let ([a, b], k) = ([P[0], P[1]], P[2]);
    let w = k.sqrt();
    let (s, c) = (w * T).sin_cos();
    let dq_dw = -a * T * s + b * (T * c / w - s / (w * w));
    let dv_dw = -a * s - a * w * T * c - b * T * s;
    let dw_dk = 0.5 / w;
    vec![c, -w * s, s / w, c, dq_dw * dw_dk, dv_dw * dw_dk]
}

fn eval(j: &Function) -> Vec<f64> {
    j.eval(&[&P]).unwrap().remove(0).into_vec()
}

fn assert_close(got: &[f64], want: &[f64]) {
    assert_eq!(got.len(), want.len());
    for (g, w) in got.iter().zip(want) {
        assert!((g - w).abs() <= 1e-7, "{got:?} vs {want:?}");
    }
}

#[test]
fn every_regime_gives_the_same_ode_jacobian() {
    let want = analytic_jacobian();
    let opts = SensitivitySwitchOptions::default();

    // Three parameters, two outputs: adjoint, checkpointed on a long horizon.
    let plain = final_state(&OdeOptions::default());
    let adjoint = plain.sensitivity_regime(0, 0, 1, false, &opts).unwrap();
    assert_eq!(adjoint.regime, SensitivityRegime::Adjoint);
    let long = plain.sensitivity_regime(0, 0, 400, true, &opts).unwrap();
    assert_eq!(long.regime, SensitivityRegime::CheckpointedAdjoint);

    let checkpointed = final_state(&OdeOptions {
        checkpointing: long.checkpointing,
        ..OdeOptions::default()
    });
    let hermite = final_state(&OdeOptions {
        checkpointing: Some(Checkpointing {
            steps: 5,
            interpolation: CheckpointInterpolation::Hermite,
        }),
        ..OdeOptions::default()
    });
    for j in [
        plain.sensitivity_jacobian(0, 0, &adjoint).unwrap(),
        checkpointed.sensitivity_jacobian(0, 0, &long).unwrap(),
        hermite.sensitivity_jacobian(0, 0, &long).unwrap(),
        plain.jacobian_with(0, 0, AdMode::Forward).unwrap(),
        checkpointed.jacobian_with(0, 0, AdMode::Forward).unwrap(),
        plain.jacobian(0, 0).unwrap(),
    ] {
        assert_close(&eval(&j), &want);
    }
}

#[test]
fn forward_regime_on_a_trajectory_block() {
    // Two initial states, six trajectory values: forward.
    let solve = Function::integrator(
        "solve",
        &oscillator(),
        0.0,
        &[0.5, 1.0, T],
        &OdeOptions::default(),
    )
    .unwrap();
    let rec = solve
        .sensitivity_regime(0, 0, 1, false, &SensitivitySwitchOptions::default())
        .unwrap();
    assert_eq!(rec.regime, SensitivityRegime::Forward);
    let args: [&[f64]; 2] = [&P[..2], &P[2..]];
    let fwd = solve.sensitivity_jacobian(0, 0, &rec).unwrap();
    let rev = solve.jacobian_with(0, 0, AdMode::Reverse).unwrap();
    let got = fwd.eval(&args).unwrap().remove(0).into_vec();
    assert_close(&got, rev.eval(&args).unwrap()[0].as_slice());
    // The last two rows (the state at T) match the analytic sensitivities.
    let want = analytic_jacobian();
    for col in 0..2 {
        assert_close(&got[col * 6 + 4..col * 6 + 6], &want[col * 2..col * 2 + 2]);
    }
}

#[test]
fn mismatched_recommendations_and_fixed_step_checkpoints_are_rejected() {
    let plain = final_state(&OdeOptions::default());
    let other =
        select_sensitivity_regime(4, 4, 1, false, &SensitivitySwitchOptions::default()).unwrap();
    assert!(matches!(
        plain.sensitivity_jacobian(0, 0, &other),
        Err(Error::Invalid(_))
    ));
    let rk = OdeOptions {
        solver: OdeSolver::Rk { steps: 10 },
        checkpointing: Some(Checkpointing {
            steps: 5,
            interpolation: CheckpointInterpolation::Hermite,
        }),
        ..OdeOptions::default()
    };
    assert!(matches!(
        Function::integrator("solve", &oscillator(), 0.0, &[T], &rk),
        Err(Error::Invalid(_))
    ));
}
