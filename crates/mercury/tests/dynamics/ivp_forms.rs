//! Second-order and mass-matrix IVPs, after Metis `solve_second_order_ivp`,
//! `solve_ivp_mass_matrix` and `solve_ivp_mass_matrix_expr`: energy
//! behavior of the second-order steppers, mass-matrix solutions against the
//! equivalent explicit ODE, singular (DAE) mass matrices on both lanes, and
//! sensitivities of the traced form.

#![allow(clippy::many_single_char_names)] // Names as in the math.

use mercury::ivp::{
    IvpOptions, MassMatrixMethod, MassMatrixOptions, SecondOrderMethod, SecondOrderOptions,
    solve_ivp, solve_ivp_mass_matrix, solve_second_order_ivp,
};
use mercury::{Error, Function, Matrix, OdeOptions, OdeSolver};

fn close(got: f64, want: f64, tol: f64) {
    assert!((got - want).abs() <= tol, "{got} vs {want}");
}

#[test]
fn stormer_verlet_keeps_energy_bounded_and_rkn4_is_fourth_order() {
    // Metis: q'' = -q over 40 time units with h = 0.1.
    let sv = solve_second_order_ivp(
        |_t, q: &[f64]| vec![-q[0]],
        (0.0, 40.0),
        &[1.0],
        &[0.0],
        401,
        &SecondOrderOptions::default(),
    )
    .unwrap();
    let energy = |q: f64, v: f64| 0.5 * (q * q + v * v);
    let drift = |q: &[Vec<f64>], v: &[Vec<f64>]| {
        q.iter()
            .zip(v)
            .map(|(q, v)| (energy(q[0], v[0]) - 0.5).abs())
            .fold(0.0, f64::max)
    };
    assert!(drift(&sv.q, &sv.v) < 2e-3);
    // Bounded, not drifting: ten times as long, no larger error.
    let long = solve_second_order_ivp(
        |_t, q: &[f64]| vec![-q[0]],
        (0.0, 400.0),
        &[1.0],
        &[0.0],
        4001,
        &SecondOrderOptions::default(),
    )
    .unwrap();
    assert!(drift(&long.q, &long.v) < 2e-3);

    // Metis: RKN4 on q'' = -4q to the half period.
    let w = 2.0;
    let rkn = |n_eval| {
        let sol = solve_second_order_ivp(
            |_t, q: &[f64]| vec![-w * w * q[0]],
            (0.0, std::f64::consts::PI / w),
            &[1.0],
            &[0.0],
            n_eval,
            &SecondOrderOptions {
                method: SecondOrderMethod::Rkn4,
                substeps: 1,
            },
        )
        .unwrap();
        // The velocity carries the phase error, the leading term.
        (sol.q.last().unwrap()[0] + 1.0)
            .abs()
            .max(sol.v.last().unwrap()[0].abs())
    };
    assert!(rkn(60) < 1e-4);
    // Halving the step cuts the error about 16-fold.
    let ratio = rkn(31) / rkn(61);
    assert!((12.0..20.0).contains(&ratio), "ratio {ratio}");
}

#[test]
fn mass_matrix_methods_match_the_explicit_ode() {
    // M y' = f with M = [[2, 1], [1, 3]] and f = (-y0 + y1, -2 y1 + sin t):
    // compare against y' = M⁻¹ f by Dormand-Prince.
    let m = [2.0, 1.0, 1.0, 3.0];
    let f = |t: f64, y: &[f64]| vec![-y[0] + y[1], -2.0 * y[1] + t.sin()];
    let explicit = |t: f64, y: &[f64]| {
        let r = f(t, y);
        let det = m[0] * m[3] - m[1] * m[2];
        vec![
            (m[3] * r[0] - m[2] * r[1]) / det,
            (m[0] * r[1] - m[1] * r[0]) / det,
        ]
    };
    let reference = solve_ivp(
        explicit,
        (0.0, 2.0),
        &[1.0, -0.5],
        Some(&[2.0]),
        &IvpOptions {
            rtol: 1e-12,
            atol: 1e-12,
            ..IvpOptions::default()
        },
    )
    .unwrap();
    let want = &reference.y[0];
    for method in [MassMatrixMethod::RosenbrockEuler, MassMatrixMethod::Bdf1] {
        let errors: Vec<f64> = [200, 400]
            .iter()
            .map(|&substeps| {
                let sol = solve_ivp_mass_matrix(
                    f,
                    |_t, _y: &[f64]| Matrix::from_column_major(2, 2, m.to_vec()).unwrap(),
                    (0.0, 2.0),
                    &[1.0, -0.5],
                    2,
                    &MassMatrixOptions {
                        method,
                        substeps,
                        ..MassMatrixOptions::default()
                    },
                )
                .unwrap();
                let got = &sol.y[1];
                (got[0] - want[0]).abs().max((got[1] - want[1]).abs())
            })
            .collect();
        assert!(errors[0] < 5e-3, "{method:?}: {errors:?}");
        // First order: half the step, about half the error.
        let ratio = errors[0] / errors[1];
        assert!((1.7..2.3).contains(&ratio), "{method:?}: ratio {ratio}");
    }
}

#[test]
fn metis_stiff_and_singular_cases() {
    // 2 y' = -20 y: y(0.5) = e^{-5}.
    let stiff = solve_ivp_mass_matrix(
        |_t, y: &[f64]| vec![-20.0 * y[0]],
        |_t, _y: &[f64]| Matrix::from_column_major(1, 1, vec![2.0]).unwrap(),
        (0.0, 0.5),
        &[1.0],
        80,
        &MassMatrixOptions {
            substeps: 2,
            ..MassMatrixOptions::default()
        },
    )
    .unwrap();
    close(stiff.y.last().unwrap()[0], (-5.0f64).exp(), 2e-3);

    // y0' = y1, 0 = 1 - y0 - y1: y0 = 1 - e^{-t}, y1 = e^{-t}.
    let singular_rhs = |_t: f64, y: &[f64]| vec![y[1], 1.0 - y[0] - y[1]];
    let singular_mass =
        |_t: f64, _y: &[f64]| Matrix::from_column_major(2, 2, vec![1.0, 0.0, 0.0, 0.0]).unwrap();
    for method in [MassMatrixMethod::Bdf1, MassMatrixMethod::RosenbrockEuler] {
        let sol = solve_ivp_mass_matrix(
            singular_rhs,
            singular_mass,
            (0.0, 1.0),
            &[0.0, 1.0],
            50,
            &MassMatrixOptions {
                method,
                substeps: 2,
                ..MassMatrixOptions::default()
            },
        )
        .unwrap();
        let last = sol.y.last().unwrap();
        close(last[0], 1.0 - (-1.0f64).exp(), 2e-3);
        close(last[1], (-1.0f64).exp(), 2e-3);
        // The constraint holds at every sample after the first step.
        for y in &sol.y[1..] {
            close(1.0 - y[0] - y[1], 0.0, 1e-8);
        }
    }
}

#[test]
fn native_failures_are_errors() {
    let identity = |_t: f64, y: &[f64]| {
        Matrix::from_column_major(1, 1, vec![if y.is_empty() { 0.0 } else { 1.0 }]).unwrap()
    };
    let grow = |_t: f64, y: &[f64]| vec![y[0]];
    let bad_options = [
        MassMatrixOptions {
            max_newton_iterations: 0,
            ..MassMatrixOptions::default()
        },
        MassMatrixOptions {
            substeps: 0,
            ..MassMatrixOptions::default()
        },
        MassMatrixOptions {
            fd_epsilon: 0.0,
            ..MassMatrixOptions::default()
        },
        MassMatrixOptions {
            fd_epsilon: f64::INFINITY,
            ..MassMatrixOptions::default()
        },
        MassMatrixOptions {
            newton_tolerance: f64::INFINITY,
            ..MassMatrixOptions::default()
        },
    ];
    for opts in bad_options {
        assert!(matches!(
            solve_ivp_mass_matrix(grow, identity, (0.0, 1.0), &[1.0], 10, &opts),
            Err(Error::Invalid(_))
        ));
    }
    // A zero mass matrix with f independent of y: M - h J is singular.
    let zero = |_t: f64, _y: &[f64]| Matrix::from_column_major(1, 1, vec![0.0]).unwrap();
    let constant = |_t: f64, _y: &[f64]| vec![1.0];
    for method in [MassMatrixMethod::RosenbrockEuler, MassMatrixMethod::Bdf1] {
        match solve_ivp_mass_matrix(
            constant,
            zero,
            (0.0, 1.0),
            &[0.0],
            3,
            &MassMatrixOptions {
                method,
                ..MassMatrixOptions::default()
            },
        ) {
            Err(Error::Integration { t, reason }) => {
                close(t, 0.0, 0.0);
                assert!(reason.contains("singular"), "{reason}");
            }
            other => panic!("{other:?}"),
        }
    }
    // Wrong mass-matrix size.
    assert!(matches!(
        solve_ivp_mass_matrix(
            grow,
            |_t, _y: &[f64]| Matrix::from_column_major(2, 2, vec![1.0; 4]).unwrap(),
            (0.0, 1.0),
            &[1.0],
            3,
            &MassMatrixOptions::default()
        ),
        Err(Error::Shape { .. })
    ));
    // Second order: zero substeps, mismatched state, blow-up.
    let a = |_t: f64, q: &[f64]| vec![-q[0]];
    let opts = SecondOrderOptions::default();
    assert!(matches!(
        solve_second_order_ivp(
            a,
            (0.0, 1.0),
            &[1.0],
            &[0.0],
            10,
            &SecondOrderOptions {
                substeps: 0,
                ..opts
            }
        ),
        Err(Error::Invalid(_))
    ));
    assert!(matches!(
        solve_second_order_ivp(a, (0.0, 1.0), &[1.0], &[0.0, 1.0], 10, &opts),
        Err(Error::Invalid(_))
    ));
    assert!(matches!(
        solve_second_order_ivp(
            |_t, q: &[f64]| vec![q[0] * q[0] * 1e10],
            (0.0, 100.0),
            &[1.0],
            &[0.0],
            10,
            &opts
        ),
        Err(Error::Integration { .. })
    ));
}

fn idas() -> OdeOptions {
    OdeOptions {
        solver: OdeSolver::Idas,
        ..OdeOptions::default()
    }
}

#[test]
fn traced_mass_matrix_matches_the_explicit_ode_and_differentiates() {
    // M = [[2, 1], [1, 3]] (scaled by p₀), f = (-y0 + y1, -2 y1 + p₁ sin t).
    let f = Function::trace("f", &[("t", 1), ("y", 2), ("p", 2)], &["f"], |a| {
        let (t, y, p) = (a[0][0], &a[1], &a[2]);
        vec![vec![
            -y[0] + y[1],
            -y[1] * 2.0 + p[1] * mercury::Float::sin(t),
        ]]
    })
    .unwrap();
    let m = Function::trace_shaped(
        "m",
        &[("t", (1, 1)), ("y", (2, 1)), ("p", (2, 1))],
        &[("m", (2, 2))],
        |a| {
            let s = a[2][0];
            vec![vec![s * 2.0, s, s, s * 3.0]]
        },
    )
    .unwrap();
    let grid = [0.5, 1.0, 2.0];
    let solve = Function::mass_matrix_integrator("solve", &f, &m, 0.0, &grid, &idas()).unwrap();
    assert_eq!(solve.input_names(), ["y0", "p"]);
    assert_eq!(solve.output_shape(0), (2, 3));
    let (y0, p) = ([1.0, -0.5], [1.0, 0.8]);
    let ys = solve.eval(&[&y0, &p]).unwrap().remove(0);

    let explicit = |t: f64, y: &[f64]| {
        let r = [-y[0] + y[1], -2.0 * y[1] + p[1] * t.sin()];
        vec![(3.0 * r[0] - r[1]) / 5.0, (2.0 * r[1] - r[0]) / 5.0]
    };
    let reference = solve_ivp(
        explicit,
        (0.0, 2.0),
        &y0,
        Some(&grid),
        &IvpOptions {
            rtol: 1e-12,
            atol: 1e-12,
            ..IvpOptions::default()
        },
    )
    .unwrap();
    for (k, want) in reference.y.iter().enumerate() {
        close(ys[(0, k)], want[0], 1e-7);
        close(ys[(1, k)], want[1], 1e-7);
    }

    // Sensitivity to y0 against central differences of the native solve.
    let jac = solve
        .jacobian(0, 0)
        .unwrap()
        .eval(&[&y0, &p])
        .unwrap()
        .remove(0);
    let h = 1e-6;
    for j in 0..2 {
        let shifted = |d: f64| {
            let mut y = y0;
            y[j] += d;
            solve_ivp(
                explicit,
                (0.0, 2.0),
                &y,
                Some(&[2.0]),
                &IvpOptions {
                    rtol: 1e-12,
                    atol: 1e-12,
                    ..IvpOptions::default()
                },
            )
            .unwrap()
            .y
            .remove(0)
        };
        let (plus, minus) = (shifted(h), shifted(-h));
        for i in 0..2 {
            // Row 4 + i is state i at the last grid time.
            close(jac[(4 + i, j)], (plus[i] - minus[i]) / (2.0 * h), 1e-6);
        }
    }
}

#[test]
fn traced_singular_mass_matrix_is_a_dae() {
    // Metis: y0' = y1, 0 = 1 - y0 - y1.
    let f = Function::trace("f", &[("t", 1), ("y", 2)], &["f"], |a| {
        let y = &a[1];
        vec![vec![y[1], -y[0] - y[1] + 1.0]]
    })
    .unwrap();
    let m = Function::trace_shaped(
        "m",
        &[("t", (1, 1)), ("y", (2, 1))],
        &[("m", (2, 2))],
        |_| vec![vec![1.0.into(), 0.0.into(), 0.0.into(), 0.0.into()]],
    )
    .unwrap();
    let opts = OdeOptions {
        abstol: 1e-10,
        reltol: 1e-10,
        ..idas()
    };
    let solve = Function::mass_matrix_integrator("dae", &f, &m, 0.0, &[0.5, 1.0], &opts).unwrap();
    assert_eq!(solve.input_names(), ["y0"]);
    // An inconsistent guess for the algebraic state is corrected.
    for guess in [1.0, 0.3] {
        let ys = solve.eval(&[&[0.0, guess]]).unwrap().remove(0);
        for (k, t) in [0.5_f64, 1.0].iter().enumerate() {
            close(ys[(0, k)], 1.0 - (-t).exp(), 1e-6);
            close(ys[(1, k)], (-t).exp(), 1e-6);
        }
    }

    // Unsupported forms are rejected.
    assert!(matches!(
        Function::mass_matrix_integrator("dae", &f, &m, 0.0, &[1.0], &OdeOptions::default()),
        Err(Error::Invalid(_))
    ));
    let coupled = Function::trace_shaped(
        "mc",
        &[("t", (1, 1)), ("y", (2, 1))],
        &[("m", (2, 2))],
        |_| vec![vec![1.0.into(), 0.0.into(), 1.0.into(), 0.0.into()]],
    )
    .unwrap();
    assert!(matches!(
        Function::mass_matrix_integrator("dae", &f, &coupled, 0.0, &[1.0], &opts),
        Err(Error::Invalid(_))
    ));
    let none = Function::trace_shaped(
        "m0",
        &[("t", (1, 1)), ("y", (2, 1))],
        &[("m", (2, 2))],
        |_| vec![vec![0.0.into(); 4]],
    )
    .unwrap();
    assert!(matches!(
        Function::mass_matrix_integrator("dae", &f, &none, 0.0, &[1.0], &opts),
        Err(Error::Invalid(_))
    ));
    // A mass matrix of the wrong size: the signature error names both.
    let small = Function::trace_shaped(
        "m1",
        &[("t", (1, 1)), ("y", (2, 1))],
        &[("m", (1, 1))],
        |_| vec![vec![1.0.into()]],
    )
    .unwrap();
    match Function::mass_matrix_integrator("dae", &f, &small, 0.0, &[1.0], &opts) {
        Err(Error::Invalid(m)) => {
            assert!(m.contains("'m1'") && !m.contains("  "), "{m}");
        }
        other => panic!("{other:?}"),
    }
}

/// A non-finite initial state is a bad request, not a failed integration.
#[test]
fn non_finite_initial_states_are_rejected() {
    let grow = |_t: f64, y: &[f64]| vec![y[0]];
    let identity = |_t: f64, _y: &[f64]| Matrix::from_column_major(1, 1, vec![1.0]).unwrap();
    assert!(matches!(
        solve_ivp_mass_matrix(
            grow,
            identity,
            (0.0, 1.0),
            &[f64::INFINITY],
            3,
            &MassMatrixOptions::default()
        ),
        Err(Error::Invalid(_))
    ));
    let a = |_t: f64, q: &[f64]| vec![-q[0]];
    for (q0, v0) in [(f64::NAN, 0.0), (1.0, f64::INFINITY)] {
        assert!(matches!(
            solve_second_order_ivp(
                a,
                (0.0, 1.0),
                &[q0],
                &[v0],
                10,
                &SecondOrderOptions::default()
            ),
            Err(Error::Invalid(_))
        ));
    }
}
