//! Solver selection and options for `Opti::solve`. Ports metis
//! `tests/optimization/test_opti_solvers.cpp`; SNOPT cases skip with a
//! reason when the plugin is not in the CasADi build.

use mercury::opti::{
    IpoptOptions, LinearSolver, MuStrategy, Opti, SnoptOptions, SolveOptions, Solver, Var,
    solver_available,
};
use mercury::{Error, Float};

fn assert_near(actual: f64, expected: f64, tol: f64) {
    assert!(
        (actual - expected).abs() <= tol,
        "{actual} differs from {expected} by more than {tol}"
    );
}

fn with(solver: Solver) -> SolveOptions {
    SolveOptions {
        solver,
        ..SolveOptions::default()
    }
}

/// Rosenbrock from (-1.2, 1): optimum (1, 1).
fn rosenbrock() -> (Opti, mercury::Sym, mercury::Sym) {
    let mut opti = Opti::new();
    let x = opti.variable(Var::new(-1.2)).unwrap();
    let y = opti.variable(Var::new(1.0)).unwrap();
    let a = 1.0 - x;
    let b = y - x * x;
    opti.minimize(a * a + b * b * 100.0);
    (opti, x, y)
}

/// min (x - 1)² + (y - 2.5)² subject to x - 2y >= -2, -x - 2y >= -6,
/// -x + 2y >= -2, x >= 0, y >= 0: the optimum is (1.4, 1.7) with
/// objective 0.8.
fn bounded_qp() -> (Opti, mercury::Sym, mercury::Sym) {
    let mut opti = Opti::new();
    let x = opti.variable(Var::new(0.0).lower(0.0)).unwrap();
    let y = opti.variable(Var::new(0.0).lower(0.0)).unwrap();
    opti.subject_to_ge(x - y * 2.0, -2.0).unwrap();
    opti.subject_to_ge(-x - y * 2.0, -6.0).unwrap();
    opti.subject_to_ge(-x + y * 2.0, -2.0).unwrap();
    opti.minimize((x - 1.0) * (x - 1.0) + (y - 2.5) * (y - 2.5));
    (opti, x, y)
}

#[test]
fn ipopt_is_available_and_named() {
    assert!(solver_available(Solver::Ipopt));
    assert!(solver_available(Solver::QpOases));
    assert_eq!(Solver::Ipopt.name(), "ipopt");
    assert_eq!(Solver::Snopt.name(), "snopt");
    assert_eq!(Solver::QpOases.to_string(), "qpoases");
    assert_eq!(SolveOptions::default().solver, Solver::Ipopt);
}

#[test]
fn ipopt_explicit_solver() {
    let (opti, x, y) = rosenbrock();
    let sol = opti.solve(&with(Solver::Ipopt)).unwrap();
    assert_near(sol.value(x).unwrap(), 1.0, 1e-6);
    assert_near(sol.value(y).unwrap(), 1.0, 1e-6);
}

#[test]
fn ipopt_options_reach_the_solver() {
    let (opti, _, _) = rosenbrock();
    let options = SolveOptions {
        max_iter: 3,
        ..SolveOptions::default()
    };
    match opti.solve(&options) {
        Err(Error::Solve(stats)) => {
            assert_eq!(stats.return_status, "Maximum_Iterations_Exceeded");
            assert_eq!(stats.iterations, Some(3));
        }
        other => panic!("expected an iteration-limit failure, got {other:?}"),
    }
    // A looser tolerance stops earlier.
    let iterations = |tol| {
        let (opti, _, _) = rosenbrock();
        let options = SolveOptions {
            tol,
            ..SolveOptions::default()
        };
        opti.solve(&options).unwrap().iterations().unwrap()
    };
    assert!(iterations(1e-1) < iterations(1e-10));
}

#[test]
fn both_barrier_strategies_solve() {
    for mu_strategy in [MuStrategy::Adaptive, MuStrategy::Monotone] {
        let (opti, x, _) = rosenbrock();
        let options = SolveOptions {
            ipopt: IpoptOptions {
                mu_strategy,
                ..IpoptOptions::default()
            },
            ..SolveOptions::default()
        };
        let sol = opti.solve(&options).unwrap();
        assert_near(sol.value(x).unwrap(), 1.0, 1e-6);
    }
}

#[test]
fn unloadable_linear_solver_fails_the_solve() {
    // The pinned CasADi build has no libhsl: IPOPT rejects MA27 at solve
    // time, which must surface as an error, not as the initial guess.
    let (opti, _, _) = rosenbrock();
    let options = SolveOptions {
        ipopt: IpoptOptions {
            linear_solver: LinearSolver::Ma27,
            ..IpoptOptions::default()
        },
        ..SolveOptions::default()
    };
    match opti.solve(&options) {
        Ok(_) => eprintln!("MA27 is available in this build; nothing to check"),
        Err(Error::Solve(stats)) => assert_eq!(stats.return_status, "Invalid_Option"),
        Err(other) => panic!("expected a solve failure, got {other}"),
    }
}

#[test]
fn qpoases_solves_a_qp() {
    let (opti, x, y) = bounded_qp();
    let sol = opti.solve(&with(Solver::QpOases)).unwrap();
    assert_near(sol.value(x).unwrap(), 1.4, 1e-9);
    assert_near(sol.value(y).unwrap(), 1.7, 1e-9);
    assert_near(sol.objective(), 0.8, 1e-9);
    assert!(sol.stats().success);
    // IPOPT agrees.
    let ipopt = opti.solve(&SolveOptions::default()).unwrap();
    assert_near(ipopt.value(x).unwrap(), 1.4, 1e-7);
}

#[test]
fn qpoases_rejects_a_step_in_a_constraint() {
    // floor has a zero derivative almost everywhere, but it is not linear.
    let mut opti = Opti::new();
    let x = opti.variable(Var::new(0.0)).unwrap();
    opti.subject_to_ge(x.floor(), 1.0).unwrap();
    opti.minimize(x * x);
    assert!(matches!(
        opti.solve(&with(Solver::QpOases)),
        Err(Error::Invalid(_))
    ));
}

#[test]
fn qpoases_with_parameters_and_maximize() {
    // max -(x - a)² with a parameter: x* = a, re-solved after set_value.
    let mut opti = Opti::new();
    let a = opti.parameter(2.0).unwrap();
    let x = opti.variable(Var::new(0.0)).unwrap();
    opti.maximize(-(x - a) * (x - a));
    assert_near(
        opti.solve(&with(Solver::QpOases))
            .unwrap()
            .value(x)
            .unwrap(),
        2.0,
        1e-9,
    );
    opti.set_value(a, -3.0).unwrap();
    let sol = opti.solve(&with(Solver::QpOases)).unwrap();
    assert_near(sol.value(x).unwrap(), -3.0, 1e-9);
    assert_near(sol.objective(), 0.0, 1e-12);
}

#[test]
fn qpoases_rejects_a_nonlinear_program() {
    let (opti, _, _) = rosenbrock();
    assert!(matches!(
        opti.solve(&with(Solver::QpOases)),
        Err(Error::Invalid(_))
    ));
    // Quadratic objective but a nonlinear constraint.
    let mut opti = Opti::new();
    let x = opti.variable(Var::new(1.0)).unwrap();
    opti.subject_to_le(x * x, 4.0).unwrap();
    opti.minimize(x * x);
    assert!(matches!(
        opti.solve(&with(Solver::QpOases)),
        Err(Error::Invalid(_))
    ));
}

#[test]
fn qpoases_working_set_limit_reaches_the_solver() {
    let (opti, _, _) = bounded_qp();
    let options = SolveOptions {
        solver: Solver::QpOases,
        max_iter: 1,
        ..SolveOptions::default()
    };
    assert!(matches!(opti.solve(&options), Err(Error::Solve(_))));
}

#[test]
fn unavailable_solver_is_an_error() {
    if solver_available(Solver::Snopt) {
        eprintln!("skipped: SNOPT is available, so the unavailable case cannot be checked");
        return;
    }
    let (opti, _, _) = rosenbrock();
    match opti.solve(&with(Solver::Snopt)) {
        Err(Error::Invalid(message)) => assert!(message.contains("snopt"), "{message}"),
        other => panic!("expected Error::Invalid, got {other:?}"),
    }
}

#[test]
fn invalid_options_are_errors() {
    let (opti, _, _) = rosenbrock();
    for options in [
        SolveOptions {
            tol: 0.0,
            ..SolveOptions::default()
        },
        SolveOptions {
            max_cpu_time: f64::NAN,
            ..SolveOptions::default()
        },
        SolveOptions {
            solver: Solver::QpOases,
            max_cpu_time: -1.0,
            ..SolveOptions::default()
        },
    ] {
        assert!(matches!(opti.solve(&options), Err(Error::Invalid(_))));
    }
}

fn snopt_or_skip() -> bool {
    let available = solver_available(Solver::Snopt);
    if !available {
        eprintln!("skipped: SNOPT is not available in this CasADi build (nix/casadi.nix)");
    }
    available
}

#[test]
fn snopt_rosenbrock() {
    if !snopt_or_skip() {
        return;
    }
    let (opti, x, y) = rosenbrock();
    let sol = opti.solve(&with(Solver::Snopt)).unwrap();
    assert_near(sol.value(x).unwrap(), 1.0, 1e-4);
    assert_near(sol.value(y).unwrap(), 1.0, 1e-4);
}

#[test]
fn snopt_constrained() {
    if !snopt_or_skip() {
        return;
    }
    let (opti, x, y) = bounded_qp();
    let sol = opti.solve(&with(Solver::Snopt)).unwrap();
    assert_near(sol.value(x).unwrap(), 1.4, 1e-5);
    assert_near(sol.value(y).unwrap(), 1.7, 1e-5);
}

#[test]
fn snopt_with_custom_options() {
    if !snopt_or_skip() {
        return;
    }
    let (opti, x, _) = rosenbrock();
    let options = SolveOptions {
        solver: Solver::Snopt,
        snopt: SnoptOptions {
            major_iterations_limit: 500,
            major_optimality_tolerance: 1e-8,
            ..SnoptOptions::default()
        },
        ..SolveOptions::default()
    };
    assert_near(opti.solve(&options).unwrap().value(x).unwrap(), 1.0, 1e-5);
}

#[test]
fn snopt_options_defaults() {
    let s = SnoptOptions::default();
    assert_eq!(s.major_iterations_limit, 1000);
    assert_eq!(s.minor_iterations_limit, 500);
    assert_near(s.major_optimality_tolerance, 1e-6, 0.0);
    assert_eq!(s.print_level, 0);
}
