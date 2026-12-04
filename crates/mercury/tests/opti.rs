//! Opti: modeling, IPOPT solves against known optima, bookkeeping and
//! failure reporting. Ports metis `tests/optimization/test_opti.cpp` and
//! `test_opti_cache.cpp`.

use std::f64::consts::FRAC_PI_4;

use mercury::opti::{Constraint, Opti, SolveOptions, Var};
use mercury::{Error, Function, Scalar, Sym};

fn rosenbrock<T: Scalar>(x: T, y: T) -> T {
    let a = T::from(1.0) - x;
    let b = y - x * x;
    a * a + b * b * 100.0
}

fn solve(opti: &Opti) -> mercury::opti::Solution {
    opti.solve(&SolveOptions::default()).unwrap()
}

fn assert_near(actual: f64, expected: f64, tol: f64) {
    assert!(
        (actual - expected).abs() <= tol,
        "{actual} differs from {expected} by more than {tol}"
    );
}

#[test]
fn rosenbrock_unconstrained() {
    let mut opti = Opti::new();
    let x = opti.variable(Var::new(0.0)).unwrap();
    let y = opti.variable(Var::new(0.0)).unwrap();
    opti.minimize(rosenbrock(x, y));
    let sol = solve(&opti);
    assert_near(sol.value(x).unwrap(), 1.0, 1e-6);
    assert_near(sol.value(y).unwrap(), 1.0, 1e-6);
    assert_near(sol.objective(), 0.0, 1e-12);
}

#[test]
fn rosenbrock_on_unit_disk() {
    let mut opti = Opti::new();
    let x = opti.variable(Var::new(0.0)).unwrap();
    let y = opti.variable(Var::new(0.0)).unwrap();
    opti.subject_to_le(x * x + y * y, 1.0).unwrap();
    opti.minimize(rosenbrock(x, y));
    let sol = solve(&opti);
    let (xs, ys) = (sol.value(x).unwrap(), sol.value(y).unwrap());
    // Known optimum (MATLAB / Julia reference values in Metis).
    assert_near(xs, 0.7864, 1e-3);
    assert_near(ys, 0.6177, 1e-3);
    // Independent check: active constraint, and the objective gradient is
    // anti-parallel to the constraint normal (KKT stationarity).
    assert_near(xs * xs + ys * ys, 1.0, 1e-7);
    let gx = -2.0 * (1.0 - xs) - 400.0 * xs * (ys - xs * xs);
    let gy = 200.0 * (ys - xs * xs);
    assert_near(gx * ys - gy * xs, 0.0, 1e-5);
}

#[test]
fn rosenbrock_n_dimensional_with_lower_bounds() {
    let n = 10;
    let mut opti = Opti::new();
    let x = opti.variables(Var::vector(n, 1.0)).unwrap();
    opti.subject_to_lower(&x, 0.0).unwrap();
    let mut objective = Sym::from(0.0);
    for i in 0..n - 1 {
        objective = objective + rosenbrock(x[i], x[i + 1]);
    }
    opti.minimize(objective);
    let sol = solve(&opti);
    for v in sol.values(&x).unwrap() {
        assert_near(v, 1.0, 1e-6);
    }
}

#[test]
fn constrained_qp_has_known_optimum_and_value() {
    // min (x-1)^2 + (y-2)^2  s.t.  x + y <= 1  ->  (0, 1), objective 2.
    let mut opti = Opti::new();
    let x = opti.variable(Var::new(0.0)).unwrap();
    let y = opti.variable(Var::new(0.0)).unwrap();
    opti.subject_to_le(x + y, 1.0).unwrap();
    opti.minimize((x - 1.0).powi(2) + (y - 2.0).powi(2));
    let sol = solve(&opti);
    assert_near(sol.value(x).unwrap(), 0.0, 1e-7);
    assert_near(sol.value(y).unwrap(), 1.0, 1e-7);
    assert_near(sol.objective(), 2.0, 1e-7);
}

#[test]
fn equality_constraint() {
    let mut opti = Opti::new();
    let x = opti.variable(Var::new(0.0)).unwrap();
    let y = opti.variable(Var::new(0.0)).unwrap();
    opti.subject_to_eq(x + y, 2.0).unwrap();
    opti.minimize(x * x + y * y);
    let sol = solve(&opti);
    assert_near(sol.value(x).unwrap(), 1.0, 1e-6);
    assert_near(sol.value(y).unwrap(), 1.0, 1e-6);
}

#[test]
fn multiple_constraints() {
    let mut opti = Opti::new();
    let x = opti.variable(Var::new(0.5)).unwrap();
    let y = opti.variable(Var::new(0.5)).unwrap();
    opti.subject_to_ge(x, 0.0).unwrap();
    opti.subject_to_ge(y, 0.0).unwrap();
    opti.subject_to_le(x + y, 1.0).unwrap();
    opti.minimize(-x - y);
    let sol = solve(&opti);
    assert_near(sol.value(x + y).unwrap(), 1.0, 1e-6);
}

#[test]
fn constant_on_either_side_and_two_sided_constraints() {
    let mut opti = Opti::new();
    let x = opti.variable(Var::new(0.0)).unwrap();
    let y = opti.variable(Var::new(0.0)).unwrap();
    let z = opti.variable(Var::new(0.0)).unwrap();
    opti.subject_to(Constraint::ge(3.0, x)).unwrap(); // x <= 3
    opti.subject_to(Constraint::le(-2.0, y)).unwrap(); // y >= -2
    opti.subject_to(Constraint::between(0.5, z, 0.75)).unwrap();
    opti.maximize(x - y + z);
    let sol = solve(&opti);
    assert_near(sol.value(x).unwrap(), 3.0, 1e-6);
    assert_near(sol.value(y).unwrap(), -2.0, 1e-6);
    assert_near(sol.value(z).unwrap(), 0.75, 1e-6);
}

#[test]
fn variable_bounds() {
    let mut opti = Opti::new();
    let x = opti.variable(Var::new(0.0).bounds(-1.0, 1.0)).unwrap();
    opti.minimize(-x);
    assert_near(solve(&opti).value(x).unwrap(), 1.0, 1e-6);
}

#[test]
fn scalar_bounds_lower_upper_both() {
    let mut opti = Opti::new();
    let x = opti.variable(Var::new(5.0)).unwrap();
    opti.subject_to_lower(&[x], 2.0).unwrap();
    opti.minimize(x);
    assert_near(solve(&opti).value(x).unwrap(), 2.0, 1e-6);

    let mut opti = Opti::new();
    let x = opti.variable(Var::new(0.0)).unwrap();
    opti.subject_to_upper(&[x], 3.0).unwrap();
    opti.maximize(x);
    assert_near(solve(&opti).value(x).unwrap(), 3.0, 1e-6);

    let mut opti = Opti::new();
    let x = opti.variable(Var::new(0.0)).unwrap();
    opti.subject_to_bounds(&[x], 0.0, 10.0).unwrap();
    opti.minimize((x - 5.0).powi(2));
    assert_near(solve(&opti).value(x).unwrap(), 5.0, 1e-6);
}

#[test]
fn vector_bounds() {
    let mut opti = Opti::new();
    let x = opti.variables(Var::vector(5, 0.5)).unwrap();
    opti.subject_to_bounds(&x, 0.0, 1.0).unwrap();
    opti.minimize(x.iter().fold(Sym::from(0.0), |s, v| s + *v));
    for v in solve(&opti).values(&x).unwrap() {
        assert_near(v, 0.0, 1e-6);
    }

    let mut opti = Opti::new();
    let x = opti.variables(Var::vector(3, 0.0)).unwrap();
    opti.subject_to_upper(&x, 2.0).unwrap();
    opti.minimize(x.iter().fold(Sym::from(0.0), |s, v| s - *v));
    for v in solve(&opti).values(&x).unwrap() {
        assert_near(v, 2.0, 1e-6);
    }
}

#[test]
fn maximize() {
    let mut opti = Opti::new();
    let x = opti.variable(Var::new(0.0)).unwrap();
    opti.subject_to_le(x, 5.0).unwrap();
    opti.maximize(x);
    let sol = solve(&opti);
    assert_near(sol.value(x).unwrap(), 5.0, 1e-6);
    // The reported objective is the user's, not the solver's negated one.
    assert_near(sol.objective(), 5.0, 1e-6);
}

#[test]
fn projectile_range_is_maximal_at_45_degrees() {
    let (v0, g) = (10.0, 9.81);
    let mut opti = Opti::new();
    let theta = opti.variable(Var::new(0.3)).unwrap();
    opti.subject_to_bounds(&[theta], 0.01, std::f64::consts::FRAC_PI_2 - 0.01)
        .unwrap();
    let t_flight = theta.sin() * (2.0 * v0 / g);
    opti.maximize(theta.cos() * v0 * t_flight);
    let sol = solve(&opti);
    assert_near(sol.value(theta).unwrap(), FRAC_PI_4, 1e-6);
    assert_near(sol.objective(), v0 * v0 / g, 1e-8);
}

#[test]
fn parameters_and_resolve_after_set_value() {
    let mut opti = Opti::new();
    let x = opti.variable(Var::new(0.0)).unwrap();
    let p = opti.parameter(5.0).unwrap();
    opti.subject_to_ge(x, p).unwrap();
    opti.minimize(x * x);
    assert_near(solve(&opti).value(x).unwrap(), 5.0, 1e-6);

    // Perturb and re-solve: the optimum follows the parameter.
    opti.set_value(p, 7.0).unwrap();
    let sol = solve(&opti);
    assert_near(sol.value(x).unwrap(), 7.0, 1e-6);
    assert_near(sol.value(p).unwrap(), 7.0, 0.0);

    assert!(matches!(opti.set_value(x, 1.0), Err(Error::Invalid(_))));
    assert!(matches!(
        opti.set_value(p, f64::NAN),
        Err(Error::Invalid(_))
    ));
}

#[test]
fn vector_parameter() {
    let mut opti = Opti::new();
    let p = opti.parameters(&[1.0, 2.0, 3.0]).unwrap();
    let x = opti.variable(Var::new(0.0)).unwrap();
    opti.subject_to_ge(x, p[0] + p[1] + p[2]).unwrap();
    opti.minimize(x * x);
    assert_near(solve(&opti).value(x).unwrap(), 6.0, 1e-6);
}

#[test]
fn freezing_a_variable_holds_it_at_its_guess() {
    let mut opti = Opti::new();
    let x = opti.variable(Var::new(0.0)).unwrap();
    let y = opti.variable(Var::new(2.0).freeze()).unwrap();
    opti.minimize((x - 1.0).powi(2) + (y - x).powi(2));
    let sol = solve(&opti);
    assert_near(sol.value(x).unwrap(), 1.5, 1e-6);
    assert_near(sol.value(y).unwrap(), 2.0, 0.0);
    assert_eq!(opti.n_variables(), 1);

    // A frozen variable is a parameter, so it can be moved between solves.
    opti.set_value(y, 4.0).unwrap();
    assert_near(solve(&opti).value(x).unwrap(), 2.5, 1e-6);
}

#[test]
fn freezing_by_category() {
    let mut opti = Opti::with_frozen_categories(&["Wing"]);
    assert!(opti.is_category_frozen("Wing"));
    let x = opti.variable(Var::new(10.0).category("Wing")).unwrap();
    let y = opti.variable(Var::new(0.0).category("Fuselage")).unwrap();
    let span = opti
        .variables(Var::vector(2, 3.0).category("Wing"))
        .unwrap();
    opti.minimize((x - 5.0).powi(2) + (y - 5.0).powi(2) + (span[0] - span[1]).powi(2));
    let sol = solve(&opti);
    assert_near(sol.value(x).unwrap(), 10.0, 0.0);
    assert_near(sol.value(y).unwrap(), 5.0, 1e-6);
    assert_eq!(sol.values(&span).unwrap(), vec![3.0, 3.0]);
}

#[test]
fn explicit_freeze_in_unfrozen_category() {
    let mut opti = Opti::new();
    let x = opti
        .variable(Var::new(10.0).category("Wing").freeze())
        .unwrap();
    let y = opti.variable(Var::new(0.0).category("Wing")).unwrap();
    opti.minimize((x - 5.0).powi(2) + (y - 5.0).powi(2));
    let sol = solve(&opti);
    assert_near(sol.value(x).unwrap(), 10.0, 0.0);
    assert_near(sol.value(y).unwrap(), 5.0, 1e-6);
}

#[test]
fn category_tracking() {
    let mut opti = Opti::new();
    opti.variable(Var::new(1.0).category("A")).unwrap();
    opti.variable(Var::new(2.0).category("A")).unwrap();
    opti.variable(Var::new(3.0).category("B")).unwrap();
    assert_eq!(opti.category("A").len(), 2);
    assert_eq!(opti.category("B").len(), 1);
    assert!(opti.category("C").is_empty());
    assert_eq!(opti.category_names(), vec!["A", "B"]);
}

#[test]
fn explicit_scales_solve_a_problem_near_1e6() {
    let mut opti = Opti::new();
    let x = opti.variable(Var::new(0.0).scale(1e6)).unwrap();
    opti.subject_to(Constraint::eq(x, 1e6).scaled(1e6)).unwrap();
    opti.minimize_scaled((x - 1e6).powi(2), 1e12).unwrap();
    let sol = solve(&opti);
    assert_near(sol.value(x).unwrap(), 1e6, 1e-3);
    assert_near(sol.objective(), 0.0, 1e-6);
}

#[test]
fn default_scale_uses_finite_bounds() {
    // x in [-1e6, 1e6] with optimum at 2e5: the default scale (1e6) keeps
    // IPOPT's iterate well conditioned.
    let mut opti = Opti::new();
    let x = opti.variable(Var::new(0.0).bounds(-1e6, 1e6)).unwrap();
    opti.minimize(((x - 2e5) / 1e5).powi(2));
    assert_near(solve(&opti).value(x).unwrap(), 2e5, 1e-3);
}

#[test]
fn scaled_maximize_reports_the_user_objective() {
    let mut opti = Opti::new();
    let x = opti.variable(Var::new(0.0)).unwrap();
    opti.maximize_scaled(-(x - 3.0).powi(2) + 100.0, 50.0)
        .unwrap();
    let sol = solve(&opti);
    assert_near(sol.value(x).unwrap(), 3.0, 1e-6);
    assert_near(sol.objective(), 100.0, 1e-9);
}

#[test]
fn invalid_requests_are_errors() {
    let mut opti = Opti::new();
    let invalid = |r: mercury::Result<_>| matches!(r, Err(Error::Invalid(_)));
    assert!(invalid(opti.variable(Var::new(0.0).scale(0.0)).map(|_| ())));
    assert!(invalid(
        opti.variable(Var::new(0.0).scale(f64::NAN)).map(|_| ())
    ));
    assert!(invalid(
        opti.variables(Var::vector(3, 0.0).scale(-1.0)).map(|_| ())
    ));
    assert!(invalid(opti.variables(Var::vector(0, 0.0)).map(|_| ())));
    assert!(invalid(opti.variable(Var::new(f64::INFINITY)).map(|_| ())));
    assert!(invalid(
        opti.variable(Var::new(0.0).bounds(1.0, -1.0)).map(|_| ())
    ));
    assert!(invalid(
        opti.variable(Var::new(5.0).upper(1.0).freeze()).map(|_| ())
    ));
    assert!(invalid(opti.parameter(f64::NAN).map(|_| ())));
    assert!(matches!(
        opti.variable(Var::vector(2, 0.0)),
        Err(Error::Shape { .. })
    ));
    // Nothing was added by the failed calls.
    assert_eq!(opti.n_variables(), 0);
    assert!(invalid(opti.solve(&SolveOptions::default()).map(|_| ())));

    let x = opti.variable(Var::new(0.0)).unwrap();
    assert!(invalid(opti.minimize_scaled(x * x, 0.0)));
    assert!(invalid(opti.maximize_scaled(x, f64::NAN)));
    assert!(invalid(opti.subject_to(Constraint::le(x, 1.0).scaled(0.0))));
    assert!(invalid(opti.subject_to(Constraint::between(1.0, x, 0.0))));
    assert!(invalid(opti.subject_to_eq(x, f64::NAN)));
    assert_eq!(opti.n_constraints(), 0);
}

#[test]
fn solver_statistics() {
    let mut opti = Opti::new();
    let x = opti.variable(Var::new(3.0)).unwrap();
    opti.minimize(x * x);
    let sol = solve(&opti);
    assert_eq!(sol.stats().return_status, "Solve_Succeeded");
    assert!(sol.stats().success);
    assert!(sol.iterations().is_some_and(|n| n >= 1));
    assert!(sol.n_function_evals().is_some_and(|n| n >= 1));
}

#[test]
fn infeasible_problem_returns_solve_error_with_stats() {
    let mut opti = Opti::new();
    let x = opti.variable(Var::new(0.0)).unwrap();
    opti.subject_to_ge(x, 1.0).unwrap();
    opti.subject_to_le(x, -1.0).unwrap();
    opti.minimize(x * x);
    match opti.solve(&SolveOptions::default()) {
        Err(Error::Solve(stats)) => {
            assert!(!stats.success);
            assert_eq!(stats.return_status, "Infeasible_Problem_Detected");
            assert!(stats.iterations.is_some());
        }
        other => panic!("expected a solve error, got {other:?}"),
    }
}

#[test]
fn iteration_limit_returns_solve_error() {
    let mut opti = Opti::new();
    let x = opti.variable(Var::new(-1.0)).unwrap();
    let y = opti.variable(Var::new(-1.0)).unwrap();
    opti.minimize(rosenbrock(x, y));
    let options = SolveOptions {
        max_iter: 2,
        ..SolveOptions::default()
    };
    match opti.solve(&options) {
        Err(Error::Solve(stats)) => {
            assert_eq!(stats.return_status, "Maximum_Iterations_Exceeded");
            assert_eq!(stats.iterations, Some(2));
        }
        other => panic!("expected a solve error, got {other:?}"),
    }
    // The same problem still solves with the default limit.
    assert_near(solve(&opti).value(x).unwrap(), 1.0, 1e-6);
}

#[test]
fn traced_function_as_constraint() {
    let circle = Function::trace("circle", &[("x", 1), ("y", 1)], &["r2"], |a| {
        vec![vec![a[0][0] * a[0][0] + a[1][0] * a[1][0]]]
    })
    .unwrap();
    assert_near(
        circle.eval(&[&[3.0], &[4.0]]).unwrap()[0][(0, 0)],
        25.0,
        0.0,
    );

    let mut opti = Opti::new();
    let x = opti.variable(Var::new(0.5)).unwrap();
    let y = opti.variable(Var::new(0.5)).unwrap();
    let r2 = circle.call(&[&[x], &[y]]).unwrap()[0][0];
    opti.subject_to_le(r2, 1.0).unwrap();
    opti.minimize(-x - y);
    let sol = solve(&opti);
    assert_near(sol.value(x).unwrap(), 0.5_f64.sqrt(), 1e-6);
    assert_near(sol.value(y).unwrap(), 0.5_f64.sqrt(), 1e-6);
}

#[test]
fn objective_at_solution_matches_native_evaluation() {
    // The same generic code, evaluated natively at the solved point, gives
    // the value IPOPT reports.
    fn objective<T: Scalar>(x: T, y: T) -> T {
        (x * x + y * y) + (x - y).sin()
    }
    let mut opti = Opti::new();
    let x = opti.variable(Var::new(0.3)).unwrap();
    let y = opti.variable(Var::new(-0.2)).unwrap();
    opti.subject_to_eq(x + y, 1.0).unwrap();
    opti.minimize(objective(x, y));
    let sol = solve(&opti);
    let (xs, ys) = (sol.value(x).unwrap(), sol.value(y).unwrap());
    assert_near(sol.objective(), objective(xs, ys), 1e-12);
    assert_near(
        sol.value(objective(x, y)).unwrap(),
        objective(xs, ys),
        1e-12,
    );
}

#[test]
fn warm_start_from_a_previous_solution_takes_fewer_iterations() {
    let build = |x0: f64, y0: f64| {
        let mut opti = Opti::new();
        let x = opti.variable(Var::new(x0)).unwrap();
        let y = opti.variable(Var::new(y0)).unwrap();
        opti.minimize(rosenbrock(x, y));
        (opti, x, y)
    };
    let (cold, x, y) = build(0.0, 0.0);
    let sol = solve(&cold);
    let (xs, ys) = (sol.value(x).unwrap(), sol.value(y).unwrap());
    let cold_iterations = sol.iterations().unwrap();
    drop(cold);

    let (warm, _, _) = build(xs, ys);
    let warm_iterations = solve(&warm).iterations().unwrap();
    assert!(warm_iterations < cold_iterations);
    assert!(warm_iterations < 5, "{warm_iterations} iterations");
}

#[test]
fn beam_deflection_matches_analytic_profile() {
    // Euler-Bernoulli cantilever under uniform load, discretized with the
    // trapezoidal rule (metis examples/optimization/beam_deflection.cpp).
    let (nodes, length, stiffness, load) = (20_u32, 5.0, 1.1e4, 110.0);
    let dx = length / f64::from(nodes - 1);
    let n = nodes as usize;
    let mut opti = Opti::new();
    let shear = opti.variables(Var::vector(n, 0.0)).unwrap();
    let moment = opti.variables(Var::vector(n, 0.0)).unwrap();
    let slope = opti.variables(Var::vector(n, 0.0)).unwrap();
    let deflection = opti.variables(Var::vector(n, 0.0)).unwrap();
    for i in 0..n - 1 {
        let j = i + 1;
        let half = 0.5 * dx;
        opti.subject_to_eq(shear[i], shear[j] + load * dx).unwrap();
        opti.subject_to_eq(moment[i], moment[j] + (shear[i] + shear[j]) * half)
            .unwrap();
        opti.subject_to_eq(
            slope[j],
            slope[i] + (moment[i] + moment[j]) * (half / stiffness),
        )
        .unwrap();
        opti.subject_to_eq(deflection[j], deflection[i] + (slope[i] + slope[j]) * half)
            .unwrap();
    }
    opti.subject_to_eq(shear[n - 1], 0.0).unwrap();
    opti.subject_to_eq(moment[n - 1], 0.0).unwrap();
    opti.subject_to_eq(slope[0], 0.0).unwrap();
    opti.subject_to_eq(deflection[0], 0.0).unwrap();
    opti.minimize(deflection[n - 1]);
    let sol = opti
        .solve(&SolveOptions {
            max_iter: 100,
            ..SolveOptions::default()
        })
        .unwrap();
    let solved = sol.values(&deflection).unwrap();
    for (node, w) in (0..nodes).zip(solved) {
        let x = dx * f64::from(node);
        let exact =
            load / (24.0 * stiffness) * x * x * (x * x - 4.0 * length * x + 6.0 * length * length);
        // Within 0.2 cm, the GPkit benchmark tolerance used by Metis.
        assert_near(w, exact, 2e-3);
    }
}

#[test]
#[should_panic(expected = "another trace")]
fn symbols_of_another_opti_are_rejected() {
    let mut first = Opti::new();
    let x = first.variable(Var::new(0.0)).unwrap();
    let mut second = Opti::new();
    second.minimize(x);
}

#[test]
fn trace_inside_problem_code_leaves_opti_usable() {
    let mut opti = Opti::new();
    let x = opti.variable(Var::new(0.0)).unwrap();
    // A nested trace gets its own frame and pops it again.
    let square =
        Function::trace("sq", &[("a", 1)], &["b"], |a| vec![vec![a[0][0] * a[0][0]]]).unwrap();
    let sq = square.call(&[&[x - 2.0]]).unwrap()[0][0];
    opti.minimize(sq);
    assert_near(solve(&opti).value(x).unwrap(), 2.0, 1e-6);
}

#[test]
fn optis_dropped_out_of_order_leave_the_newest_usable() {
    let older = Opti::new();
    let mut newer = Opti::new();
    drop(older);
    let x = newer.variable(Var::new(1.0)).unwrap();
    newer.minimize((x - 4.0).powi(2));
    assert_near(solve(&newer).value(x).unwrap(), 4.0, 1e-6);
}
