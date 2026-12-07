//! `Opti::analyze_scaling`: magnitudes at the initial guess, flagged issues
//! and suggested scales. Ports the scaling tests of metis
//! `tests/optimization/test_opti.cpp`.
#![allow(clippy::float_cmp)] // The expected values are exact in floating point.

use mercury::opti::{
    Constraint, Opti, ScalingKind, ScalingLevel, ScalingOptions, ScalingReport, SolveOptions, Var,
};
use mercury::{Error, Float, Sym};

fn analyze(opti: &Opti) -> ScalingReport {
    opti.analyze_scaling(&ScalingOptions::default()).unwrap()
}

fn kinds(report: &ScalingReport) -> Vec<ScalingKind> {
    report.issues.iter().map(|i| i.kind).collect()
}

#[test]
fn default_variable_scale_uses_finite_bounds() {
    let mut opti = Opti::new();
    let x = opti.variable(Var::new(0.0).bounds(-1e6, 1e6)).unwrap();
    opti.minimize((x - 2.0) * (x - 2.0));
    let report = analyze(&opti);
    assert_eq!(report.variables.len(), 1);
    let v = &report.variables[0];
    assert_eq!(v.scale, 1e6);
    assert_eq!(v.suggested_scale, 1e6);
    assert_eq!(v.normalized_init_abs_max(), 0.0);
    assert_eq!((v.lower_bound, v.upper_bound), (Some(-1e6), Some(1e6)));
    assert!(!v.user_supplied_scale);
}

#[test]
fn explicit_objective_and_constraint_scaling() {
    let mut opti = Opti::new();
    let x = opti.variable(Var::new(0.0)).unwrap();
    opti.subject_to(Constraint::eq(x, 1e6).scaled(1e6)).unwrap();
    opti.minimize_scaled((x - 1e6) * (x - 1e6), 1e12).unwrap();
    let report = analyze(&opti);

    let o = report.objective.unwrap();
    assert!(o.user_supplied_scale && !o.maximize);
    assert_eq!(o.scale, 1e12);
    assert_eq!(o.value_at_initial, 1e12);
    assert_eq!(o.normalized_value, 1.0);
    assert_eq!(report.constraints.len(), 1);
    let c = report.constraints[0];
    assert_eq!(c.scale, 1e6);
    assert_eq!(c.normalized_magnitude, 1.0);
    assert_eq!(c.normalized_violation, 1.0);
    assert!(c.is_equality());
    assert!(!report.has_issues(), "{report}");

    let sol = opti.solve(&SolveOptions::default()).unwrap();
    assert!((sol.value(x).unwrap() - 1e6).abs() < 1e-3);
}

/// Bounds of -0.0 and 0.0 are one bound, so the row is an equality.
#[test]
fn signed_zero_bounds_are_an_equality() {
    let mut opti = Opti::new();
    let y = opti.variable(Var::new(0.0)).unwrap();
    opti.subject_to(Constraint::between(-0.0, y, 0.0)).unwrap();
    assert!(analyze(&opti).constraints[0].is_equality());
}

#[test]
fn large_unscaled_objective_and_constraint_are_flagged() {
    let mut opti = Opti::new();
    let x = opti.variable(Var::new(0.0)).unwrap();
    opti.subject_to_eq(x, 1e6).unwrap();
    opti.minimize((x - 1e6) * (x - 1e6));
    let report = analyze(&opti);
    assert!(kinds(&report).contains(&ScalingKind::Constraint));
    assert!(kinds(&report).contains(&ScalingKind::Objective));

    let objective = &report.issues[report.issues.len() - 2];
    assert_eq!(objective.kind, ScalingKind::Objective);
    assert_eq!(objective.level, ScalingLevel::Critical);
    assert_eq!(objective.suggested_scale, 1e12);
    let constraint = report.issues.last().unwrap();
    assert_eq!(
        (constraint.index, constraint.level),
        (Some(0), ScalingLevel::Warning)
    );
    assert_eq!(constraint.suggested_scale, 1e6);
    assert!(report.has_critical());
}

#[test]
fn tiny_variable_and_scale_span_are_flagged() {
    let mut opti = Opti::new();
    let x = opti.variable(Var::new(1e-9).scale(1e4)).unwrap();
    let y = opti.variable(Var::new(1.0).scale(1e-3)).unwrap();
    opti.minimize((x - 1.0) * (x - 1.0) + (y - 1.0) * (y - 1.0));
    let report = analyze(&opti);
    let variable = &report.issues[0];
    assert_eq!(
        (variable.kind, variable.index, variable.level),
        (ScalingKind::Variable, Some(0), ScalingLevel::Warning)
    );
    assert!(kinds(&report).contains(&ScalingKind::Summary));
    assert!((report.summary.variable_scale_ratio - 1e7).abs() < 1e-3);
    assert_eq!(report.summary.min_variable_scale, 1e-3);
    assert_eq!(report.summary.max_variable_scale, 1e4);
}

/// min (x/1e4 - 3)² - ln y with x ∈ [0, 1e5], y ∈ [0, 1], x/1e5 + y <= 1.2,
/// starting from x = 5e4 under the variable scale `scale`.
fn barrier_problem(scale: f64) -> (Opti, Sym) {
    let mut opti = Opti::new();
    let x = opti
        .variable(Var::new(5e4).scale(scale).bounds(0.0, 1e5))
        .unwrap();
    let y = opti.variable(Var::new(0.5).bounds(0.0, 1.0)).unwrap();
    opti.subject_to_le(x / 1e5 + y, 1.2).unwrap();
    opti.minimize((x / 1e4 - 3.0) * (x / 1e4 - 3.0) - y.ln());
    (opti, x)
}

#[test]
fn applying_the_suggested_scale_reduces_iterations() {
    let (bad, x_bad) = barrier_problem(1e-2);
    let report = analyze(&bad);
    assert_eq!(report.issues.len(), 1, "{report}");
    let issue = &report.issues[0];
    assert_eq!(
        (issue.kind, issue.index, issue.level),
        (ScalingKind::Variable, Some(0), ScalingLevel::Critical)
    );
    assert_eq!(issue.normalized_magnitude, 5e6);
    assert_eq!(issue.suggested_scale, 1e5);

    let suggested = issue.suggested_scale;
    let bad_sol = bad.solve(&SolveOptions::default()).unwrap();
    let (before, x_before) = (bad_sol.iterations().unwrap(), bad_sol.value(x_bad).unwrap());
    drop((bad_sol, bad));

    let (good, x_good) = barrier_problem(suggested);
    assert!(!analyze(&good).has_issues());
    let good_sol = good.solve(&SolveOptions::default()).unwrap();
    // The PR records the measured counts.
    let after = good_sol.iterations().unwrap();
    assert!(
        after < before,
        "{after} iterations after rescaling, {before} before"
    );
    // Both reach the same optimum.
    assert!((x_before - good_sol.value(x_good).unwrap()).abs() < 1e-3);
}

#[test]
fn values_use_current_parameters_and_the_callers_units() {
    let mut opti = Opti::new();
    let k = opti.parameter(2.0).unwrap();
    let x = opti.variable(Var::new(3.0).scale(10.0)).unwrap();
    opti.subject_to(Constraint::le(x * k, 100.0).scaled(4.0))
        .unwrap();
    opti.maximize(x * k);
    let report = analyze(&opti);
    let o = report.objective.unwrap();
    assert!(o.maximize);
    assert_eq!(o.value_at_initial, 6.0);
    let c = report.constraints[0];
    assert_eq!(c.value_at_initial, 6.0);
    assert_eq!(c.upper_bound, Some(100.0));
    assert_eq!(c.lower_bound, None);
    assert_eq!(c.normalized_magnitude, 25.0);
    assert_eq!(c.normalized_violation, 0.0);
    assert_eq!(report.summary.jacobian_nnz, 1);
    assert_eq!(report.summary.jacobian_density, 1.0);

    opti.set_value(k, 50.0).unwrap();
    let c = analyze(&opti).constraints[0];
    assert_eq!(c.value_at_initial, 150.0);
    assert_eq!(c.normalized_violation, 12.5);
}

#[test]
fn frozen_variables_are_not_listed() {
    let mut opti = Opti::new();
    let _ = opti.variable(Var::new(1e9).freeze()).unwrap();
    let y = opti.variable(Var::new(1.0)).unwrap();
    opti.minimize(y * y);
    let report = analyze(&opti);
    assert_eq!(report.summary.variable_blocks, 1);
    assert_eq!(report.variables[0].category, "Uncategorized");
}

#[test]
fn empty_problem_and_display() {
    let opti = Opti::new();
    let report = analyze(&opti);
    assert_eq!(report.objective, None);
    assert_eq!(report.summary.variable_scale_ratio, 1.0);
    assert_eq!(report.to_string().lines().last(), Some("no scaling issues"));

    let (bad, _) = barrier_problem(1e-2);
    let text = analyze(&bad).to_string();
    assert!(text.contains("CRITICAL variable[0]"), "{text}");
    assert!(text.contains("suggested scale 1.000e5"), "{text}");
}

#[test]
fn invalid_thresholds_are_errors() {
    let opti = Opti::new();
    for options in [
        ScalingOptions {
            normalized_high_warn: 0.0,
            ..ScalingOptions::default()
        },
        ScalingOptions {
            normalized_low_warn: f64::NAN,
            ..ScalingOptions::default()
        },
        ScalingOptions {
            normalized_high_critical: 10.0,
            ..ScalingOptions::default()
        },
    ] {
        assert!(matches!(
            opti.analyze_scaling(&options),
            Err(Error::Invalid(_))
        ));
    }
}
