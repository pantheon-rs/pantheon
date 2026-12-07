//! Numeric root finding: the Metis problems, every strategy, the `Auto`
//! fallback stack and its report.

use mercury::root::{RootMethod, RootOptions, RootReport, RootSolver, RootStrategy, solve_root};
use mercury::{Error, Float, Function};

fn system(name: &str, n: usize, f: impl Fn(&[mercury::Sym]) -> Vec<mercury::Sym>) -> Function {
    Function::trace(name, &[("x", n)], &["f"], |a| vec![f(&a[0])]).unwrap()
}

fn rosenbrock() -> Function {
    system("rosenbrock", 2, |x| {
        vec![(x[1] - x[0] * x[0]) * 10.0, 1.0 - x[0]]
    })
}

/// Powell's badly scaled function: root near (1.098e-5, 9.106).
fn powell() -> Function {
    system("powell", 2, |x| {
        vec![
            x[0] * x[1] * 1e4 - 1.0,
            (-x[0]).exp() + (-x[1]).exp() - 1.0001,
        ]
    })
}

/// Steady state of Robertson's stiff kinetics in a stirred tank with feed
/// of pure species 1 at dilution rate 0.01: rate constants span 0.04 to
/// 3e7.
fn robertson<T: Float>(y: &[T]) -> Vec<T> {
    let k = 0.01;
    let r1 = y[0] * 0.04;
    let r2 = y[1] * y[1] * 3e7;
    let r3 = y[1] * y[2] * 1e4;
    vec![
        (T::from(1.0) - y[0]) * k - r1 + r3,
        r1 - r2 - r3 - y[1] * k,
        y[0] + y[1] + y[2] - 1.0,
    ]
}

fn solve(f: &Function, x0: &[f64], strategy: RootStrategy) -> RootReport {
    solve_root(
        f,
        x0,
        RootOptions {
            strategy,
            max_iter: 200,
            ..RootOptions::default()
        },
    )
    .unwrap_or_else(|e| panic!("{} with {strategy:?}: {e}", f.name()))
}

fn residual(f: &Function, x: &[f64]) -> f64 {
    f.eval(&[x]).unwrap()[0]
        .as_slice()
        .iter()
        .fold(0.0, |m, v: &f64| m.max(v.abs()))
}

#[test]
fn every_strategy_solves_the_metis_problems() {
    let chemistry = system("robertson", 3, robertson);
    let all = [
        RootStrategy::Auto,
        RootStrategy::TrustRegionNewton,
        RootStrategy::LineSearchNewton,
    ];
    // Full Newton steps from the pure feed overshoot the fast species by
    // orders of magnitude, and twelve halvings do not tame them: line
    // search alone fails there, the trust region does not.
    let cases: [(&Function, &[f64], &[RootStrategy]); 3] = [
        (&rosenbrock(), &[-1.2, 1.0], &all),
        (&powell(), &[0.0, 1.0], &all),
        (&chemistry, &[1.0, 0.0, 0.0], &all[..2]),
    ];
    for (f, x0, strategies) in cases {
        for &strategy in strategies {
            let report = solve(f, x0, strategy);
            assert!(report.converged && report.residual_norm <= 1e-10);
            assert!(residual(f, &report.x) <= 1e-10, "{} {strategy:?}", f.name());
        }
    }
    let x = solve(&rosenbrock(), &[-1.2, 1.0], RootStrategy::Auto).x;
    assert!((x[0] - 1.0).abs() < 1e-10 && (x[1] - 1.0).abs() < 1e-10);
    let x = solve(&powell(), &[0.0, 1.0], RootStrategy::Auto).x;
    assert!((x[0] / 1.0982e-5 - 1.0).abs() < 1e-4 && (x[1] / 9.1061 - 1.0).abs() < 1e-4);
    // The chemistry steady state conserves mass and stays physical.
    let y = solve(&chemistry, &[1.0, 0.0, 0.0], RootStrategy::Auto).x;
    assert!(y.iter().all(|&v| v >= 0.0) && (y.iter().sum::<f64>() - 1.0).abs() < 1e-12);
}

#[test]
fn broyden_and_pseudo_transient_alone() {
    // A Jacobian with eigenvalues of positive real part everywhere, as
    // pseudo-transient continuation (gradient flow on -F) needs.
    let mild = system("mild", 2, |x| {
        vec![
            x[0] + x[0] * x[0] * x[0] - 2.0,
            x[1] + x[1] * x[1] * x[1] * 0.5 - x[0],
        ]
    });
    for strategy in [
        RootStrategy::QuasiNewtonBroyden,
        RootStrategy::PseudoTransientContinuation,
    ] {
        // Superlinear Broyden steps fall below the default stall threshold
        // just before the residual tolerance; a finer threshold lets it
        // finish.
        let report = solve_root(
            &mild,
            &[3.0, -2.0],
            RootOptions {
                strategy,
                step_tol: 1e-14,
                ..RootOptions::default()
            },
        )
        .unwrap();
        assert!(residual(&mild, &report.x) <= 1e-10, "{strategy:?}");
        assert!((report.x[0] - 1.0).abs() < 1e-10);
        assert_eq!(report.stages.len(), 1);
    }
}

/// `atan(x) = 0` from `x0 = 2`: undamped Newton overshoots further every
/// step, while `Auto` converges.
#[test]
fn auto_recovers_where_plain_newton_diverges() {
    let mut x: f64 = 2.0;
    for _ in 0..6 {
        x -= x.atan() * (1.0 + x * x);
    }
    assert!(x.abs() > 1e6 || !x.is_finite(), "plain Newton: {x}");

    let f = system("atan", 1, |x| vec![x[0].atan()]);
    let report = solve(&f, &[2.0], RootStrategy::Auto);
    assert!(report.converged && report.x[0].abs() < 1e-10);
}

#[test]
fn auto_falls_through_stages_and_records_each() {
    // Damping this heavy makes the first trust-region step shorter than
    // the stall threshold, so line-search Newton takes over.
    let options = RootOptions {
        trust_region_initial_damping: 1e12,
        step_tol: 1e-6,
        ..RootOptions::default()
    };
    let report = solve_root(&rosenbrock(), &[-1.2, 1.0], options).unwrap();
    assert_eq!(report.stages.len(), 2);
    let [tr, ls] = &report.stages[..] else {
        unreachable!()
    };
    assert_eq!(tr.method, RootMethod::TrustRegionNewton);
    assert!(!tr.converged && tr.message.contains("stalled"));
    assert_eq!(ls.method, RootMethod::LineSearchNewton);
    assert!(ls.converged);
    assert_eq!(report.method, Some(RootMethod::LineSearchNewton));
    assert_eq!(report.iterations, tr.iterations + ls.iterations);

    // Without line search, Broyden is next.
    let report = solve_root(
        &rosenbrock(),
        &[-1.2, 1.0],
        RootOptions {
            line_search: false,
            ..options
        },
    )
    .unwrap();
    assert_eq!(report.stages[1].method, RootMethod::QuasiNewtonBroyden);
}

#[test]
fn no_root_is_an_error_carrying_the_report() {
    let f = system("no_root", 1, |x| vec![x[0] * x[0] + 1.0]);
    match solve_root(&f, &[3.0], RootOptions::default()) {
        Err(Error::NoConvergence(report)) => {
            assert!(!report.converged);
            assert!(report.iterations <= 50);
            assert!(!report.stages.is_empty() && report.stages.iter().all(|s| !s.converged));
            // The best iterate is the merit minimum at 0.
            assert!(report.x[0].abs() < 1e-2 && (report.residual_norm - 1.0).abs() < 1e-4);
            let text = Error::NoConvergence(report).to_string();
            assert!(text.contains("trust-region Newton"), "{text}");
        }
        other => panic!("{other:?}"),
    }
}

#[test]
fn already_a_root_takes_no_iterations() {
    let report = solve(&rosenbrock(), &[1.0, 1.0], RootStrategy::Auto);
    assert!(report.converged && report.iterations == 0 && report.method.is_none());
}

#[test]
fn bad_problems_and_options_are_errors() {
    let wide = Function::trace("wide", &[("x", 2)], &["f"], |a| {
        vec![vec![a[0][0], a[0][1], a[0][0] + a[0][1]]]
    })
    .unwrap();
    assert!(matches!(
        RootSolver::new(&wide, RootOptions::default()),
        Err(Error::Invalid(_))
    ));
    let two = Function::trace("two", &[("x", 1), ("p", 1)], &["f"], |a| {
        vec![vec![a[0][0] - a[1][0]]]
    })
    .unwrap();
    assert!(matches!(
        RootSolver::new(&two, RootOptions::default()),
        Err(Error::Invalid(_))
    ));
    let solver = RootSolver::new(&rosenbrock(), RootOptions::default()).unwrap();
    assert!(matches!(solver.solve(&[1.0]), Err(Error::Shape { .. })));
    let pole = system("pole", 1, |x| vec![1.0 / x[0]]);
    assert!(matches!(
        solve_root(&pole, &[0.0], RootOptions::default()),
        Err(Error::Invalid(_))
    ));
    for bad in [
        RootOptions {
            abstol: 0.0,
            ..RootOptions::default()
        },
        RootOptions {
            max_iter: 0,
            ..RootOptions::default()
        },
        RootOptions {
            line_search_contraction: 1.0,
            ..RootOptions::default()
        },
        RootOptions {
            trust_region_damping_increase: 1.0,
            ..RootOptions::default()
        },
        RootOptions {
            pseudo_transient_dt0: 2.0,
            pseudo_transient_dt_max: 1.0,
            ..RootOptions::default()
        },
    ] {
        assert!(matches!(
            RootSolver::new(&rosenbrock(), bad),
            Err(Error::Invalid(_))
        ));
    }
}
