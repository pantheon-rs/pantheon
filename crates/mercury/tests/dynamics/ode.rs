//! Differentiable ODE solves through CasADi's integrators, after Metis
//! `solve_ivp_symbolic`/`solve_ivp_expr`: values and sensitivities against
//! the analytic solution of a linear system and finite differences.

#![allow(clippy::many_single_char_names, clippy::similar_names)] // Names as in the math.

use mercury::testing::{Model, Options, Tolerance, assert_differentiable};
use mercury::{Error, Float, Function, OdeOptions, OdeSolver};

/// `q' = v`, `v' = -k q`.
fn oscillator() -> Function {
    Function::trace("osc", &[("t", 1), ("x", 2), ("k", 1)], &["xdot"], |a| {
        let (x, k) = (&a[1], a[2][0]);
        vec![vec![x[1], -k * x[0]]]
    })
    .unwrap()
}

const GRID: [f64; 3] = [0.5, 1.0, 2.0];
const X0: [f64; 2] = [0.7, -0.3];
const K: [f64; 1] = [2.5];

/// The state at `t` and its derivatives with respect to `(a, b, k)`.
fn analytic(t: f64, [a, b]: [f64; 2], k: f64) -> ([f64; 2], [[f64; 3]; 2]) {
    let w = k.sqrt();
    let (s, c) = (w * t).sin_cos();
    let q = a * c + b / w * s;
    let v = -a * w * s + b * c;
    let dq_dw = -a * t * s + b * (t * c / w - s / (w * w));
    let dv_dw = -a * s - a * w * t * c - b * t * s;
    let dw_dk = 0.5 / w;
    (
        [q, v],
        [[c, s / w, dq_dw * dw_dk], [-w * s, c, dv_dw * dw_dk]],
    )
}

fn close(got: f64, want: f64, tol: f64) {
    assert!((got - want).abs() <= tol, "{got} vs {want}");
}

#[test]
fn values_and_sensitivities_match_the_analytic_solution() {
    let solve =
        Function::integrator("solve", &oscillator(), 0.0, &GRID, &OdeOptions::default()).unwrap();
    assert_eq!(solve.input_names(), ["x0", "k"]);
    assert_eq!(solve.output_shape(0), (2, 3));
    let xs = solve.eval(&[&X0, &K]).unwrap().remove(0);
    let dx0 = solve
        .jacobian(0, 0)
        .unwrap()
        .eval(&[&X0, &K])
        .unwrap()
        .remove(0);
    let dk = solve
        .jacobian(0, 1)
        .unwrap()
        .eval(&[&X0, &K])
        .unwrap()
        .remove(0);
    for (j, &t) in GRID.iter().enumerate() {
        let (x, d) = analytic(t, X0, K[0]);
        for i in 0..2 {
            close(xs[(i, j)], x[i], 1e-8);
            // Row of element (i, j) in the column-major flattening.
            let row = j * 2 + i;
            close(dx0[(row, 0)], d[i][0], 1e-7);
            close(dx0[(row, 1)], d[i][1], 1e-7);
            close(dk[(row, 0)], d[i][2], 1e-7);
        }
    }
}

struct Solve(Function);

impl Model for Solve {
    fn eval<T: Float>(&self, v: &[T]) -> Vec<T> {
        self.0.call(&[&v[..2], &v[2..]]).unwrap().remove(0)
    }
}

#[test]
fn native_and_traced_agree_and_match_finite_differences() {
    let solve =
        Function::integrator("solve", &oscillator(), 0.0, &GRID, &OdeOptions::default()).unwrap();
    assert_differentiable(
        &Solve(solve),
        &[&[0.7, -0.3, 2.5], &[1.0, 0.5, 0.8]],
        &Options {
            values: Tolerance { abs: 0.0, rel: 0.0 },
            jacobian: Tolerance {
                abs: 1e-6,
                rel: 1e-5,
            },
            fd_step: 1e-5,
        },
    );
}

#[test]
fn every_solver_reaches_the_analytic_solution() {
    for (solver, tol) in [
        (OdeSolver::Cvodes, 1e-8),
        (OdeSolver::Idas, 1e-8),
        (OdeSolver::Rk { steps: 200 }, 1e-8),
        (
            OdeSolver::Collocation {
                steps: 50,
                degree: 4,
            },
            1e-8,
        ),
    ] {
        let options = OdeOptions {
            solver,
            ..OdeOptions::default()
        };
        let solve = Function::integrator("solve", &oscillator(), 0.0, &GRID, &options).unwrap();
        let xs = solve.eval(&[&X0, &K]).unwrap().remove(0);
        let dk = solve
            .jacobian(0, 1)
            .unwrap()
            .eval(&[&X0, &K])
            .unwrap()
            .remove(0);
        let (x, d) = analytic(2.0, X0, K[0]);
        close(xs[(0, 2)], x[0], tol);
        close(xs[(1, 2)], x[1], tol);
        close(dk[(4, 0)], d[0][2], 1e-6);
    }
}

#[test]
fn time_varying_dynamics_without_parameters() {
    // ẋ = t from x(1) = x0: x(t) = x0 + (t² - 1) / 2.
    let ramp = Function::trace("ramp", &[("t", 1), ("y", 1)], &["ydot"], |a| {
        vec![vec![a[0][0]]]
    })
    .unwrap();
    let solve = Function::integrator(
        "ramp_solve",
        &ramp,
        1.0,
        &[1.0, 2.0, 3.0],
        &OdeOptions::default(),
    )
    .unwrap();
    assert_eq!(solve.input_names(), ["y0", "p"]);
    let ys = solve.eval(&[&[0.25], &[]]).unwrap().remove(0);
    for (j, t) in [1.0_f64, 2.0, 3.0].iter().enumerate() {
        close(ys[(0, j)], 0.25 + (t * t - 1.0) / 2.0, 1e-8);
    }
}

#[test]
fn solves_compose_inside_a_trace() {
    let solve =
        Function::integrator("solve", &oscillator(), 0.0, &[1.0], &OdeOptions::default()).unwrap();
    // Energy-like output of the final state: e = q² k + v², conserved.
    let energy = Function::trace("energy", &[("x0", 2), ("k", 1)], &["e"], |a| {
        let x = solve.call(&[&a[0], &a[1]]).unwrap().remove(0);
        let k = a[1][0];
        vec![vec![x[0] * x[0] * k + x[1] * x[1]]]
    })
    .unwrap();
    let e = energy.eval(&[&X0, &K]).unwrap()[0][0];
    let e0 = X0[0] * X0[0] * K[0] + X0[1] * X0[1];
    close(e, e0, 1e-7);
    // Conserved, so de/dx0 = (2 q0 k, 2 v0).
    let g = energy
        .gradient(0, 0)
        .unwrap()
        .eval(&[&X0, &K])
        .unwrap()
        .remove(0);
    close(g[0], 2.0 * X0[0] * K[0], 1e-7);
    close(g[1], 2.0 * X0[1], 1e-7);
}

#[test]
fn solver_failure_is_an_error_not_a_partial_solution() {
    // ẋ = x² from x(0) = 1 blows up at t = 1.
    let blowup = Function::trace("blowup", &[("t", 1), ("x", 1)], &["xdot"], |a| {
        vec![vec![a[1][0] * a[1][0]]]
    })
    .unwrap();
    let solve =
        Function::integrator("b", &blowup, 0.0, &[0.5, 2.0], &OdeOptions::default()).unwrap();
    assert!(matches!(solve.eval(&[&[1.0], &[]]), Err(Error::Casadi(_))));
    // Before the blow-up it is fine: x(0.5) = 2.
    let short = Function::integrator("s", &blowup, 0.0, &[0.5], &OdeOptions::default()).unwrap();
    close(short.eval(&[&[1.0], &[]]).unwrap()[0][0], 2.0, 1e-7);
    // Integrators do not generate C.
    assert!(matches!(short.compile(), Err(Error::Compile(_))));
}

fn invalid(r: mercury::Result<Function>) {
    match r {
        Err(Error::Invalid(_)) => {}
        other => panic!("expected Error::Invalid, got {other:?}"),
    }
}

#[test]
fn rejects_bad_requests() {
    let f = oscillator();
    let o = OdeOptions::default();
    invalid(Function::integrator("s", &f, 0.0, &[], &o));
    invalid(Function::integrator("s", &f, 0.0, &[1.0, 1.0], &o));
    invalid(Function::integrator("s", &f, 0.0, &[2.0, 1.0], &o));
    invalid(Function::integrator("s", &f, 1.0, &[0.5], &o));
    invalid(Function::integrator("s", &f, 0.0, &[f64::NAN], &o));
    invalid(Function::integrator("not valid", &f, 0.0, &[1.0], &o));
    for solver in [
        OdeSolver::Rk { steps: 0 },
        OdeSolver::Collocation {
            steps: 1,
            degree: 0,
        },
    ] {
        invalid(Function::integrator(
            "s",
            &f,
            0.0,
            &[1.0],
            &OdeOptions { solver, ..o },
        ));
    }
    for (abstol, reltol) in [
        (1e-10, 0.0),
        (f64::INFINITY, 1e-10),
        (1e-10, f64::INFINITY),
        (1e-10, f64::NAN),
    ] {
        invalid(Function::integrator(
            "s",
            &f,
            0.0,
            &[1.0],
            &OdeOptions {
                abstol,
                reltol,
                ..o
            },
        ));
    }
    // Wrong signatures: a vector t, and ẋ shorter than x.
    let vector_t = Function::trace("d", &[("t", 2), ("x", 2)], &["xdot"], |a| {
        vec![a[1].clone()]
    })
    .unwrap();
    invalid(Function::integrator("s", &vector_t, 0.0, &[1.0], &o));
    let short = Function::trace("d", &[("t", 1), ("x", 2)], &["xdot"], |a| {
        vec![vec![a[1][0]]]
    })
    .unwrap();
    invalid(Function::integrator("s", &short, 0.0, &[1.0], &o));
    let one_input = Function::trace("d", &[("x", 2)], &["xdot"], |a| vec![a[0].clone()]).unwrap();
    invalid(Function::integrator("s", &one_input, 0.0, &[1.0], &o));
}
