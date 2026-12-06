//! Implicit functions, after Metis `test_rootfinding.cpp`
//! (`create_implicit_function`): solutions and their parameter Jacobians
//! against closed forms, `-G_x⁻¹ G_p` and finite differences, custom input
//! and output slots, use inside traces, and failures as errors.

#![allow(clippy::suspicious_operation_groupings)] // x² + a x - b is the model.

use mercury::root::{RootOptions, RootStrategy};
use mercury::testing::{Model, Options, assert_differentiable, assert_dual_mode};
use mercury::{Error, Function, ImplicitOptions, Real, Scalar};

fn close(a: f64, b: f64, tol: f64) -> bool {
    (a - b).abs() <= tol * b.abs().max(1.0)
}

fn quadratic(name: &str) -> Function {
    // G(x, a, b) = x² + a x - b.
    Function::trace(name, &[("x", 1), ("a", 1), ("b", 1)], &["r"], |v| {
        let (x, a, b) = (v[0][0], v[1][0], v[2][0]);
        vec![vec![x * x + a * x - b]]
    })
    .unwrap()
}

fn expect_quadratic_root(f: &Function) {
    // At (a, b) = (3, 4) the positive root is 1, dx/da = -x/(2x + a) = -0.2
    // and dx/db = 1/(2x + a) = 0.2.
    assert_eq!(f.n_in(), 2);
    assert_eq!(f.input_names(), ["a", "b"]);
    assert_eq!(f.output_names(), ["x"]);
    let x = f.eval(&[&[3.0], &[4.0]]).unwrap()[0][0];
    assert!(close(x, 1.0, 1e-10), "{x}");
    let da = f.jacobian(0, 0).unwrap().eval(&[&[3.0], &[4.0]]).unwrap()[0][0];
    let db = f.jacobian(0, 1).unwrap().eval(&[&[3.0], &[4.0]]).unwrap()[0][0];
    assert!(close(da, -0.2, 1e-10), "{da}");
    assert!(close(db, 0.2, 1e-10), "{db}");
}

#[test]
fn square_root_and_its_derivative() {
    let g = Function::trace("g", &[("x", 1), ("p", 1)], &["r"], |v| {
        vec![vec![v[0][0] * v[0][0] - v[1][0]]]
    })
    .unwrap();
    let f = Function::implicit("sqrt", &g, &[1.0], &ImplicitOptions::default()).unwrap();
    for p in [0.25, 4.0, 16.0, 1e4] {
        let x = f.eval(&[&[p]]).unwrap()[0][0];
        assert!(close(x, p.sqrt(), 1e-10), "{p}: {x}");
        let dx = f.jacobian(0, 0).unwrap().eval(&[&[p]]).unwrap()[0][0];
        assert!(close(dx, 0.5 / p.sqrt(), 1e-9), "{p}: {dx}");
    }
}

#[test]
fn several_parameters() {
    let f =
        Function::implicit("root", &quadratic("g"), &[1.0], &ImplicitOptions::default()).unwrap();
    expect_quadratic_root(&f);
}

#[test]
fn unknown_and_residual_in_other_slots() {
    // G(a, x, b) -> (a - b, x² + a x - b) and -> (x² + a x - b, a - b).
    for residual_output in [1, 0] {
        let g = Function::trace(
            "g",
            &[("a", 1), ("x", 1), ("b", 1)],
            &["first", "second"],
            |v| {
                let (a, x, b) = (v[0][0], v[1][0], v[2][0]);
                let residual = x * x + a * x - b;
                let aux = a - b;
                if residual_output == 1 {
                    vec![vec![aux], vec![residual]]
                } else {
                    vec![vec![residual], vec![aux]]
                }
            },
        )
        .unwrap();
        let options = ImplicitOptions {
            unknown_input: 1,
            residual_output,
            ..ImplicitOptions::default()
        };
        let f = Function::implicit("root", &g, &[1.0], &options).unwrap();
        expect_quadratic_root(&f);
    }
}

/// `G(x, p) = [x₀² + x₁² - p₀, x₀ x₁ - p₁]` with `x₀ > x₁ > 0`.
fn circle_hyperbola() -> Function {
    Function::trace("g", &[("x", 2), ("p", 2)], &["r"], |v| {
        let (x, p) = (&v[0], &v[1]);
        vec![vec![x[0] * x[0] + x[1] * x[1] - p[0], x[0] * x[1] - p[1]]]
    })
    .unwrap()
}

#[test]
#[allow(clippy::many_single_char_names)] // The 2x2 inverse entries.
fn vector_jacobian_is_the_implicit_function_theorem() {
    let f = Function::implicit(
        "xy",
        &circle_hyperbola(),
        &[2.0, 0.5],
        &ImplicitOptions::default(),
    )
    .unwrap();
    // x = (2, 1) solves p = (5, 2).
    let p = [5.0, 2.0];
    let x = f.eval(&[&p]).unwrap()[0].as_slice().to_vec();
    assert!(close(x[0], 2.0, 1e-10) && close(x[1], 1.0, 1e-10), "{x:?}");
    // G_x = [[2x₀, 2x₁], [x₁, x₀]], G_p = -I, so dx/dp = G_x⁻¹.
    let (a, b, c, d) = (2.0 * x[0], 2.0 * x[1], x[1], x[0]);
    let det = a.mul_add(d, -(b * c));
    let want = [d / det, -c / det, -b / det, a / det]; // column-major
    let jac = f.jacobian(0, 0).unwrap().eval(&[&p]).unwrap()[0].clone();
    for (got, want) in jac.as_slice().iter().zip(want) {
        assert!(close(*got, want, 1e-10), "{got} vs {want}");
    }
    // Central differences of the solve itself.
    let h = 1e-6;
    for j in 0..2 {
        let (mut up, mut down) = (p, p);
        up[j] += h;
        down[j] -= h;
        let xu = f.eval(&[&up]).unwrap()[0].as_slice().to_vec();
        let xd = f.eval(&[&down]).unwrap()[0].as_slice().to_vec();
        for i in 0..2 {
            let fd = (xu[i] - xd[i]) / (2.0 * h);
            assert!(
                close(fd, jac.as_slice()[j * 2 + i], 1e-7),
                "({i}, {j}): {fd}"
            );
        }
    }
}

#[test]
fn matrix_parameters_keep_their_shape() {
    // x solves A x = b - x³ (elementwise) for a 2x2 A.
    let g = Function::trace_shaped(
        "g",
        &[("A", (2, 2)), ("x", (2, 1)), ("b", (2, 1))],
        &[("r", (2, 1))],
        |v| {
            let (a, x, b) = (&v[0], &v[1], &v[2]);
            vec![
                (0..2)
                    .map(|i| a[i] * x[0] + a[i + 2] * x[1] + x[i] * x[i] * x[i] - b[i])
                    .collect(),
            ]
        },
    )
    .unwrap();
    let options = ImplicitOptions {
        unknown_input: 1,
        ..ImplicitOptions::default()
    };
    let f = Function::implicit("cubic", &g, &[0.0, 0.0], &options).unwrap();
    assert_eq!(f.input_shape(0), (2, 2));
    assert_eq!(f.input_shape(1), (2, 1));
    let a = [3.0, 0.5, 1.0, 4.0];
    // x = (1, -1): A x + x³ = (3 - 1 + 1, 0.5 - 4 - 1).
    let x = f.eval(&[&a, &[3.0, -4.5]]).unwrap()[0].as_slice().to_vec();
    assert!(close(x[0], 1.0, 1e-10) && close(x[1], -1.0, 1e-10), "{x:?}");
}

/// The implicit `x(p)` inside generic model code, composed with more
/// arithmetic on either side.
struct Composed(Function);

impl Model for Composed {
    fn eval<T: Scalar>(&self, v: &[T]) -> Vec<T> {
        let p = [v[0] * v[0] + 4.0, v[1].sin() * 0.5 + 1.0];
        let x = self.0.call(&[&p]).unwrap().remove(0);
        vec![x[0] * x[1], x[0] - v[0] * x[1]]
    }
}

#[test]
fn composes_inside_traces() {
    let f = Function::implicit(
        "xy",
        &circle_hyperbola(),
        &[2.0, 0.5],
        &ImplicitOptions::default(),
    )
    .unwrap();
    let points: [&[f64]; 2] = [&[1.0, 0.3], &[-0.5, 1.2]];
    let options = Options {
        values: mercury::testing::Tolerance {
            abs: 1e-10,
            rel: 1e-10,
        },
        ..Options::default()
    };
    let m = Composed(f);
    assert_dual_mode(&m, &points, &options);
    assert_differentiable(&m, &points, &options);
}

#[test]
#[allow(clippy::many_single_char_names)] // g, f, r, x, s: residual, solve, result.
fn failures_are_errors() {
    let g = Function::trace("g", &[("x", 1), ("p", 1)], &["r"], |v| {
        vec![vec![v[0][0] * v[0][0] + v[1][0]]]
    })
    .unwrap();
    let f = Function::implicit("none", &g, &[1.0], &ImplicitOptions::default()).unwrap();
    // x² + 1 = 0 has no real root; x² - 1 does, from x = 1.
    let r = f.eval(&[&[1.0]]);
    assert!(matches!(r, Err(Error::Casadi(_))), "{r:?}");
    assert!(close(f.eval(&[&[-1.0]]).unwrap()[0][0], 1.0, 1e-12));
    // Too few iterations for a far root.
    let short = ImplicitOptions {
        root: RootOptions {
            max_iter: 2,
            ..RootOptions::default()
        },
        ..ImplicitOptions::default()
    };
    let f = Function::implicit("short", &g, &[1.0], &short).unwrap();
    assert!(matches!(f.eval(&[&[-1e6]]), Err(Error::Casadi(_))));
    // CasADi would accept a NaN residual, or the NaN step from an infinite
    // Jacobian, as converged.
    let g = Function::trace("g", &[("x", 1), ("p", 1)], &["r"], |v| {
        vec![vec![v[0][0].sqrt() - v[1][0]]]
    })
    .unwrap();
    let from_zero =
        Function::implicit("from_zero", &g, &[0.0], &ImplicitOptions::default()).unwrap();
    let r = from_zero.eval(&[&[2.0]]);
    assert!(matches!(r, Err(Error::Casadi(_))), "{r:?}");
    let from_one = Function::implicit("from_one", &g, &[1.0], &ImplicitOptions::default()).unwrap();
    assert!(close(from_one.eval(&[&[2.0]]).unwrap()[0][0], 4.0, 1e-10));
    let g = Function::trace("g", &[("x", 1), ("p", 1)], &["r"], |v| {
        vec![vec![v[0][0] - v[1][0].sqrt()]]
    })
    .unwrap();
    let nan = Function::implicit("nan", &g, &[1.0], &ImplicitOptions::default()).unwrap();
    let r = nan.eval(&[&[-1.0]]);
    assert!(matches!(r, Err(Error::Casadi(_))), "{r:?}");
    // Finite residuals and Jacobians whose Newton steps are not finite:
    // an overflowing 2x2 solve gives a NaN step, a subnormal slope an
    // infinite one. Both are errors, never the guess and never a hang.
    let rotated = |s: f64| {
        let g = Function::trace("g", &[("x", 2), ("p", 2)], &["r"], |v| {
            let (x, p) = (&v[0], &v[1]);
            vec![vec![(x[0] + x[1]) * s - p[0], (x[1] - x[0]) * s - p[1]]]
        })
        .unwrap();
        Function::implicit("rotated", &g, &[0.0, 0.0], &ImplicitOptions::default()).unwrap()
    };
    // x = (0, 1) at s = 1 (the finite control) and at s = 1e308.
    let x = rotated(1.0).eval(&[&[1.0, 1.0]]).unwrap()[0]
        .as_slice()
        .to_vec();
    assert!(close(x[0], 0.0, 1e-12) && close(x[1], 1.0, 1e-12), "{x:?}");
    let r = rotated(1e308).eval(&[&[1e308, 1e308]]);
    assert!(matches!(r, Err(Error::Casadi(_))), "{r:?}");
    let g = Function::trace("g", &[("x", 1), ("p", 1)], &["r"], |v| {
        vec![vec![v[0][0] * 1e-310 + v[1][0]]]
    })
    .unwrap();
    let f = Function::implicit("subnormal", &g, &[0.0], &ImplicitOptions::default()).unwrap();
    let r = f.eval(&[&[1.0]]);
    assert!(matches!(r, Err(Error::Casadi(_))), "{r:?}");
    // No C code for the rootfinder.
    assert!(matches!(f.compile(), Err(Error::Compile(_))));
}

#[test]
fn invalid_problems_are_errors() {
    let invalid = |g: &Function, guess: &[f64], options: ImplicitOptions| {
        matches!(
            Function::implicit("f", g, guess, &options),
            Err(Error::Invalid(_))
        )
    };
    let g = quadratic("g");
    let default = ImplicitOptions::default();
    assert!(matches!(
        Function::implicit("not a name", &g, &[1.0], &default),
        Err(Error::Invalid(_))
    ));
    for options in [
        ImplicitOptions {
            unknown_input: 3,
            ..default
        },
        ImplicitOptions {
            residual_output: 1,
            ..default
        },
        ImplicitOptions {
            root: RootOptions {
                strategy: RootStrategy::QuasiNewtonBroyden,
                ..RootOptions::default()
            },
            ..default
        },
        ImplicitOptions {
            root: RootOptions {
                max_iter: usize::MAX,
                ..RootOptions::default()
            },
            ..default
        },
        ImplicitOptions {
            root: RootOptions {
                abstol: 0.0,
                ..RootOptions::default()
            },
            ..default
        },
    ] {
        assert!(invalid(&g, &[1.0], options), "{options:?}");
    }
    assert!(invalid(&g, &[1.0, 2.0], default));
    assert!(invalid(&g, &[f64::NAN], default));
    // A 2-vector unknown with a scalar residual, and a matrix unknown.
    let mismatched = Function::trace("g", &[("x", 2)], &["r"], |v| vec![vec![v[0][0]]]).unwrap();
    assert!(invalid(&mismatched, &[1.0, 1.0], default));
    let matrix = Function::trace_shaped("g", &[("x", (2, 2))], &[("r", (2, 2))], |v| {
        vec![v[0].clone()]
    })
    .unwrap();
    assert!(invalid(&matrix, &[0.0; 4], default));
}
