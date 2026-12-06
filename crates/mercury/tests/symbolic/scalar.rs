//! The write-once contract: every `Scalar` operation gives the same value
//! natively and through a traced CasADi function, and its CasADi derivative
//! matches finite differences where it is smooth.

#![allow(clippy::float_cmp)] // Edge cases must agree bit for bit.

use mercury::testing::{Model, Options, Tolerance, verify_differentiable, verify_dual_mode};
use mercury::{Function, Real, Scalar, model};

const UNARY: [&[f64]; 7] = [&[-2.5], &[-1.0], &[-0.0], &[0.0], &[0.4], &[1.0], &[3.75]];
/// Away from kinks, jumps and domain edges of every unary case.
const UNARY_SMOOTH: [&[f64]; 4] = [&[-0.9], &[-0.3], &[0.4], &[0.8]];
const BINARY_AXIS: [f64; 5] = [-2.0, -0.5, 0.0, 0.5, 2.0];
/// Away from `a == b`, `b == 0` and the clamp bounds.
const BINARY_SMOOTH: [&[f64]; 4] = [&[-1.3, 0.7], &[0.6, -0.4], &[1.7, 2.2], &[2.5, 1.1]];

/// Native and traced agree to rounding: `1e-14` absolute and relative.
fn exact() -> Options {
    Options {
        values: Tolerance {
            abs: 1e-14,
            rel: 1e-14,
        },
        ..Options::default()
    }
}

fn check(name: &str, m: &impl Model, points: &[&[f64]], smooth: &[&[f64]]) {
    if let Err(failure) = verify_dual_mode(m, points, &exact()) {
        panic!("{name}: {failure}");
    }
    if let Err(failure) = verify_differentiable(m, smooth, &exact()) {
        panic!("{name}: {failure}");
    }
}

#[test]
fn unary_operations() {
    macro_rules! unary {
        ($($name:literal: |$x:ident| $body:expr),* $(,)?) => {$(
            check($name, &model!(|$x| vec![$body]), &UNARY, &UNARY_SMOOTH);
        )*};
    }
    unary! {
        "sin": |x| x[0].sin(),
        "cos": |x| x[0].cos(),
        "tan": |x| x[0].tan(),
        "asin": |x| (x[0] * 0.3).asin(),
        "acos": |x| (x[0] * 0.3).acos(),
        "atan": |x| x[0].atan(),
        "sinh": |x| x[0].sinh(),
        "cosh": |x| x[0].cosh(),
        "tanh": |x| x[0].tanh(),
        "asinh": |x| x[0].asinh(),
        "acosh": |x| (x[0].abs() + 1.0).acosh(),
        "atanh": |x| (x[0] * 0.3).atanh(),
        "exp": |x| x[0].exp(),
        "exp2": |x| x[0].exp2(),
        "exp_m1": |x| x[0].exp_m1(),
        "ln": |x| x[0].abs().ln(),
        "ln_1p": |x| x[0].ln_1p(),
        "log2": |x| x[0].abs().log2(),
        "log10": |x| x[0].abs().log10(),
        "sqrt": |x| x[0].abs().sqrt(),
        "cbrt": |x| x[0].cbrt(),
        "square": |x| x[0].square(),
        "abs": |x| x[0].abs(),
        "sign": |x| x[0].sign(),
        "floor": |x| x[0].floor(),
        "ceil": |x| x[0].ceil(),
        "round": |x| x[0].round(),
        "trunc": |x| x[0].trunc(),
        "powi3": |x| x[0].powi(3),
        "powi-2": |x| x[0].powi(-2),
        "neg": |x| -x[0],
        "affine": |x| x[0] * 2.0 - 1.0 / 3.0,
    }
}

#[test]
fn binary_operations() {
    let grid: Vec<[f64; 2]> = BINARY_AXIS
        .iter()
        .flat_map(|&a| BINARY_AXIS.iter().map(move |&b| [a, b]))
        .collect();
    let grid: Vec<&[f64]> = grid.iter().map(<[f64; 2]>::as_slice).collect();
    macro_rules! binary {
        ($($name:literal: |$x:ident| $body:expr),* $(,)?) => {$(
            check($name, &model!(|$x| vec![$body]), &grid, &BINARY_SMOOTH);
        )*};
    }
    binary! {
        "add": |x| x[0] + x[1],
        "sub": |x| x[0] - x[1],
        "mul": |x| x[0] * x[1],
        "div": |x| x[0] / x[1],
        "rem": |x| x[0] % x[1],
        "rem_f64": |x| x[0] % 0.75 + T::from(1.25) % x[1],
        "copysign": |x| x[0].copysign(x[1]),
        "atan2": |x| x[0].atan2(x[1]),
        "powf": |x| x[0].abs().powf(x[1]),
        "hypot": |x| x[0].hypot(x[1]),
        "min": |x| x[0].min(x[1]),
        "max": |x| x[0].max(x[1]),
        "lt": |x| mercury::lt(x[0], x[1]),
        "le": |x| mercury::le(x[0], x[1]),
        "gt": |x| mercury::gt(x[0], x[1]),
        "ge": |x| mercury::ge(x[0], x[1]),
        "eq": |x| mercury::eq(x[0], x[1]),
        "ne": |x| mercury::ne(x[0], x[1]),
        "and": |x| mercury::and(x[0], x[1]),
        "or": |x| mercury::or(x[0], x[1]),
        "if_else": |x| mercury::if_else(mercury::lt(x[0], x[1]), x[0] * x[1], x[0] - x[1]),
        "clamp": |x| mercury::clamp(x[0], x[1], x[1] + 1.0),
    }
}

#[test]
fn nan_propagation_matches_native() {
    let m = model!(|x| vec![
        x[0].sign(),
        x[0].min(T::from(1.0)),
        mercury::if_else(x[0], T::from(1.0), T::from(2.0)),
    ]);
    if let Err(failure) = verify_dual_mode(&m, &[&[f64::NAN]], &exact()) {
        panic!("{failure}");
    }
}

/// Inputs where C's rounding, remainder and sign rules are easy to get wrong.
const EDGES: [f64; 18] = [
    f64::NAN,
    f64::NEG_INFINITY,
    -4_503_599_627_370_497.0,
    -2.5,
    -1.5,
    -0.5,
    -0.499_999_999_999_999_94,
    -1e-300,
    -0.0,
    0.0,
    1e-300,
    0.499_999_999_999_999_94,
    0.5,
    1.5,
    2.5,
    7.25,
    4_503_599_627_370_497.0,
    f64::INFINITY,
];

/// Every operation that CasADi computes with the C library function of the
/// same name, or that is exact, so native, VM and compiled code agree bit
/// for bit, including the sign of zero.
fn exact_ops<T: Scalar>(x: T, y: T) -> Vec<T> {
    vec![
        x.round(),
        x.trunc(),
        x.floor(),
        x.ceil(),
        x.copysign(y),
        x % y,
        x.square(),
        x.exp_m1(),
        x.ln_1p(),
        x.abs(),
        x.sign(),
    ]
}

/// Operations CasADi builds from other nodes: equal to a few ulp, with the
/// same NaN, ±0 and ±∞ results.
fn derived_ops<T: Scalar>(x: T) -> Vec<T> {
    vec![x.exp2(), x.log2(), x.cbrt()]
}

fn same_class(a: f64, b: f64) -> bool {
    (a.is_nan() && b.is_nan())
        || (a.is_infinite() && a == b)
        || (a == 0.0 && b == 0.0 && a.is_sign_negative() == b.is_sign_negative())
        || (a.is_finite() && b.is_finite() && a != 0.0 && b != 0.0)
}

/// Native, CasADi's VM and compiled C on the edge table: exact operations
/// bit for bit, derived ones to 4 ulp with the same special values.
#[test]
fn edge_cases_agree_natively_on_the_vm_and_compiled() {
    let f = Function::trace("edges", &[("x", 1), ("y", 1)], &["exact", "derived"], |a| {
        vec![exact_ops(a[0][0], a[1][0]), derived_ops(a[0][0])]
    })
    .unwrap();
    let mut compiled = f.compile().unwrap();
    for &x in &EDGES {
        for &y in &EDGES {
            let native = [exact_ops(x, y), derived_ops(x)];
            let vm = f.eval(&[&[x], &[y]]).unwrap();
            let cc = compiled.eval(&[&[x], &[y]]).unwrap();
            for (lane, out) in [("vm", &vm), ("compiled", &cc)] {
                for (i, (&n, &t)) in native[0].iter().zip(out[0].as_slice()).enumerate() {
                    assert!(
                        n.to_bits() == t.to_bits() || (n.is_nan() && t.is_nan()),
                        "exact op {i} at ({x:?}, {y:?}): native {n:?}, {lane} {t:?}"
                    );
                }
                for (i, (&n, &t)) in native[1].iter().zip(out[1].as_slice()).enumerate() {
                    assert!(
                        same_class(n, t)
                            && (!n.is_finite() || (n - t).abs() <= 4.0 * f64::EPSILON * n.abs()),
                        "derived op {i} at {x:?}: native {n:?}, {lane} {t:?}"
                    );
                }
            }
        }
    }
}

/// Analytic answers the Metis tests pin down, on the traced lane.
#[test]
fn analytic_values() {
    let f = Function::trace("vals", &[("x", 1)], &["y"], |a| {
        let x = a[0][0];
        vec![vec![
            x.exp2(),
            x.log2(),
            x.cbrt(),
            x.round(),
            x.trunc(),
            x.square(),
            x % 3.0,
            x.copysign(mercury::Sym::from(-1.0)),
        ]]
    })
    .unwrap();
    let y = f.eval(&[&[8.0]]).unwrap();
    let want = [256.0, 3.0, 2.0, 8.0, 8.0, 64.0, 2.0, -8.0];
    for (i, (&got, &w)) in y[0].as_slice().iter().zip(&want).enumerate() {
        assert!(
            (got - w).abs() <= 4.0 * f64::EPSILON * w.abs(),
            "output {i}: {got} vs {w}"
        );
    }
    let y = f.eval(&[&[-2.7]]).unwrap();
    assert_eq!(y[0].as_slice()[3..5], [-3.0, -2.0]);
    assert_eq!(y[0].as_slice()[6], -2.7 % 3.0);
}
