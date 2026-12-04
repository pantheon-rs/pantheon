//! The write-once contract: every `Scalar` operation gives the same value
//! natively and through a traced CasADi function, and its CasADi derivative
//! matches finite differences where it is smooth.

use mercury::model;
use mercury::testing::{Model, Options, Tolerance, verify_differentiable, verify_dual_mode};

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
        "ln": |x| x[0].abs().ln(),
        "log10": |x| x[0].abs().log10(),
        "sqrt": |x| x[0].abs().sqrt(),
        "abs": |x| x[0].abs(),
        "sign": |x| x[0].sign(),
        "floor": |x| x[0].floor(),
        "ceil": |x| x[0].ceil(),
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
