//! The write-once contract: every `Scalar` operation gives the same value
//! natively and through a traced CasADi function.

#![allow(clippy::float_cmp)] // Bit-for-bit agreement is the property under test.

use mercury::{Function, Scalar, Sym};

type Unary = (&'static str, fn(f64) -> f64, fn(Sym) -> Sym);
type Binary = (&'static str, fn(f64, f64) -> f64, fn(Sym, Sym) -> Sym);

fn assert_close(what: &str, native: f64, traced: f64) {
    let ok = if native.is_nan() {
        traced.is_nan()
    } else if native.is_infinite() {
        native == traced
    } else {
        (native - traced).abs() <= 1e-14 * native.abs().max(1.0)
    };
    assert!(ok, "{what}: native {native} vs traced {traced}");
}

#[test]
fn unary_operations_match_native() {
    let ops: Vec<Unary> = vec![
        ("sin", |x| x.sin(), |x| x.sin()),
        ("cos", |x| x.cos(), |x| x.cos()),
        ("tan", |x| x.tan(), |x| x.tan()),
        ("asin", |x| Scalar::asin(x * 0.3), |x| (x * 0.3).asin()),
        ("acos", |x| Scalar::acos(x * 0.3), |x| (x * 0.3).acos()),
        ("atan", |x| x.atan(), |x| x.atan()),
        ("sinh", |x| x.sinh(), |x| x.sinh()),
        ("cosh", |x| x.cosh(), |x| x.cosh()),
        ("tanh", |x| x.tanh(), |x| x.tanh()),
        ("asinh", |x| x.asinh(), |x| x.asinh()),
        (
            "acosh",
            |x| Scalar::acosh(x.abs() + 1.0),
            |x| (x.abs() + 1.0).acosh(),
        ),
        ("atanh", |x| Scalar::atanh(x * 0.3), |x| (x * 0.3).atanh()),
        ("exp", |x| x.exp(), |x| x.exp()),
        ("ln", |x| Scalar::ln(x.abs()), |x| x.abs().ln()),
        ("log10", |x| Scalar::log10(x.abs()), |x| x.abs().log10()),
        ("sqrt", |x| Scalar::sqrt(x.abs()), |x| x.abs().sqrt()),
        ("abs", |x| x.abs(), |x| x.abs()),
        ("sign", Scalar::sign, Scalar::sign),
        ("floor", |x| x.floor(), |x| x.floor()),
        ("ceil", |x| x.ceil(), |x| x.ceil()),
        ("powi3", |x| x.powi(3), |x| x.powi(3)),
        ("powi-2", |x| x.powi(-2), |x| x.powi(-2)),
        ("neg", |x| -x, |x| -x),
        ("affine", |x| 2.0 * x - 1.0 / 3.0, |x| 2.0 * x - 1.0 / 3.0),
    ];
    let points = [-2.5, -1.0, -0.0, 0.0, 0.4, 1.0, 3.75];
    for (name, native, symbolic) in ops {
        let f =
            Function::trace("f", &[("x", 1)], &["y"], |x| vec![vec![symbolic(x[0][0])]]).unwrap();
        for p in points {
            assert_close(
                &format!("{name}({p})"),
                native(p),
                f.eval(&[&[p]]).unwrap()[0][0],
            );
        }
    }
}

#[test]
fn binary_operations_match_native() {
    let ops: Vec<Binary> = vec![
        ("add", |a, b| a + b, |a, b| a + b),
        ("sub", |a, b| a - b, |a, b| a - b),
        ("mul", |a, b| a * b, |a, b| a * b),
        ("div", |a, b| a / b, |a, b| a / b),
        ("atan2", f64::atan2, Scalar::atan2),
        ("powf", |a, b| a.abs().powf(b), |a, b| a.abs().powf(b)),
        ("hypot", f64::hypot, Scalar::hypot),
        ("min", f64::min, Scalar::min),
        ("max", f64::max, Scalar::max),
        ("lt", mercury::lt, mercury::lt),
        ("le", mercury::le, mercury::le),
        ("gt", mercury::gt, mercury::gt),
        ("ge", mercury::ge, mercury::ge),
        ("eq", mercury::eq, mercury::eq),
        ("ne", mercury::ne, mercury::ne),
        ("and", mercury::and, mercury::and),
        ("or", mercury::or, mercury::or),
        (
            "if_else",
            |a, b| mercury::if_else(mercury::lt(a, b), a * b, a - b),
            |a, b| mercury::if_else(mercury::lt(a, b), a * b, a - b),
        ),
        (
            "clamp",
            |a, b| mercury::clamp(a, b, b + 1.0),
            |a, b| mercury::clamp(a, b, b + 1.0),
        ),
    ];
    let points = [-2.0, -0.5, 0.0, 0.5, 2.0];
    for (name, native, symbolic) in ops {
        let f = Function::trace("f", &[("a", 1), ("b", 1)], &["y"], |x| {
            vec![vec![symbolic(x[0][0], x[1][0])]]
        })
        .unwrap();
        for a in points {
            for b in points {
                let traced = f.eval(&[&[a], &[b]]).unwrap()[0][0];
                assert_close(&format!("{name}({a}, {b})"), native(a, b), traced);
            }
        }
    }
}

#[test]
fn nan_propagation_matches_native() {
    let f = Function::trace("f", &[("x", 1)], &["s", "m", "c"], |x| {
        let v = x[0][0];
        vec![
            vec![v.sign()],
            vec![v.min(Sym::from(1.0))],
            vec![mercury::if_else(v, Sym::from(1.0), Sym::from(2.0))],
        ]
    })
    .unwrap();
    let out = f.eval(&[&[f64::NAN]]).unwrap();
    assert_close("sign(NaN)", f64::NAN.sign(), out[0][0]);
    assert_close("min(NaN, 1)", Scalar::min(f64::NAN, 1.0), out[1][0]);
    assert_close(
        "if_else(NaN)",
        mercury::if_else(f64::NAN, 1.0, 2.0),
        out[2][0],
    );
}
