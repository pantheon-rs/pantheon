//! Printing traced expressions and exporting graphs, after Metis
//! `MetisIO.hpp` and `examples/math/graph_visualization.cpp`.

use mercury::{Error, Function, Parallelization, Scalar, Sym, if_else, lt};

/// `y = rho·v² / 2`, `z = sin(v) + 2v`: a small model with a shared input
/// and a constant.
fn model() -> Function {
    Function::trace("dyn", &[("v", 1), ("rho", 1)], &["y", "z"], |x| {
        let (v, rho) = (x[0][0], x[1][0]);
        vec![vec![rho * v * v * 0.5], vec![v.sin() + v * 2.0]]
    })
    .unwrap()
}

/// The expected DOT of `model()`, checked by hand against its expressions.
const GOLDEN_DOT: &str = r##"digraph "dyn" {
  rankdir=TB;
  node [fontname="Helvetica", fontsize=11];
  n0 [label="0.5", shape=plaintext];
  n1 [label="rho", shape=box, style=filled, fillcolor="#dbeafe"];
  n2 [label="v", shape=box, style=filled, fillcolor="#dbeafe"];
  n3 [label="*", shape=ellipse];
  n4 [label="*", shape=ellipse];
  n5 [label="*", shape=ellipse];
  n6 [label="y", shape=box, peripheries=2, style=filled, fillcolor="#dcfce7"];
  n7 [label="sin", shape=ellipse];
  n8 [label="twice", shape=ellipse];
  n9 [label="+", shape=ellipse];
  n10 [label="z", shape=box, peripheries=2, style=filled, fillcolor="#dcfce7"];
  n1 -> n3;
  n2 -> n3;
  n3 -> n4;
  n2 -> n4;
  n0 -> n5;
  n4 -> n5;
  n5 -> n6;
  n2 -> n7;
  n2 -> n8;
  n7 -> n9;
  n8 -> n9;
  n9 -> n10;
}
"##;

#[test]
fn dot_matches_the_golden_file() {
    let dot = model().to_dot().unwrap();
    assert_eq!(
        dot, GOLDEN_DOT,
        "update GOLDEN_DOT if the change is intended"
    );
}

#[test]
fn expressions_print_in_casadi_form() {
    let f = model();
    assert_eq!(f.to_string(), "dyn:(v,rho)->(y,z) SXFunction");
    assert_eq!(f.expression(0).unwrap(), "(0.5*((rho*v)*v))");
    assert_eq!(f.expression(1).unwrap(), "(sin(v)+(2.*v))");
    assert!(matches!(f.expression(2), Err(Error::Invalid(_))));
    Function::trace("p", &[("x", 1)], &["y"], |x| {
        let y: Sym = x[0][0].sin() * 3.0;
        assert_eq!(y.to_string(), "(3*sin(x))");
        vec![vec![y]]
    })
    .unwrap();
}

#[test]
fn every_operation_has_a_name() {
    let f = Function::trace("ops", &[("x", 2)], &["y"], |x| {
        let (a, b) = (x[0][0], x[0][1]);
        let terms = [
            a + b,
            a - b,
            a * b,
            a / b,
            -a,
            a.exp(),
            a.ln(),
            a.powf(b),
            a.powi(3),
            a.sqrt(),
            a.tan(),
            a.asin(),
            a.acos(),
            a.atan(),
            a.atan2(b),
            a.sinh(),
            a.cosh(),
            a.tanh(),
            a.asinh(),
            a.acosh(),
            a.atanh(),
            a.abs(),
            a.sign(),
            a.floor(),
            a.ceil(),
            a.min(b),
            a.max(b),
            a.hypot(b),
            if_else(lt(a, b), a, b),
        ];
        vec![terms.to_vec()]
    })
    .unwrap();
    let dot = f.to_dot().unwrap();
    assert!(!dot.contains("label=\"op"), "unnamed operation in\n{dot}");
}

#[test]
fn matrix_elements_and_derived_functions_are_labelled() {
    let f = Function::trace_shaped("m", &[("a", (2, 2))], &[("t", (1, 1))], |x| {
        vec![vec![x[0][0] * x[0][3] - x[0][1] * x[0][2]]]
    })
    .unwrap();
    let dot = f.to_dot().unwrap();
    for label in ["a[0,0]", "a[1,0]", "a[0,1]", "a[1,1]", "\"t\""] {
        assert!(dot.contains(label), "{label} missing from\n{dot}");
    }
    // A Jacobian's output is a 1x4 matrix; a map widens the inputs.
    let jac = f.jacobian(0, 0).unwrap().to_dot().unwrap();
    assert!(jac.contains("jac_t_a[0,3]"), "{jac}");
    let mapped = model().map(2, Parallelization::Serial).unwrap();
    let dot = mapped.to_dot().unwrap();
    assert!(dot.contains("v[0,1]") && dot.contains("z[0,1]"), "{dot}");
}

#[test]
fn html_is_self_contained_and_escaped() {
    let html = model().to_html().unwrap();
    assert!(html.starts_with("<!DOCTYPE html>"));
    // The only URL is the SVG namespace, which is never fetched.
    assert_eq!(html.matches("http").count(), 1);
    assert!(html.contains("xmlns=\"http://www.w3.org/2000/svg\""));
    assert!(!html.contains("<script src"));
    assert!(!html.contains("<link"));
    assert!(html.contains("11 nodes, 12 edges"));
    for label in ["rho", "sin", "twice", "0.5"] {
        assert!(html.contains(&format!("<title>{label}</title>")), "{label}");
    }
    // Comparison labels are escaped.
    let cmp = Function::trace("cmp", &[("x", 2)], &["y"], |x| {
        vec![vec![lt(x[0][0], x[0][1])]]
    })
    .unwrap();
    let html = cmp.to_html().unwrap();
    assert!(html.contains("<title>&lt;</title>"));
}
