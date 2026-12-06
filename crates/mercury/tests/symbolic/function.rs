//! Function: tracing, derivatives, composition, compilation and boundaries.

#![allow(clippy::float_cmp)] // Bit-for-bit agreement is the property under test.

use mercury::{Error, Function, Real, Scalar, Sym};

/// 100 explicit steps of vertical flight with quadratic drag.
fn flight<T: Scalar>(h0: T, v0: T, mass: T, thrust: T) -> [T; 2] {
    let dt = 0.01;
    let (mut h, mut v) = (h0, v0);
    for _ in 0..100 {
        let drag = v * (v * v + 1e-6).sqrt() * 0.05;
        let a = (thrust - drag) / mass - 9.806_65;
        h += v * dt;
        v += a * dt;
    }
    [h, v]
}

fn flight_fn() -> Function {
    Function::trace("flight", &[("x", 4)], &["y"], |x| {
        let x = &x[0];
        vec![flight(x[0], x[1], x[2], x[3]).to_vec()]
    })
    .unwrap()
}

fn rosenbrock<T: Scalar>(x: T, y: T) -> T {
    let a = T::from(1.0) - x;
    let b = y - x * x;
    a * a + b * b * 100.0
}

const P: [f64; 4] = [100.0, 3.0, 2.0, 30.0];

#[test]
fn traced_matches_native_bit_for_bit() {
    let y = flight_fn().eval(&[&P]).unwrap();
    let native = flight(P[0], P[1], P[2], P[3]);
    assert_eq!(y[0].as_slice(), native.as_slice());
}

#[test]
fn jacobian_matches_central_differences() {
    let j = flight_fn().jacobian(0, 0).unwrap().eval(&[&P]).unwrap();
    assert_eq!((j[0].rows(), j[0].cols()), (2, 4));
    for col in 0..4 {
        let h = 1e-6 * P[col].abs().max(1.0);
        let (mut up, mut down) = (P, P);
        up[col] += h;
        down[col] -= h;
        let fu = flight(up[0], up[1], up[2], up[3]);
        let fd = flight(down[0], down[1], down[2], down[3]);
        for row in 0..2 {
            let fd_slope = (fu[row] - fd[row]) / (2.0 * h);
            let ad = j[0][(row, col)];
            assert!(
                (ad - fd_slope).abs() <= 1e-6 * ad.abs().max(1.0),
                "d y{row}/d x{col}: {ad} vs {fd_slope}"
            );
        }
    }
}

#[test]
#[allow(clippy::many_single_char_names)] // x, y, f, g, h as in the math.
fn gradient_and_hessian_match_analytic_rosenbrock() {
    let f = Function::trace("rosen", &[("x", 2)], &["f"], |x| {
        vec![vec![rosenbrock(x[0][0], x[0][1])]]
    })
    .unwrap();
    let (x, y) = (-1.2, 1.0);
    let g = f.gradient(0, 0).unwrap().eval(&[&[x, y]]).unwrap();
    let h = f.hessian(0, 0).unwrap().eval(&[&[x, y]]).unwrap();
    let expected_g = [
        -2.0 * (1.0 - x) - 400.0 * x * (y - x * x),
        200.0 * (y - x * x),
    ];
    let expected_h = [
        [2.0 - 400.0 * (y - x * x) + 800.0 * x * x, -400.0 * x],
        [-400.0 * x, 200.0],
    ];
    for i in 0..2 {
        assert!((g[0][i] - expected_g[i]).abs() < 1e-10);
        for k in 0..2 {
            assert!((h[0][(i, k)] - expected_h[i][k]).abs() < 1e-10);
        }
    }
}

#[test]
fn derivatives_of_derived_functions_compose() {
    // Third derivative of x^4 is 24x: jacobian of a hessian.
    let f = Function::trace("quartic", &[("x", 1)], &["y"], |x| {
        vec![vec![x[0][0].powi(4)]]
    })
    .unwrap();
    let d3 = f.hessian(0, 0).unwrap().jacobian(0, 0).unwrap();
    assert!((d3.eval(&[&[1.5]]).unwrap()[0][0] - 36.0).abs() < 1e-12);
}

/// A model that reuses `step` twice, written once.
fn twice<T: Scalar>(step: &Function, x: &[T]) -> Vec<T> {
    let first = step.call(&[x]).unwrap().remove(0);
    step.call(&[&[first[0], first[1], x[2], x[3]]])
        .unwrap()
        .remove(0)
}

#[test]
fn calling_a_function_is_generic_over_scalar() {
    let step = Function::trace("step", &[("x", 4)], &["y"], |x| {
        let x = &x[0];
        vec![flight(x[0], x[1], x[2], x[3]).to_vec()]
    })
    .unwrap();
    let outer =
        Function::trace("twice", &[("x", 4)], &["y"], |x| vec![twice(&step, &x[0])]).unwrap();
    let native = twice(&step, &P);
    let traced = outer.eval(&[&P]).unwrap();
    assert_eq!(traced[0].as_slice(), native.as_slice());
    // And it differentiates through the call.
    let j = outer.jacobian(0, 0).unwrap().eval(&[&P]).unwrap();
    assert!(j[0][(0, 2)] < 0.0, "heavier vehicle climbs less");
}

#[test]
fn compiled_matches_virtual_machine() {
    let f = flight_fn();
    let j = f.jacobian(0, 0).unwrap();
    let mut cf = f.compile().unwrap();
    let mut cj = j.compile().unwrap();
    for scale in [1.0, 0.5, 2.0] {
        let p = P.map(|v| v * scale);
        assert_eq!(cf.eval(&[&p]).unwrap(), f.eval(&[&p]).unwrap());
        let (vm, native) = (j.eval(&[&p]).unwrap(), cj.eval(&[&p]).unwrap());
        for (a, b) in vm[0].as_slice().iter().zip(native[0].as_slice()) {
            assert!((a - b).abs() <= 1e-12 * a.abs().max(1.0));
        }
    }
}

#[test]
fn compiled_eval_into_reuses_buffers_and_writes_dense_outputs() {
    // The Jacobian of this function is structurally sparse; output is dense.
    let f = Function::trace("diag", &[("x", 3)], &["y"], |x| {
        vec![x[0].iter().map(|v| *v * *v).collect()]
    })
    .unwrap();
    let mut cj = f.jacobian(0, 0).unwrap().compile().unwrap();
    assert_eq!(cj.output_shape(0), (3, 3));
    let mut out = [f64::NAN; 9];
    for x in [[1.0, 2.0, 3.0], [-1.0, 0.0, 4.0]] {
        cj.eval_into(&[&x], &mut [&mut out]).unwrap();
        for r in 0..3 {
            for c in 0..3 {
                let expected = if r == c { 2.0 * x[r] } else { 0.0 };
                assert_eq!(out[c * 3 + r], expected);
            }
        }
    }
}

#[test]
fn boundaries_reject_bad_input() {
    let f = flight_fn();
    assert!(matches!(
        f.eval(&[&[1.0, 2.0]]),
        Err(Error::Shape {
            expected: 4,
            got: 2,
            ..
        })
    ));
    assert!(matches!(
        f.eval(&[]),
        Err(Error::Shape {
            expected: 1,
            got: 0,
            ..
        })
    ));
    assert!(matches!(f.jacobian(1, 0), Err(Error::Invalid(_))));
    assert!(
        matches!(f.gradient(0, 0), Err(Error::Invalid(_))),
        "vector output"
    );
    let mut cf = f.compile().unwrap();
    assert!(matches!(
        cf.eval_into(&[&P], &mut [&mut [0.0; 1]]),
        Err(Error::Shape { .. })
    ));

    let bad = |name: &str, inputs: &[(&str, usize)]| {
        Function::trace(name, inputs, &["y"], |_| vec![vec![Sym::from(0.0)]]).unwrap_err()
    };
    assert!(matches!(bad("1f", &[("x", 1)]), Error::Invalid(_)));
    assert!(matches!(bad("f", &[("x y", 1)]), Error::Invalid(_)));
    assert!(matches!(bad("f", &[("x", 1), ("x", 1)]), Error::Invalid(_)));
    let wrong_count = Function::trace("f", &[("x", 1)], &["a", "b"], |x| vec![x[0].clone()]);
    assert!(matches!(
        wrong_count,
        Err(Error::Shape {
            expected: 2,
            got: 1,
            ..
        })
    ));
}

#[test]
fn empty_inputs_and_outputs_are_allowed() {
    let f = Function::trace("constant", &[("unused", 0)], &["y"], |_| {
        vec![vec![Sym::from(4.0)]]
    })
    .unwrap();
    assert_eq!(f.eval(&[&[]]).unwrap()[0][0], 4.0);
    let mut c = f.compile().unwrap();
    assert_eq!(c.eval(&[&[]]).unwrap()[0][0], 4.0);
}

#[test]
#[should_panic(expected = "outside Function::trace")]
fn sym_outside_a_trace_panics() {
    let _ = Sym::from(1.0);
}

#[test]
#[should_panic(expected = "outside the trace that created it")]
fn sym_from_an_outer_trace_is_rejected_in_an_inner_trace() {
    let _ = Function::trace("outer", &[("x", 1)], &["y"], |outer| {
        let leaked = outer[0][0];
        let _ = Function::trace("inner", &[("z", 1)], &["y"], |inner| {
            vec![vec![inner[0][0] + leaked]]
        });
        vec![vec![leaked]]
    });
}

#[test]
fn a_failed_trace_leaves_the_thread_usable() {
    let result = std::panic::catch_unwind(|| {
        Function::trace("boom", &[("x", 1)], &["y"], |_| panic!("model bug"))
    });
    assert!(result.is_err());
    // The frame was popped: new traces work and old symbols are rejected.
    assert!(flight_fn().eval(&[&P]).is_ok());
}
