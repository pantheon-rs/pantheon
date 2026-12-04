//! Directional derivatives: JVP, VJP, forward/reverse block Jacobians,
//! Hessian-vector products and the Lagrangian Hessian.

#![allow(clippy::many_single_char_names)] // f, x, p, v, w, h as in the math.

use mercury::{AdMode, Error, Function, Matrix, Scalar};

/// 100 explicit steps of vertical flight with quadratic drag.
fn flight<T: Scalar>(x: &[T]) -> Vec<T> {
    let (mass, thrust, dt) = (x[2], x[3], 0.01);
    let (mut h, mut v) = (x[0], x[1]);
    for _ in 0..100 {
        let drag = v * (v * v + 1e-6).sqrt() * 0.05;
        let a = (thrust - drag) / mass - 9.806_65;
        h = h + v * dt;
        v = v + a * dt;
    }
    vec![h, v]
}

fn flight_fn() -> Function {
    Function::trace("flight", &[("x", 4)], &["y"], |x| vec![flight(&x[0])]).unwrap()
}

const P: [f64; 4] = [100.0, 3.0, 2.0, 30.0];

fn close(a: f64, b: f64, tol: f64) -> bool {
    (a - b).abs() <= tol * a.abs().max(b.abs()).max(1.0)
}

/// `m v` for a column-major matrix.
fn matvec(m: &Matrix, v: &[f64]) -> Vec<f64> {
    (0..m.rows())
        .map(|r| (0..m.cols()).map(|c| m[(r, c)] * v[c]).sum())
        .collect()
}

/// `mᵀ w` for a column-major matrix.
fn matvec_t(m: &Matrix, w: &[f64]) -> Vec<f64> {
    (0..m.cols())
        .map(|c| (0..m.rows()).map(|r| m[(r, c)] * w[r]).sum())
        .collect()
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn assert_all_close(got: &[f64], expected: &[f64], tol: f64) {
    assert_eq!(got.len(), expected.len());
    for (i, (g, e)) in got.iter().zip(expected).enumerate() {
        assert!(close(*g, *e, tol), "element {i}: {g} vs {e}");
    }
}

#[test]
fn jvp_and_vjp_agree_with_the_jacobian_and_the_adjoint_identity() {
    let f = flight_fn();
    let j = f.jacobian(0, 0).unwrap().eval(&[&P]).unwrap().remove(0);
    let v = [0.3, -1.2, 0.05, 2.0];
    let w = [1.7, -0.4];

    let jvp = f.jvp(0, 0).unwrap();
    assert_eq!(jvp.input_names(), ["x", "seed_x"]);
    let jv = jvp.eval(&[&P, &v]).unwrap().remove(0);
    assert_eq!((jv.rows(), jv.cols()), (2, 1));
    assert_all_close(jv.as_slice(), &matvec(&j, &v), 1e-12);

    let vjp = f.vjp(0, 0).unwrap();
    assert_eq!(vjp.input_names(), ["x", "seed_y"]);
    let jtw = vjp.eval(&[&P, &w]).unwrap().remove(0);
    assert_eq!((jtw.rows(), jtw.cols()), (4, 1));
    assert_all_close(jtw.as_slice(), &matvec_t(&j, &w), 1e-12);

    // wᵀ (J v) = (Jᵀ w)ᵀ v
    let lhs = dot(&w, jv.as_slice());
    let rhs = dot(jtw.as_slice(), &v);
    assert!(close(lhs, rhs, 1e-12), "{lhs} vs {rhs}");
}

#[test]
fn jvp_matches_a_directional_finite_difference() {
    let v = [0.3, -1.2, 0.05, 2.0];
    let jv = flight_fn()
        .jvp(0, 0)
        .unwrap()
        .eval(&[&P, &v])
        .unwrap()
        .remove(0);
    let h = 1e-6;
    let up: Vec<f64> = P.iter().zip(&v).map(|(p, d)| p + h * d).collect();
    let down: Vec<f64> = P.iter().zip(&v).map(|(p, d)| p - h * d).collect();
    let (fu, fd) = (flight(&up), flight(&down));
    for i in 0..2 {
        let slope = (fu[i] - fd[i]) / (2.0 * h);
        assert!(close(jv[i], slope, 1e-6), "{} vs {slope}", jv[i]);
    }
}

#[test]
fn directional_derivatives_keep_matrix_shapes() {
    // y = A X for 2x3 A and 3x2 X; seeds take the shape of the block.
    let f = Function::trace_shaped(
        "mm",
        &[("a", (2, 3)), ("b", (3, 2))],
        &[("y", (2, 2))],
        |m| {
            let (a, b) = (&m[0], &m[1]);
            let y = (0..4)
                .map(|k| {
                    let (r, c) = (k % 2, k / 2);
                    (0..3).fold(a[0] * 0.0, |acc, i| acc + a[i * 2 + r] * b[c * 3 + i])
                })
                .collect();
            vec![y]
        },
    )
    .unwrap();
    let a = [1.0, 2.0, -0.5, 0.7, 3.0, -1.1];
    let b = [0.2, -0.3, 1.5, 2.0, 0.1, -0.8];
    let v = [0.9, -0.2, 0.4, 1.3, -0.6, 0.05];
    let w = [0.3, -1.0, 0.25, 2.0];

    let jvp = f.jvp(0, 0).unwrap();
    assert_eq!(jvp.input_shape(2), (2, 3));
    let jv = jvp.eval(&[&a, &b, &v]).unwrap().remove(0);
    assert_eq!((jv.rows(), jv.cols()), (2, 2));
    // Linear in A: J v = V B.
    let vb = f.eval(&[&v, &b]).unwrap().remove(0);
    assert_all_close(jv.as_slice(), vb.as_slice(), 1e-14);

    let vjp = f.vjp(0, 0).unwrap();
    assert_eq!(vjp.input_shape(2), (2, 2));
    let jtw = vjp.eval(&[&a, &b, &w]).unwrap().remove(0);
    assert_eq!((jtw.rows(), jtw.cols()), (2, 3));
    // Adjoint identity in Frobenius inner products: <W, J V> = <Jᵀ W, V>.
    assert!(close(
        dot(&w, jv.as_slice()),
        dot(jtw.as_slice(), &v),
        1e-14
    ));

    // Block Jacobians in both modes equal the reference, vectorized column-major.
    let reference = f.jacobian(0, 1).unwrap().eval(&[&a, &b]).unwrap().remove(0);
    for mode in [AdMode::Forward, AdMode::Reverse] {
        let j = f
            .jacobian_with(0, 1, mode)
            .unwrap()
            .eval(&[&a, &b])
            .unwrap()
            .remove(0);
        assert_eq!((j.rows(), j.cols()), (4, 6), "{mode:?}");
        assert_all_close(j.as_slice(), reference.as_slice(), 1e-14);
    }
}

#[test]
fn forward_and_reverse_block_jacobians_match_jacobian() {
    let f = flight_fn();
    let reference = f.jacobian(0, 0).unwrap().eval(&[&P]).unwrap().remove(0);
    for mode in [AdMode::Forward, AdMode::Reverse] {
        let j = f.jacobian_with(0, 0, mode).unwrap();
        let j = j.eval(&[&P]).unwrap().remove(0);
        assert_eq!((j.rows(), j.cols()), (2, 4));
        assert_all_close(j.as_slice(), reference.as_slice(), 1e-12);
    }
}

#[test]
fn ad_mode_picks_the_side_with_fewer_sweeps() {
    // Metis select_sensitivity_regime(4, 12) and (150, 2).
    assert_eq!(AdMode::for_block(4, 12), AdMode::Forward);
    assert_eq!(AdMode::for_block(150, 2), AdMode::Reverse);
    assert_eq!(AdMode::for_block(3, 3), AdMode::Forward);
    assert_eq!(flight_fn().ad_mode(0, 0).unwrap(), AdMode::Reverse);
    assert!(matches!(flight_fn().ad_mode(1, 0), Err(Error::Invalid(_))));
}

#[test]
fn forward_block_jacobian_has_the_analytic_answer() {
    // Metis SensitivityJacobianBuildsForwardJacobian.
    let f = Function::trace("fwd_model", &[("x", 2)], &["y"], |x| {
        let (x0, x1) = (x[0][0], x[0][1]);
        vec![vec![x0 + x1 * 2.0, x0 * x1, x0.sin() + x1 * 0.5]]
    })
    .unwrap();
    assert_eq!(f.ad_mode(0, 0).unwrap(), AdMode::Forward);
    let j = f.jacobian_with(0, 0, AdMode::Forward).unwrap();
    let j = j.eval(&[&[2.0, 3.0]]).unwrap().remove(0);
    let expected = [[1.0, 2.0], [3.0, 2.0], [2.0_f64.cos(), 0.5]];
    for (r, row) in expected.iter().enumerate() {
        for (c, e) in row.iter().enumerate() {
            assert!(close(j[(r, c)], *e, 1e-12));
        }
    }
}

#[test]
fn reverse_block_jacobian_selects_its_block() {
    // Metis SensitivityJacobianBuildsAdjointJacobianForSelectedBlock.
    let f = Function::trace("adj_model", &[("x", 2), ("p", 4)], &["y0", "y1"], |v| {
        let (x, p) = (&v[0], &v[1]);
        vec![
            vec![x[0] + x[1]],
            vec![p[0] * p[0] + p[1] * 2.0 + p[2] * p[3] * 3.0],
        ]
    })
    .unwrap();
    assert_eq!(f.ad_mode(1, 1).unwrap(), AdMode::Reverse);
    let j = f.jacobian_with(1, 1, AdMode::Reverse).unwrap();
    let j = j
        .eval(&[&[0.25, -0.5], &[2.0, -1.0, 3.0, 4.0]])
        .unwrap()
        .remove(0);
    assert_eq!((j.rows(), j.cols()), (1, 4));
    assert_all_close(j.as_slice(), &[4.0, 2.0, 12.0, 9.0], 1e-12);
}

#[test]
fn hessian_vector_product_matches_hessian_times_vector() {
    // Metis FunctionHessianVectorProductBuildsScalarBlockAction.
    let f = Function::trace("hvp_model", &[("x", 1), ("p", 3)], &["y0", "y1"], |v| {
        let (x, p) = (v[0][0], &v[1]);
        vec![
            vec![x + p[0], p[1] - p[2]],
            vec![p[0] * p[0] * p[1] + p[2].sin() + x * p[1]],
        ]
    })
    .unwrap();
    let (x, p, d) = ([0.5], [2.0, -1.0, 0.3], [0.1, -0.2, 0.4]);
    let hvp = f.hessian_vector_product(1, 1).unwrap();
    assert_eq!(hvp.input_names(), ["x", "p", "dir_p"]);
    let hv = hvp.eval(&[&x, &p, &d]).unwrap().remove(0);
    let h = f.hessian(1, 1).unwrap().eval(&[&x, &p]).unwrap().remove(0);
    assert_eq!((hv.rows(), hv.cols()), (3, 1));
    assert_all_close(hv.as_slice(), &matvec(&h, &d), 1e-12);
}

#[test]
fn hessian_vector_product_of_a_matrix_input_keeps_its_shape() {
    // f(A) = sum of A_ij^3 over a 2x2 A: ∇²f v = 6 A ∘ V.
    let f = Function::trace_shaped("cubes", &[("a", (2, 2))], &[("f", (1, 1))], |a| {
        vec![vec![a[0].iter().fold(a[0][0] * 0.0, |s, x| s + x.powi(3))]]
    })
    .unwrap();
    let (a, v) = ([1.0, -2.0, 0.5, 3.0], [0.2, 0.1, -1.0, 0.7]);
    let hv = f.hessian_vector_product(0, 0).unwrap();
    let hv = hv.eval(&[&a, &v]).unwrap().remove(0);
    assert_eq!((hv.rows(), hv.cols()), (2, 2));
    let expected: Vec<f64> = a.iter().zip(&v).map(|(x, d)| 6.0 * x * d).collect();
    assert_all_close(hv.as_slice(), &expected, 1e-14);
}

#[test]
fn hessian_lagrangian_has_the_analytic_answer() {
    // Metis AutoDiffTests.HessianLagrangian, case 2: f = x² + y², g = x + y.
    let f = Function::trace("qp", &[("x", 2)], &["f", "g"], |v| {
        let x = &v[0];
        vec![vec![x[0] * x[0] + x[1] * x[1]], vec![x[0] + x[1]]]
    })
    .unwrap();
    let hl = f.hessian_lagrangian(0, 1, 0).unwrap();
    assert_eq!(hl.input_names(), ["x", "lam_g"]);
    let h = hl.eval(&[&[0.0, 0.0], &[5.0]]).unwrap().remove(0);
    assert_eq!(h.as_slice(), &[2.0, 0.0, 0.0, 2.0]);

    // A nonlinear constraint contributes λ ∇²g: g = x0 x1, so H = 2 I + λ [[0,1],[1,0]].
    let f = Function::trace("nlp", &[("x", 2)], &["f", "g"], |v| {
        let x = &v[0];
        vec![vec![x[0] * x[0] + x[1] * x[1]], vec![x[0] * x[1]]]
    })
    .unwrap();
    let h = f.hessian_lagrangian(0, 1, 0).unwrap();
    let h = h.eval(&[&[0.3, -0.4], &[1.5]]).unwrap().remove(0);
    assert_eq!(h.as_slice(), &[2.0, 1.5, 1.5, 2.0]);
}

#[test]
fn lagrangian_hessian_vector_product_matches_dense_hessian() {
    // Metis FunctionLagrangianHessianVectorProductBuildsSecondOrderAdjointAction.
    let f = Function::trace(
        "lag_model",
        &[("x", 2), ("p", 2)],
        &["meas", "obj", "con"],
        |v| {
            let (x, p) = (&v[0], &v[1]);
            vec![
                vec![x[0] + p[0] * 2.0],
                vec![(x[0] - p[0]).powi(2) + x[1] * p[1] + (x[0] * x[1]).sin()],
                vec![x[0] + p[0] * x[1], x[0] * x[0] + x[1] - p[1]],
            ]
        },
    )
    .unwrap();
    let (x, p, lam, d) = ([0.4, -0.7], [1.2, -0.8], [0.5, -1.1], [0.3, -0.2]);
    let hvp = f.lagrangian_hessian_vector_product(1, 2, 0).unwrap();
    assert_eq!(hvp.input_names(), ["x", "p", "lam_con", "dir_x"]);
    let hv = hvp.eval(&[&x, &p, &lam, &d]).unwrap().remove(0);
    let h = f.hessian_lagrangian(1, 2, 0).unwrap();
    let h = h.eval(&[&x, &p, &lam]).unwrap().remove(0);
    assert_eq!((h.rows(), h.cols()), (2, 2));
    assert_all_close(hv.as_slice(), &matvec(&h, &d), 1e-12);
}

#[test]
fn directional_functions_compile() {
    let f = flight_fn();
    let v = [0.3, -1.2, 0.05, 2.0];
    let jvp = f.jvp(0, 0).unwrap();
    let mut c = jvp.compile().unwrap();
    let (vm, native) = (jvp.eval(&[&P, &v]).unwrap(), c.eval(&[&P, &v]).unwrap());
    assert_all_close(native[0].as_slice(), vm[0].as_slice(), 1e-12);
    assert!(matches!(
        c.eval(&[&P, &v[..3]]),
        Err(Error::Shape {
            expected: 4,
            got: 3,
            ..
        })
    ));
}

#[test]
fn invalid_requests_are_errors() {
    let f = flight_fn();
    assert!(matches!(f.jvp(1, 0), Err(Error::Invalid(_))));
    assert!(matches!(f.vjp(0, 1), Err(Error::Invalid(_))));
    assert!(matches!(
        f.jacobian_with(0, 2, AdMode::Forward),
        Err(Error::Invalid(_))
    ));
    // Metis HessianVectorProductValidationErrors: non-scalar output.
    assert!(matches!(
        f.hessian_vector_product(0, 0),
        Err(Error::Invalid(_))
    ));
    assert!(matches!(
        f.hessian_lagrangian(0, 0, 0),
        Err(Error::Invalid(_))
    ));
    assert!(matches!(
        f.lagrangian_hessian_vector_product(0, 0, 0),
        Err(Error::Invalid(_))
    ));
    // Seeds are checked like any other input.
    let jvp = f.jvp(0, 0).unwrap();
    assert!(matches!(
        jvp.eval(&[&P, &[1.0; 3]]),
        Err(Error::Shape {
            expected: 4,
            got: 3,
            ..
        })
    ));
    // A generated input name that collides with an existing one.
    let g = Function::trace("g", &[("x", 1), ("seed_x", 1)], &["y"], |v| {
        vec![vec![v[0][0] * v[1][0]]]
    })
    .unwrap();
    assert!(matches!(g.jvp(0, 0), Err(Error::Invalid(_))));
}
