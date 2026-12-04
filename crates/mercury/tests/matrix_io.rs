//! Matrix-shaped Function inputs and outputs: tracing, evaluation,
//! derivatives, compilation and shape checks on every path.

#![allow(clippy::float_cmp)] // Bit-for-bit agreement is the property under test.

use mercury::{Error, Function, Scalar, Sym};

/// Determinant of a 3x3 matrix stored column-major.
fn det3<T: Scalar>(a: &[T]) -> T {
    let m = |r: usize, c: usize| a[c * 3 + r];
    m(0, 0) * (m(1, 1) * m(2, 2) - m(1, 2) * m(2, 1))
        - m(0, 1) * (m(1, 0) * m(2, 2) - m(1, 2) * m(2, 0))
        + m(0, 2) * (m(1, 0) * m(2, 1) - m(1, 1) * m(2, 0))
}

/// `[det(A), A x, sin(A)ᵀ]` for a 3x3 `A` and a 3-vector `x`, column-major.
fn model<T: Scalar>(a: &[T], x: &[T]) -> [Vec<T>; 3] {
    let ax = (0..3)
        .map(|r| (0..3).fold(T::from(0.0), |acc, c| acc + a[c * 3 + r] * x[c]))
        .collect();
    let sin_t = (0..9).map(|k| a[(k % 3) * 3 + k / 3].sin()).collect();
    [vec![det3(a)], ax, sin_t]
}

fn model_fn() -> Function {
    Function::trace_shaped(
        "mat",
        &[("a", (3, 3)), ("x", (3, 1))],
        &[("det", (1, 1)), ("ax", (3, 1)), ("sin_t", (3, 3))],
        |args| model(&args[0], &args[1]).to_vec(),
    )
    .unwrap()
}

const A: [f64; 9] = [2.0, -1.0, 0.5, 0.3, 1.5, -0.7, 1.1, 0.2, 3.0];
const X: [f64; 3] = [0.4, -1.3, 2.2];

#[test]
fn shapes_are_reported() {
    let f = model_fn();
    assert_eq!(f.input_shape(0), (3, 3));
    assert_eq!(f.input_len(0), 9);
    assert_eq!(f.input_shape(1), (3, 1));
    assert_eq!(f.output_shape(0), (1, 1));
    assert_eq!(f.output_shape(2), (3, 3));
    let c = f.compile().unwrap();
    assert_eq!(c.input_shape(0), (3, 3));
    assert_eq!(c.output_shape(2), (3, 3));
}

#[test]
fn traced_matches_native_bit_for_bit() {
    let out = model_fn().eval(&[&A, &X]).unwrap();
    let native = model(&A, &X);
    for (o, n) in out.iter().zip(&native) {
        assert_eq!(o.as_slice(), n.as_slice());
    }
    // Output 2 is sin(A) transposed: element (r, c) is sin(A[c, r]).
    assert_eq!(out[2][(0, 1)], A[1].sin());
    assert_eq!((out[2].rows(), out[2].cols()), (3, 3));
}

#[test]
fn matrix_output_from_a_scalar_input() {
    // Metis FunctionTests.MatrixOutput: f(x) = [x, 2x; 3x, 4x].
    let f = Function::trace_shaped("f_mat", &[("x", (1, 1))], &[("m", (2, 2))], |x| {
        let x = x[0][0];
        vec![vec![x, x * 3.0, x * 2.0, x * 4.0]]
    })
    .unwrap();
    let r = &f.eval(&[&[2.0]]).unwrap()[0];
    assert_eq!((r.rows(), r.cols()), (2, 2));
    assert_eq!(
        [r[(0, 0)], r[(0, 1)], r[(1, 0)], r[(1, 1)]],
        [2.0, 4.0, 6.0, 8.0]
    );
}

#[test]
fn derivatives_vectorize_matrices_column_major() {
    let f = model_fn();
    // d det(A) / dA is the cofactor matrix; check against central differences.
    let j = &f.jacobian(0, 0).unwrap().eval(&[&A, &X]).unwrap()[0];
    assert_eq!((j.rows(), j.cols()), (1, 9));
    let g = &f.gradient(0, 0).unwrap().eval(&[&A, &X]).unwrap()[0];
    assert_eq!(g.rows() * g.cols(), 9);
    for k in 0..9 {
        let h = 1e-6;
        let (mut up, mut down) = (A, A);
        up[k] += h;
        down[k] -= h;
        let fd = (det3(&up) - det3(&down)) / (2.0 * h);
        assert!((j[(0, k)] - fd).abs() < 1e-8, "d det / d a{k}");
        assert!((g[k] - fd).abs() < 1e-8, "gradient element {k}");
    }
    // d (A x) / dA: row r, column (c * 3 + r) is x[c].
    let j = &f.jacobian(1, 0).unwrap().eval(&[&A, &X]).unwrap()[0];
    assert_eq!((j.rows(), j.cols()), (3, 9));
    for r in 0..3 {
        for k in 0..9 {
            let expected = if k % 3 == r { X[k / 3] } else { 0.0 };
            assert_eq!(j[(r, k)], expected);
        }
    }
    // The Hessian of det w.r.t. A is 9x9 and symmetric with a zero diagonal.
    let h = &f.hessian(0, 0).unwrap().eval(&[&A, &X]).unwrap()[0];
    assert_eq!((h.rows(), h.cols()), (9, 9));
    for p in 0..9 {
        assert_eq!(h[(p, p)], 0.0);
        for q in 0..9 {
            assert!((h[(p, q)] - h[(q, p)]).abs() < 1e-12);
        }
    }
}

#[test]
fn compiled_matches_virtual_machine() {
    let f = model_fn();
    let mut c = f.compile().unwrap();
    assert_eq!(c.eval(&[&A, &X]).unwrap(), f.eval(&[&A, &X]).unwrap());
    let j = f.jacobian(2, 0).unwrap();
    let mut cj = j.compile().unwrap();
    assert_eq!(cj.eval(&[&A, &X]).unwrap(), j.eval(&[&A, &X]).unwrap());
}

/// det(B) for B = A with its first row scaled by `s`, built by calling `f`.
fn scaled_det<T: Scalar>(f: &Function, a: &[T], x: &[T], s: T) -> T {
    let scaled: Vec<T> = (0..9)
        .map(|k| if k % 3 == 0 { a[k] * s } else { a[k] })
        .collect();
    f.call(&[&scaled, x]).unwrap()[0][0]
}

#[test]
fn calling_a_matrix_function_is_generic_over_scalar() {
    let f = model_fn();
    let outer = Function::trace("outer", &[("a", 9), ("x", 3), ("s", 1)], &["d"], |v| {
        vec![vec![scaled_det(&f, &v[0], &v[1], v[2][0])]]
    })
    .unwrap();
    let native = scaled_det(&f, &A, &X, 2.5);
    assert_eq!(outer.eval(&[&A, &X, &[2.5]]).unwrap()[0][0], native);
    assert!((native - 2.5 * det3(&A)).abs() < 1e-12);
}

#[test]
fn wrong_shapes_are_rejected_on_every_path() {
    let f = model_fn();
    let short = [0.0; 8];
    let shape_err = |r: Result<_, Error>| {
        matches!(
            r,
            Err(Error::Shape {
                expected: 9,
                got: 8,
                ..
            })
        )
    };

    assert!(shape_err(f.eval(&[&short, &X]).map(drop)));
    assert!(shape_err(f.call::<f64>(&[&short, &X]).map(drop)));
    let mut traced_err = None;
    Function::trace("probe", &[("v", 8)], &["y"], |v| {
        traced_err = Some(f.call::<Sym>(&[&v[0], &v[0][..3]]).map(drop));
        vec![vec![Sym::from(0.0)]]
    })
    .unwrap();
    assert!(shape_err(traced_err.unwrap()));

    let mut c = f.compile().unwrap();
    let mut outs = [vec![0.0; 1], vec![0.0; 3], vec![0.0; 9]];
    {
        let mut views: Vec<&mut [f64]> = outs.iter_mut().map(Vec::as_mut_slice).collect();
        assert!(shape_err(c.eval_into(&[&short, &X], &mut views)));
    }
    let mut small = [vec![0.0; 1], vec![0.0; 3], vec![0.0; 8]];
    let mut views: Vec<&mut [f64]> = small.iter_mut().map(Vec::as_mut_slice).collect();
    assert!(shape_err(c.eval_into(&[&A, &X], &mut views)));
    assert!(shape_err(c.eval(&[&short, &X]).map(drop)));

    // A body that returns the wrong number of elements for a declared shape.
    let bad = Function::trace_shaped("bad", &[("a", (2, 2))], &[("y", (2, 2))], |a| {
        vec![a[0][..3].to_vec()]
    });
    assert!(matches!(
        bad,
        Err(Error::Shape {
            expected: 4,
            got: 3,
            ..
        })
    ));
}
