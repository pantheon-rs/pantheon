//! Fixed-size vectors and matrices on nalgebra: every operation agrees
//! natively and traced, and its derivatives match finite differences.

#![allow(clippy::float_cmp)] // Same arithmetic in the same order: bit for bit.
#![allow(clippy::many_single_char_names)] // Short math names mirror the model.

use mercury::linalg::{
    Matrix2, Matrix3, SMatrix, Vector3, from_column_major, inner, norm, normalize,
};
use mercury::testing::{Options, Tolerance, assert_differentiable, assert_dual_mode};
use mercury::{Error, Function, Matrix, Real, Scalar, Sym, model};

fn exact() -> Options {
    Options {
        values: Tolerance { abs: 0.0, rel: 0.0 },
        ..Options::default()
    }
}

fn v3<T: Scalar>(x: &[T]) -> Vector3<T> {
    Vector3::from_column_slice(&x[..3])
}

fn m3<T: Scalar>(x: &[T]) -> Matrix3<T> {
    Matrix3::from_column_slice(&x[..9])
}

/// 18 inputs: a 3x3 matrix, then two 3-vectors, then a 3x1 tail.
const POINTS: [&[f64]; 3] = [
    &[
        0.3, -1.2, 2.0, 0.7, 0.1, -0.4, 1.5, 0.9, -2.2, 1.0, -2.0, 0.5, 0.25, 3.0, -1.5, 0.6, -0.8,
        1.1,
    ],
    &[
        1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 3.0, 4.0, 12.0, -1.0, 0.5, 2.0, 0.0, 0.0, 1.0,
    ],
    &[
        -0.9, 0.2, 0.4, 1.3, -0.6, 0.8, 0.05, 2.4, -1.7, -0.3, 0.7, -1.9, 2.2, -0.1, 0.6, 1.4, 0.2,
        -0.5,
    ],
];

fn check(name: &str, m: &impl mercury::testing::Model) {
    let agreement = assert_dual_mode(m, &POINTS, &exact());
    assert_eq!(agreement.max_abs_error, 0.0, "{name}");
    assert_differentiable(m, &POINTS, &Options::default());
}

#[test]
fn every_operation_agrees_natively_and_traced() {
    macro_rules! ops {
        ($($name:literal: |$x:ident| $body:expr),* $(,)?) => {$(
            check($name, &model!(|$x| $body));
        )*};
    }
    ops! {
        "mat-vec": |x| (m3(x) * v3(&x[9..])).as_slice().to_vec(),
        "mat-mat": |x| (m3(x) * m3(x).transpose()).as_slice().to_vec(),
        "transpose": |x| m3(x).transpose().as_slice().to_vec(),
        "add-sub-scale": |x| (m3(x) * T::from(2.0) - m3(x).transpose() + Matrix3::identity()).as_slice().to_vec(),
        "dot": |x| vec![v3(&x[9..]).dot(&v3(&x[12..]))],
        "cross": |x| v3(&x[9..]).cross(&v3(&x[12..])).as_slice().to_vec(),
        "component_mul": |x| v3(&x[9..]).component_mul(&v3(&x[12..])).as_slice().to_vec(),
        "outer": |x| (v3(&x[9..]) * v3(&x[12..]).transpose()).as_slice().to_vec(),
        "map": |x| m3(x).map(Real::sin).as_slice().to_vec(),
        "inner-vec": |x| vec![inner(&v3(&x[9..]), &v3(&x[12..]))],
        "inner-mat": |x| vec![inner(&m3(x), &m3(x).transpose())],
        "norm": |x| vec![norm(&v3(&x[9..])), norm(&m3(x))],
        "normalize": |x| normalize(&v3(&x[9..])).as_slice().to_vec(),
        "rectangular": |x| {
            let a = SMatrix::<T, 2, 3>::from_column_slice(&x[..6]);
            let b = SMatrix::<T, 3, 2>::from_column_slice(&x[6..12]);
            (a * b).as_slice().to_vec()
        },
        "assign-ops": |x| {
            let mut a = v3(x);
            a += v3(&x[3..]);
            a -= v3(&x[6..]) * T::from(0.5);
            a *= x[9];
            a /= T::from(4.0);
            let mut s = x[10];
            s += x[11];
            s *= 3.0;
            s -= 1.0;
            s /= 2.0;
            vec![a[0], a[1], a[2], s]
        },
    }
}

#[test]
fn analytic_values() {
    let a = Vector3::new(3.0, 4.0, 12.0);
    assert_eq!(norm(&a), 13.0);
    assert_eq!(normalize(&a), Vector3::new(3.0, 4.0, 12.0) / 13.0);
    assert_eq!(inner(&a, &Vector3::new(1.0, 0.0, -1.0)), -9.0);
    assert_eq!(norm(&Matrix2::new(1.0, 2.0, 2.0, 4.0)), 5.0);
    assert_eq!(Vector3::<f64>::x().cross(&Vector3::y()), Vector3::z());
    assert_eq!(
        inner::<f64, 0, 1>(&SMatrix::zeros(), &SMatrix::zeros()),
        0.0
    );
}

/// `d norm / d a = a / norm`, `d inner(a, b) / d a = b`: analytic gradients.
#[test]
fn gradients_match_analytic_answers() {
    let f = Function::trace("g", &[("a", 3), ("b", 3)], &["norm", "inner"], |x| {
        let (a, b) = (v3(&x[0]), v3(&x[1]));
        vec![vec![norm(&a)], vec![inner(&a, &b)]]
    })
    .unwrap();
    let (a, b) = ([3.0, 4.0, 12.0], [-1.0, 0.5, 2.0]);
    let g = f.gradient(0, 0).unwrap().eval(&[&a, &b]).unwrap();
    for i in 0..3 {
        assert!((g[0][i] - a[i] / 13.0).abs() < 1e-15);
    }
    let g = f.gradient(1, 0).unwrap().eval(&[&a, &b]).unwrap();
    assert_eq!(g[0].as_slice(), b);
    // The scaling inside `norm` cancels from the traced value and gradient,
    // which stay right where unscaled squares would underflow or overflow.
    let grad = f.gradient(0, 0).unwrap();
    for scale in [1e-200, 1e200] {
        let s = a.map(|x| x * scale);
        let value = f.eval(&[&s, &b]).unwrap();
        assert!((value[0][0] / (13.0 * scale) - 1.0).abs() < 1e-15);
        let g = grad.eval(&[&s, &b]).unwrap();
        for i in 0..3 {
            assert!((g[0][i] - a[i] / 13.0).abs() < 1e-15, "{scale:e}");
        }
    }
}

#[test]
fn normalize_of_zero_is_nan() {
    assert!(
        normalize(&Vector3::<f64>::zeros())
            .iter()
            .all(|x| x.is_nan())
    );
    let m = model!(|x| normalize(&v3(x)).as_slice().to_vec());
    assert_dual_mode(&m, &[&[0.0, 0.0, 0.0]], &exact());
}

#[test]
fn column_major_round_trips_through_functions() {
    // A matrix argument is its column-major slice; results come back the same way.
    let f = Function::trace("rot", &[("r", 9), ("v", 3)], &["y"], |x| {
        let r = from_column_major::<Sym, 3, 3>(&x[0]).unwrap();
        let v = from_column_major::<Sym, 3, 1>(&x[1]).unwrap();
        vec![(r.transpose() * v).as_slice().to_vec()]
    })
    .unwrap();
    let r = Matrix3::new(0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0);
    let v = Vector3::new(1.0, 2.0, 3.0);
    let y = f.eval(&[r.as_slice(), v.as_slice()]).unwrap();
    assert_eq!(y[0].to_smatrix::<3, 1>().unwrap(), r.transpose() * v);

    let m = Matrix::from(r);
    assert_eq!((m.rows(), m.cols()), (3, 3));
    assert_eq!(m[(0, 1)], r[(0, 1)]);
    assert_eq!(m.to_smatrix::<3, 3>().unwrap(), r);
}

#[test]
fn shape_mismatches_are_errors() {
    let err = from_column_major::<f64, 3, 3>(&[1.0; 8]).unwrap_err();
    assert!(
        matches!(
            err,
            Error::Shape {
                expected: 9,
                got: 8,
                ..
            }
        ),
        "{err}"
    );
    let row = Matrix::from_column_major(1, 3, vec![1.0, 2.0, 3.0]).unwrap();
    let err = row.to_smatrix::<3, 1>().unwrap_err();
    assert!(matches!(err, Error::Invalid(_)), "{err}");
}

#[test]
#[should_panic(expected = "use mercury::eq")]
fn eq_on_sym_is_banned() {
    let _ = Function::trace("f", &[("x", 2)], &["y"], |x| {
        let same = x[0][0] == x[0][1];
        vec![vec![Sym::from(f64::from(u8::from(same)))]]
    });
}

#[test]
#[should_panic(expected = "use mercury::eq")]
fn ne_on_sym_is_banned() {
    let _ = Function::trace("f", &[("x", 1)], &["y"], |x| {
        assert!(x[0][0] != x[0][0]);
        vec![vec![x[0][0]]]
    });
}

/// Generic code cannot tell the lanes apart, so the ban also fires there.
#[test]
#[should_panic(expected = "use mercury::eq")]
fn eq_in_generic_code_fires_when_traced() {
    fn pick<T: Scalar>(a: T, b: T) -> T {
        if a == b { a } else { b }
    }
    assert_eq!(pick(1.0, 2.0), 2.0);
    let _ = Function::trace("f", &[("x", 2)], &["y"], |x| {
        vec![vec![pick(x[0][0], x[0][1])]]
    });
}
