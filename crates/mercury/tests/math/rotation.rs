//! Atlas's rotations and quaternions traced through Mercury: native-vs-traced
//! agreement with derivatives for every operation, including each Shepperd
//! branch, gimbal lock and the small-angle series. Their `f64` behavior is
//! tested in `crates/atlas/tests/rotation.rs`.

#![allow(clippy::float_cmp)] // Exact values at exactly representable points are the property under test.
#![allow(clippy::many_single_char_names)] // Short math names mirror the formulas.

use std::f64::consts::{FRAC_PI_2, PI};

use mercury::linalg::{SMatrix, Vector3, Vector4};
use mercury::quaternion::{Quaternion, slerp};
use mercury::testing::{Options, Tolerance, assert_differentiable, assert_dual_mode};
use mercury::{Function, Scalar, Sym, model};

/// The largest absolute element, infinite if any is NaN (nalgebra's
/// `amax` skips NaN).
trait MaxError {
    fn err(&self) -> f64;
}

impl<const R: usize, const C: usize> MaxError for SMatrix<f64, R, C> {
    fn err(&self) -> f64 {
        self.iter().fold(0.0, |e, x| {
            if x.is_nan() {
                f64::INFINITY
            } else {
                e.max(x.abs())
            }
        })
    }
}

fn q<T: Scalar>(x: &[T]) -> Quaternion<T> {
    Quaternion::new(x[0], x[1], x[2], x[3])
}

fn v3<T: Scalar>(x: &[T]) -> Vector3<T> {
    Vector3::new(x[0], x[1], x[2])
}

/// Deterministic Euler angles with |pitch| below π/2 - 0.05.
fn attitudes(count: usize) -> Vec<[f64; 3]> {
    let mut state: u64 = 0x2545_f491_4f6c_dd1d;
    let mut next = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let bits = u32::try_from(state >> 43).unwrap();
        f64::from(bits) / f64::from(1_u32 << 21) * 2.0 - 1.0
    };
    (0..count)
        .map(|_| [PI * next(), (FRAC_PI_2 - 0.05) * next(), PI * next()])
        .collect()
}

// --- Rotation matrices (test_rotations.cpp) ---

// --- Native against traced, with derivatives ---

fn rel(abs: f64) -> Options {
    Options {
        values: Tolerance { abs, rel: abs },
        ..Options::default()
    }
}

#[test]
fn rotation_matrices_are_dual_mode_and_differentiable() {
    let m = model!(|x| {
        let mut out = mercury::rotation::rotation_matrix_2d(x[0])
            .as_slice()
            .to_vec();
        for axis in [
            mercury::rotation::Axis::X,
            mercury::rotation::Axis::Y,
            mercury::rotation::Axis::Z,
        ] {
            out.extend_from_slice(mercury::rotation::rotation_matrix_3d(axis, x[1]).as_slice());
        }
        out.extend_from_slice(
            mercury::rotation::rotation_matrix_from_euler_angles(x[0], x[1], x[2]).as_slice(),
        );
        out
    });
    let points: [&[f64]; 4] = [
        &[0.0, 0.0, 0.0],
        &[0.3, -1.2, 2.0],
        &[PI, FRAC_PI_2, -PI],
        &[-2.5, 0.7, 0.1],
    ];
    assert_dual_mode(&m, &points, &Options::default());
    assert_differentiable(&m, &points, &Options::default());
}

/// Unit quaternions from Euler angles, plus a vector and a parameter.
fn quaternion_points() -> Vec<Vec<f64>> {
    let mut out = Vec::new();
    for (i, [r, p, y]) in attitudes(6).into_iter().enumerate() {
        let a = Quaternion::from_euler(r, p, y);
        let b = Quaternion::from_euler(y, -p, r);
        let t = 0.15 * f64::from(u8::try_from(i).unwrap());
        let mut x = a.coeffs().as_slice().to_vec();
        x.extend_from_slice(b.coeffs().as_slice());
        x.extend_from_slice(&[0.3, -1.1, 2.0, t]);
        out.push(x);
    }
    out
}

#[test]
fn quaternion_operations_are_dual_mode_and_differentiable() {
    let m = model!(|x| {
        let (a, b) = (
            Quaternion::new(x[0], x[1], x[2], x[3]),
            Quaternion::new(x[4], x[5], x[6], x[7]),
        );
        let v = mercury::linalg::Vector3::new(x[8], x[9], x[10]);
        let mut out = Vec::new();
        out.extend_from_slice((a * b).coeffs().as_slice());
        out.extend_from_slice((a + b).coeffs().as_slice());
        out.extend_from_slice(a.inverse().coeffs().as_slice());
        out.extend_from_slice(a.normalized().coeffs().as_slice());
        out.push(a.norm());
        out.extend_from_slice(a.rotate(&v).as_slice());
        out.extend_from_slice(a.to_rotation_matrix().as_slice());
        out.extend_from_slice(
            Quaternion::from_rotation_matrix(&a.to_rotation_matrix())
                .coeffs()
                .as_slice(),
        );
        out.extend_from_slice(a.to_euler().as_slice());
        out.extend_from_slice(
            Quaternion::from_euler(x[8], x[9], x[10])
                .coeffs()
                .as_slice(),
        );
        out.extend_from_slice(Quaternion::from_axis_angle(&v, x[11]).coeffs().as_slice());
        out.extend_from_slice(Quaternion::from_rotation_vector(&v).coeffs().as_slice());
        out.extend_from_slice(a.to_rotation_vector().as_slice());
        out.extend_from_slice(
            mercury::quaternion::slerp(&a, &b, x[11])
                .coeffs()
                .as_slice(),
        );
        out
    });
    let points = quaternion_points();
    let refs: Vec<&[f64]> = points.iter().map(Vec::as_slice).collect();
    assert_dual_mode(&m, &refs, &rel(1e-12));
    assert_differentiable(&m, &refs, &rel(1e-12));
}

#[test]
fn every_rotation_matrix_branch_traces() {
    // Rotations whose matrices take each Shepperd branch, and gimbal lock.
    let m = model!(|x| {
        let a = Quaternion::new(x[0], x[1], x[2], x[3]);
        let r = a.to_rotation_matrix();
        let mut out = Quaternion::from_rotation_matrix(&r)
            .coeffs()
            .as_slice()
            .to_vec();
        out.extend_from_slice(a.to_euler().as_slice());
        out
    });
    let s = std::f64::consts::FRAC_1_SQRT_2;
    let points: [&[f64]; 7] = [
        &[1.0, 0.0, 0.0, 0.0],
        &[0.1, 0.99, 0.1, 0.0],
        &[0.1, -0.1, 0.99, 0.0],
        &[0.1, 0.0, 0.1, -0.99],
        &[0.05, 0.6, 0.1, 0.79],
        &[s, 0.0, s, 0.0],
        &[s, 0.0, -s, 0.0],
    ];
    let unit: Vec<Vec<f64>> = points
        .iter()
        .map(|p| q(p).normalized().coeffs().as_slice().to_vec())
        .collect();
    let refs: Vec<&[f64]> = unit.iter().map(Vec::as_slice).collect();
    assert_dual_mode(&m, &refs, &rel(1e-12));
    // Derivatives where every output is smooth: off the branch switches
    // and away from lock.
    assert_differentiable(&m, &refs[..5], &rel(1e-12));
}

#[test]
fn traced_rotation_of_sym_inputs_matches_native() {
    // A rotation built from traced angles rotates like the native one.
    let f = Function::trace("rotate", &[("e", 3), ("v", 3)], &["w"], |x| {
        let e: &[Sym] = &x[0];
        let qn = Quaternion::from_euler(e[0], e[1], e[2]);
        vec![qn.rotate(&v3(&x[1])).as_slice().to_vec()]
    })
    .unwrap();
    let (e, v) = ([0.3, -0.2, 1.4], [1.0, 2.0, -0.5]);
    let got = f.eval(&[&e, &v]).unwrap()[0].clone();
    let want = Quaternion::from_euler(e[0], e[1], e[2]).rotate(&Vector3::from(v));
    assert!((Vector3::from_column_slice(got.as_slice()) - want).err() < 1e-15);
}

#[test]
fn rotation_vector_derivatives_at_zero_are_exact() {
    // Derivatives at zero: dq/dv = [0; I/2] and dv/dq = [0, 2I].
    let f = Function::trace("f", &[("v", 3)], &["q"], |x| {
        vec![
            Quaternion::from_rotation_vector(&v3(&x[0]))
                .coeffs()
                .as_slice()
                .to_vec(),
        ]
    })
    .unwrap();
    let j = f.jacobian(0, 0).unwrap().eval(&[&[0.0; 3]]).unwrap()[0].clone();
    let want = [0.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.5];
    assert_eq!(j.as_slice(), want);
    let g = Function::trace("g", &[("q", 4)], &["v"], |x| {
        vec![q(&x[0]).to_rotation_vector().as_slice().to_vec()]
    })
    .unwrap();
    let j = g
        .jacobian(0, 0)
        .unwrap()
        .eval(&[&[1.0, 0.0, 0.0, 0.0]])
        .unwrap()[0]
        .clone();
    let want = [0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 2.0];
    assert_eq!(j.as_slice(), want);
}

#[test]
fn traced_inverse_and_slerp_at_range_ends() {
    // Inverses at the ends of the range, native and traced: (a, a, 0, 0)
    // inverts to (1, -1, 0, 0) / 2a and (a, 0, 0, 0) to (1 / a, 0, 0, 0).
    let inverse = Function::trace("inv", &[("q", 4)], &["i"], |x| {
        vec![q(&x[0]).inverse().coeffs().as_slice().to_vec()]
    })
    .unwrap();
    for (input, want) in [
        ([1e308, 1e308, 0.0, 0.0], [5e-309, -5e-309, 0.0, 0.0]),
        ([1e-308, 0.0, 0.0, 0.0], [1e308, 0.0, 0.0, 0.0]),
    ] {
        let traced = inverse.eval(&[&input]).unwrap()[0].as_slice().to_vec();
        for got in [q(&input).inverse().coeffs().as_slice().to_vec(), traced] {
            for (g, w) in got.iter().zip(want) {
                assert!((g - w).abs() <= 1e-15 * w.abs(), "{input:?}: {got:?}");
            }
        }
    }
    // Slerp's derivative where the endpoints meet: slerp(1, q(δ), 0.3) is
    // the rotation by 0.3 δ, so dz/dδ = 0.15 and the rest are 0.
    let f = Function::trace("s", &[("d", 1)], &["q"], |x| {
        let end = Quaternion::from_euler(Sym::from(0.0), Sym::from(0.0), x[0][0]);
        let s = slerp(&Quaternion::identity(), &end, Sym::from(0.3));
        vec![s.coeffs().as_slice().to_vec()]
    })
    .unwrap();
    let j = f.jacobian(0, 0).unwrap().eval(&[&[0.0]]).unwrap()[0].clone();
    assert!(
        (Vector4::from_column_slice(j.as_slice()) - Vector4::new(0.0, 0.0, 0.0, 0.15)).err()
            < 1e-15,
        "{j:?}"
    );
}
