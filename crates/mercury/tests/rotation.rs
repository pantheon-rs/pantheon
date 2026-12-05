//! Rotations and quaternions: ports of Metis `tests/math/test_rotations.cpp`
//! and `test_quaternion.cpp`, plus round trips between every
//! representation, gimbal lock, the small-angle series and native-vs-traced
//! agreement with derivatives for every operation.

#![allow(clippy::float_cmp)] // Exact values at exactly representable points are the property under test.
#![allow(clippy::many_single_char_names)] // Short math names mirror the formulas.

use std::f64::consts::{FRAC_PI_2, FRAC_PI_4, PI};

use mercury::linalg::{Matrix2, Matrix3, SMatrix, Vector3, Vector4};
use mercury::quaternion::{Quaternion, slerp};
use mercury::rotation::{
    Axis, is_valid_rotation_matrix, rotation_matrix_2d, rotation_matrix_3d,
    rotation_matrix_from_euler_angles,
};
use mercury::testing::{Options, Tolerance, assert_differentiable, assert_dual_mode};
use mercury::{Function, Scalar, Sym, model};

fn close(a: f64, b: f64, tol: f64) {
    assert!((a - b).abs() <= tol, "{a} vs {b} (tol {tol})");
}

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

fn close_m(a: &Matrix3<f64>, b: &Matrix3<f64>, tol: f64) {
    assert!((a - b).err() <= tol, "{a} vs {b} (tol {tol})");
}

/// Whether `a` and `b` are the same rotation: equal up to sign.
fn same_rotation(a: &Quaternion<f64>, b: &Quaternion<f64>, tol: f64) {
    let (a, b) = (a.coeffs(), b.coeffs());
    let err = (a - b).err().min((a + b).err());
    assert!(err <= tol, "{a} vs ±{b} (err {err:e}, tol {tol})");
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

#[test]
fn principal_rotations_match_metis() {
    let r2 = rotation_matrix_2d(FRAC_PI_2);
    close(r2[(0, 0)], 0.0, 1e-15);
    assert_eq!(r2[(0, 1)], -1.0);
    let r3 = rotation_matrix_3d(Axis::Z, FRAC_PI_2);
    close(r3[(0, 0)], 0.0, 1e-15);
    assert_eq!(r3[(0, 1)], -1.0);
    assert_eq!(r3[(2, 2)], 1.0);
    let theta = 0.1;
    assert_eq!(rotation_matrix_3d(Axis::X, theta)[(1, 1)], theta.cos());
    assert_eq!(rotation_matrix_3d(Axis::Y, theta)[(0, 0)], theta.cos());
    assert_eq!(rotation_matrix_3d(Axis::Z, theta)[(0, 0)], theta.cos());
    // Right-handed: each axis turns the next into the one after.
    let turn = |axis, from: Vector3<f64>, to: Vector3<f64>| {
        assert!((rotation_matrix_3d(axis, FRAC_PI_2) * from - to).err() < 1e-15);
    };
    turn(Axis::X, Vector3::y(), Vector3::z());
    turn(Axis::Y, Vector3::z(), Vector3::x());
    turn(Axis::Z, Vector3::x(), Vector3::y());
    // The 2-D rotation is the top-left block of the z rotation.
    let a = 0.7;
    let z = rotation_matrix_3d(Axis::Z, a);
    assert_eq!(
        rotation_matrix_2d(a),
        Matrix2::new(z[(0, 0)], z[(0, 1)], z[(1, 0)], z[(1, 1)])
    );
}

#[test]
fn euler_matrix_is_yaw_pitch_roll_product() {
    let r = rotation_matrix_from_euler_angles(PI, 0.0, 0.0);
    close_m(
        &r,
        &Matrix3::from_diagonal(&Vector3::new(1.0, -1.0, -1.0)),
        1e-15,
    );
    for [roll, pitch, yaw] in attitudes(20) {
        let product = rotation_matrix_3d(Axis::Z, yaw)
            * rotation_matrix_3d(Axis::Y, pitch)
            * rotation_matrix_3d(Axis::X, roll);
        close_m(
            &rotation_matrix_from_euler_angles(roll, pitch, yaw),
            &product,
            1e-15,
        );
    }
}

#[test]
fn rotation_matrices_are_recognized() {
    assert!(is_valid_rotation_matrix(
        &rotation_matrix_2d(FRAC_PI_2),
        1e-9
    ));
    assert!(is_valid_rotation_matrix(
        &rotation_matrix_3d(Axis::Z, FRAC_PI_2),
        1e-9
    ));
    assert!(is_valid_rotation_matrix(
        &rotation_matrix_from_euler_angles(PI, 0.0, 0.0),
        1e-9
    ));
    for [r, p, y] in attitudes(10) {
        assert!(is_valid_rotation_matrix(
            &rotation_matrix_from_euler_angles(r, p, y),
            1e-12
        ));
    }
    assert!(!is_valid_rotation_matrix(
        &(Matrix3::identity() * 2.0),
        1e-9
    ));
    // Orthogonal, but a reflection.
    let reflection = Matrix3::from_diagonal(&Vector3::new(1.0, 1.0, -1.0));
    assert!(!is_valid_rotation_matrix(&reflection, 1e-9));
    let swap = Matrix2::new(0.0, 1.0, 1.0, 0.0);
    assert!(!is_valid_rotation_matrix(&swap, 1e-9));
    assert!(!is_valid_rotation_matrix(&Matrix3::zeros(), 1e-9));
    let mut nan = Matrix3::identity();
    nan[(1, 2)] = f64::NAN;
    assert!(!is_valid_rotation_matrix(&nan, 1e-9));
    // The tolerance applies: a slightly scaled rotation passes a loose one.
    let scaled = rotation_matrix_3d(Axis::X, 0.3) * (1.0 + 1e-6);
    assert!(is_valid_rotation_matrix(&scaled, 1e-5));
    assert!(!is_valid_rotation_matrix(&scaled, 1e-7));
}

// --- Quaternion algebra (test_quaternion.cpp) ---

#[test]
fn construction_matches_metis() {
    let id = Quaternion::<f64>::default();
    assert_eq!(id, Quaternion::identity());
    assert_eq!((id.w, id.x), (1.0, 0.0));
    let a = Quaternion::new(1.0, 2.0, 3.0, 4.0);
    assert_eq!((a.w, a.z), (1.0, 4.0));
    assert_eq!(
        Quaternion::from_coeffs(&Vector4::new(1.0, 2.0, 3.0, 4.0)),
        a
    );
    assert_eq!(a.coeffs(), Vector4::new(1.0, 2.0, 3.0, 4.0));
    assert_eq!(a.vector(), Vector3::new(2.0, 3.0, 4.0));
    assert_eq!(a.squared_norm(), 30.0);
    assert_eq!(a.norm(), 30.0_f64.sqrt());
    close(a.normalized().norm(), 1.0, 1e-15);
}

#[test]
fn algebra_matches_metis() {
    let i = Quaternion::new(0.0, 1.0, 0.0, 0.0);
    let j = Quaternion::new(0.0, 0.0, 1.0, 0.0);
    let k = Quaternion::new(0.0, 0.0, 0.0, 1.0);
    assert_eq!(i * j, k);
    assert_eq!(j * i, -k);
    assert_eq!(j * k, i);
    assert_eq!(i * i, -Quaternion::identity());
    assert_eq!(j.conjugate().y, -1.0);
    assert_eq!(j.inverse().y, -1.0);
    let a = Quaternion::new(1.0, 1.0, 1.0, 1.0);
    let inv = a.inverse();
    assert_eq!((inv.w, inv.x), (0.25, -0.25));
    assert_eq!(a * inv, Quaternion::identity());
    assert_eq!(a + i, Quaternion::new(1.0, 2.0, 1.0, 1.0));
    assert_eq!(a.scale(2.0), Quaternion::new(2.0, 2.0, 2.0, 2.0));
    // A non-unit inverse.
    let b = Quaternion::new(0.5, -1.5, 2.0, 0.25);
    let one = b * b.inverse();
    close(
        (one.coeffs() - Vector4::new(1.0, 0.0, 0.0, 0.0)).err(),
        0.0,
        1e-15,
    );
}

#[test]
fn rotation_matches_metis() {
    let yaw = FRAC_PI_2;
    let q = Quaternion::from_euler(0.0, 0.0, yaw);
    let v = q.rotate(&Vector3::x());
    assert!((v - Vector3::y()).err() < 1e-15);
    same_rotation(&Quaternion::from_axis_angle(&Vector3::z(), yaw), &q, 1e-15);
    same_rotation(
        &Quaternion::from_rotation_vector(&(Vector3::z() * yaw)),
        &q,
        1e-15,
    );
    // The axis need not be unit length.
    same_rotation(
        &Quaternion::from_axis_angle(&(Vector3::z() * 3.0), yaw),
        &q,
        1e-15,
    );
}

#[test]
fn rotate_agrees_with_matrix_and_composes() {
    let v = Vector3::new(0.3, -1.2, 2.5);
    let all = attitudes(30);
    for pair in all.windows(2) {
        let [r, p, y] = pair[0];
        let a = Quaternion::from_euler(r, p, y);
        let [r2, p2, y2] = pair[1];
        let b = Quaternion::from_euler(r2, p2, y2);
        let m = rotation_matrix_from_euler_angles(r, p, y);
        close_m(&a.to_rotation_matrix(), &m, 1e-15);
        assert!((a.rotate(&v) - m * v).err() < 1e-14);
        assert!(((a * b).rotate(&v) - a.rotate(&b.rotate(&v))).err() < 1e-14);
        assert!((a.conjugate().rotate(&a.rotate(&v)) - v).err() < 1e-14);
        // Length is preserved.
        close(a.rotate(&v).norm(), v.norm(), 1e-14);
    }
}

// --- Conversions ---

#[test]
fn conversions_round_trip_away_from_gimbal_lock() {
    // Metis: (0.5, -0.3, 1.2) through the matrix and back.
    let q = Quaternion::from_euler(0.5, -0.3, 1.2);
    let back = Quaternion::from_rotation_matrix(&q.to_rotation_matrix());
    close(q.coeffs().dot(&back.coeffs()).abs(), 1.0, 1e-15);
    let e = q.to_euler();
    close(e[0], 0.5, 1e-15);
    close(e[1], -0.3, 1e-15);
    close(e[2], 1.2, 1e-15);
    for [r, p, y] in attitudes(200) {
        let q = Quaternion::from_euler(r, p, y);
        let m = q.to_rotation_matrix();
        same_rotation(&Quaternion::from_rotation_matrix(&m), &q, 1e-15);
        let e = q.to_euler();
        close(e[0], r, 1e-12);
        close(e[1], p, 1e-12);
        close(e[2], y, 1e-12);
        let v = q.to_rotation_vector();
        same_rotation(&Quaternion::from_rotation_vector(&v), &q, 1e-15);
        assert!(v.norm() <= PI);
    }
}

#[test]
fn rotation_matrix_branches_match_metis() {
    // 180° about each axis: trace -1, each diagonal element largest once.
    let cases = [
        (
            Vector3::new(1.0, -1.0, -1.0),
            Vector4::new(0.0, 1.0, 0.0, 0.0),
        ),
        (
            Vector3::new(-1.0, 1.0, -1.0),
            Vector4::new(0.0, 0.0, 1.0, 0.0),
        ),
        (
            Vector3::new(-1.0, -1.0, 1.0),
            Vector4::new(0.0, 0.0, 0.0, 1.0),
        ),
    ];
    for (diagonal, want) in cases {
        let q = Quaternion::from_rotation_matrix(&Matrix3::from_diagonal(&diagonal));
        same_rotation(&q, &Quaternion::from_coeffs(&want), 0.0);
    }
    // Near-180° rotations about skew axes reach the diagonal branches with
    // every off-diagonal element in play.
    for axis in [
        Vector3::new(1.0, 0.2, -0.1),
        Vector3::new(0.3, -1.0, 0.2),
        Vector3::new(-0.2, 0.1, 1.0),
        Vector3::new(1.0, 1.0, 1.0),
    ] {
        for angle in [PI, PI - 1e-3, 2.5] {
            let q = Quaternion::from_axis_angle(&axis, angle);
            same_rotation(
                &Quaternion::from_rotation_matrix(&q.to_rotation_matrix()),
                &q,
                1e-15,
            );
        }
    }
}

#[test]
fn gimbal_lock_keeps_the_rotation() {
    for pitch in [FRAC_PI_2, -FRAC_PI_2] {
        for (roll, yaw) in [(0.0, 0.7), (0.3, 0.7), (-2.0, 2.9), (1.0, -3.0)] {
            let q = Quaternion::from_euler(roll, pitch, yaw);
            let e = q.to_euler();
            close(e[1], pitch, 1e-15);
            assert_eq!(e[0], 0.0, "roll is zeroed at lock");
            let m = rotation_matrix_from_euler_angles(e[0], e[1], e[2]);
            close_m(&m, &q.to_rotation_matrix(), 1e-15);
        }
    }
    // Metis: pitch ±π/2 alone.
    close(
        Quaternion::from_euler(0.0, FRAC_PI_2, 0.0).to_euler()[1],
        FRAC_PI_2,
        1e-15,
    );
    close(
        Quaternion::from_euler(0.0, -FRAC_PI_2, 0.0).to_euler()[1],
        -FRAC_PI_2,
        1e-15,
    );
    // Next to lock the general formula still rebuilds the rotation to the
    // accuracy Euler angles allow there.
    for gap in [1e-3, 1e-6] {
        let q = Quaternion::from_euler(0.4, FRAC_PI_2 - gap, -1.1);
        let e = q.to_euler();
        let m = rotation_matrix_from_euler_angles(e[0], e[1], e[2]);
        close_m(&m, &q.to_rotation_matrix(), 1e-15 / gap);
    }
}

#[test]
fn rotation_vectors_are_exact_near_zero() {
    let zero = Vector3::<f64>::zeros();
    assert_eq!(
        Quaternion::from_rotation_vector(&zero),
        Quaternion::identity()
    );
    assert_eq!(Quaternion::identity().to_rotation_vector(), zero);
    for scale in [1e-9, 1e-7, 1e-5, 1e-3, 0.5, 3.0] {
        let v = Vector3::new(0.6, -0.8, 0.0) * scale;
        let q = Quaternion::from_rotation_vector(&v);
        let angle = v.norm();
        let want = Quaternion::new(
            (angle / 2.0).cos(),
            0.6 * (angle / 2.0).sin(),
            -0.8 * (angle / 2.0).sin(),
            0.0,
        );
        same_rotation(&q, &want, 4e-16);
        assert!((q.to_rotation_vector() - v).err() <= 1e-16 * scale.max(1.0) * 4.0);
        // Either sign gives the same rotation vector.
        assert!(((-q).to_rotation_vector() - v).err() <= 1e-16 * scale.max(1.0) * 4.0);
    }
    // Scale does not matter for the inverse map.
    let p = Quaternion::from_rotation_vector(&Vector3::new(0.1, 0.2, -0.3));
    assert!((p.scale(3.0).to_rotation_vector() - Vector3::new(0.1, 0.2, -0.3)).err() < 1e-15);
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

// --- Slerp ---

#[test]
fn slerp_matches_metis() {
    let q0 = Quaternion::from_euler(0.0, 0.0, 0.0);
    let q1 = Quaternion::from_euler(0.0, 0.0, FRAC_PI_2);
    close(slerp(&q0, &q1, 0.5).to_euler()[2], FRAC_PI_4, 1e-15);
    // Shortest path from either sign.
    close(slerp(&q0, &-q1, 0.5).to_euler()[2], FRAC_PI_4, 1e-15);
    // Near identity.
    let tiny = Quaternion::from_euler(0.0, 0.0, 1e-8);
    close(slerp(&q0, &tiny, 0.5).to_euler()[2], 0.5e-8, 1e-22);
    // Endpoints of a 180° turn.
    let half_turn = Quaternion::new(0.0, 1.0, 0.0, 0.0);
    assert_eq!(slerp(&q0, &half_turn, 0.0).w, 1.0);
    close(slerp(&q0, &half_turn, 1.0).x, 1.0, 1e-15);
}

#[test]
fn slerp_turns_at_constant_rate() {
    let a = Quaternion::from_euler(0.2, -0.4, 1.0);
    let b = Quaternion::from_euler(-1.3, 0.6, -2.0);
    let total = (a.conjugate() * b).to_rotation_vector().norm();
    for t in [0.0, 0.1, 0.25, 0.5, 0.9, 1.0] {
        let s = slerp(&a, &b, t);
        close(s.norm(), 1.0, 1e-15);
        close(
            (a.conjugate() * s).to_rotation_vector().norm(),
            t * total,
            1e-14,
        );
    }
    same_rotation(&slerp(&a, &b, 1.0), &b, 1e-15);
    // Across the series threshold the result is continuous.
    for angle in [1e-3, 2.1e-4, 1.9e-4, 1e-6, 0.0] {
        let c = a * Quaternion::from_rotation_vector(&(Vector3::new(0.0, 0.6, 0.8) * angle));
        let s = slerp(&a, &c, 0.3);
        let want =
            a * Quaternion::from_rotation_vector(&(Vector3::new(0.0, 0.6, 0.8) * angle * 0.3));
        same_rotation(&s, &want, 4e-16);
    }
}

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
fn scale_independence_and_edge_cases() {
    // Norm, normalization and inverse do not overflow or underflow.
    let big = Quaternion::new(1e200, 0.0, 0.0, 0.0);
    assert_eq!(big.norm(), 1e200);
    assert_eq!(big.normalized(), Quaternion::identity());
    assert_eq!(big.inverse().w, 1e-200);
    let small = Quaternion::new(0.0, 3e-200, 0.0, 4e-200);
    close(small.norm(), 5e-200, 1e-214);
    assert_eq!(Quaternion::new(0.0, 0.0, 0.0, 0.0).norm(), 0.0);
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
    // The rotation vector depends only on |u| / w, at any scale.
    let want = Vector3::new(FRAC_PI_2, 0.0, 0.0);
    for s in [1.0, 1e-7, 1e-200, 1e200, -3.0, f64::from_bits(1), 1e-310] {
        let v = Quaternion::new(s, s, 0.0, 0.0).to_rotation_vector();
        assert!((v - want).err() < 1e-15, "scale {s}: {v}");
    }
    let tiny_angle = Quaternion::new(1e-150, 1e-160, 0.0, 0.0).to_rotation_vector();
    close(tiny_angle[0], 2e-10, 1e-25);
    // A reflection fails whatever the tolerance.
    let reflection = Matrix3::from_diagonal(&Vector3::new(1.0, 1.0, -1.0));
    assert!(!is_valid_rotation_matrix(&reflection, 3.0));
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

#[test]
fn helpers_reject_nan() {
    let nan_quaternion = Quaternion::new(f64::NAN, 0.0, 0.0, 1.0);
    let identity = Quaternion::new(0.0, 0.0, 0.0, 1.0);
    let mut nan_matrix = Matrix3::identity();
    nan_matrix[(0, 1)] = f64::NAN;
    let quiet = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    let quaternion = std::panic::catch_unwind(|| same_rotation(&nan_quaternion, &identity, 1.0));
    let matrix = std::panic::catch_unwind(|| close_m(&nan_matrix, &Matrix3::identity(), 1.0));
    std::panic::set_hook(quiet);
    assert!(
        quaternion.is_err(),
        "same_rotation accepted a NaN coefficient"
    );
    assert!(matrix.is_err(), "close_m accepted a NaN entry");
}
