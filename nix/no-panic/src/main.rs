//! Calls every public `f64` entry point of the flight crates, matrices at
//! every order from 1 to 9 and at 12, from a bare-metal binary whose panic
//! handler calls a symbol that does not exist. nix/no-panic.nix links it:
//! the link fails if any panic path survives optimization.

#![no_std]
#![no_main]

use atlas::euler::{
    EulerSequence, dcm_from_euler, euler_from_dcm, euler_from_quaternion, quaternion_from_euler,
};
use atlas::linalg::{
    SMatrix, SVector, det, eig_symmetric, expm, expm_squarings, expm_with_squarings, inner, inv,
    norm, normalize, pinv, solve,
};
use atlas::quaternion::{Quaternion, attitude_error, slerp, squad, squad_control_point};
use atlas::rotation::{
    Axis, axis_angle_from_dcm, body_rate_from_dcm_rate, dcm_from_axis_angle,
    dcm_from_rotation_vector, dcm_from_small_angle, dcm_rate, is_valid_rotation_matrix,
    rotation_matrix_2d, rotation_matrix_3d, rotation_matrix_from_euler_angles,
    rotation_vector_from_dcm, skew, small_angle_from_dcm, unskew,
};
use atlas::{logic, spacing};
use core::hint::black_box;

unsafe extern "C" {
    fn no_panic_path_reached() -> !;
}

#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    // SAFETY: never runs; the link fails if anything can reach it.
    unsafe { no_panic_path_reached() }
}

/// An input the optimizer cannot see through.
fn opaque<T>(value: T) -> T {
    black_box(value)
}

/// An output the optimizer must compute.
fn keep<T>(value: T) {
    black_box(value);
}

fn square<const N: usize>() {
    let a = opaque(SMatrix::<f64, N, N>::identity());
    keep(solve(&a, &opaque(SVector::<f64, N>::zeros())));
    keep(inv(&a));
    keep(det(&a));
    keep(eig_symmetric(&a));
    keep(norm(&a));
    keep(inner(&a, &a));
    keep(normalize(&opaque(SVector::<f64, N>::zeros())));
    keep(is_valid_rotation_matrix(&a, 1e-9));
    keep(expm(&a));
    keep(expm_with_squarings(&a, opaque(3)));
}

fn rectangular<const R: usize, const C: usize>() {
    keep(pinv(&opaque(SMatrix::<f64, R, C>::zeros())));
}

fn attitude() {
    let q = opaque(Quaternion::<f64>::identity());
    let v = opaque(SVector::<f64, 3>::zeros());
    keep(Quaternion::new(opaque(1.0), 0.0, 0.0, 0.0));
    keep(Quaternion::from_coeffs(&q.coeffs()));
    keep(q.vector());
    keep(q.scale(opaque(2.0)));
    keep(q.conjugate());
    keep(q.squared_norm());
    keep(q.norm());
    keep(q + q);
    keep(-q);
    keep(q.normalized());
    keep(q.inverse());
    keep(q.rotate(&v));
    keep(q * q);
    keep(q.to_rotation_matrix());
    keep(Quaternion::from_rotation_matrix(&q.to_rotation_matrix()));
    keep(q.to_euler());
    keep(Quaternion::from_euler(opaque(0.1), 0.2, 0.3));
    keep(Quaternion::from_axis_angle(&v, opaque(0.1)));
    keep(Quaternion::from_rotation_vector(&v));
    keep(q.to_rotation_vector());
    keep(slerp(&q, &q, opaque(0.5)));
    keep(rotation_matrix_2d(opaque(0.1)));
    keep(rotation_matrix_3d(opaque(Axis::X), opaque(0.1)));
    keep(rotation_matrix_from_euler_angles(opaque(0.1), 0.2, 0.3));
    let m = q.to_rotation_matrix();
    keep(skew(&v));
    keep(unskew(&m));
    keep(dcm_from_small_angle(&v));
    keep(small_angle_from_dcm(&m));
    keep(dcm_from_axis_angle(&v, opaque(0.1)));
    keep(dcm_from_rotation_vector(&v));
    keep(rotation_vector_from_dcm(&m));
    keep(axis_angle_from_dcm(&m));
    keep(dcm_rate(&m, &v));
    keep(body_rate_from_dcm_rate(&m, &m));
    keep(Axis::index(opaque(Axis::Y)));
    keep(Quaternion::exp(&v));
    keep(q.log());
    keep(q.rate(&v));
    keep(q.body_rate(&q));
    keep(attitude_error(&q, &q));
    keep(squad_control_point(&q, &q, &q));
    keep(squad(&q, &q, &q, &q, opaque(0.5)));
    keep(expm_squarings(opaque(10.0)));
    let sequence = opaque(EulerSequence::ZXZ);
    keep(sequence.axes());
    keep(sequence.is_proper());
    keep(dcm_from_euler(sequence, &v));
    keep(quaternion_from_euler(sequence, &v));
    keep(euler_from_dcm(sequence, &m));
    keep(euler_from_quaternion(sequence, &q));
}

fn sampling_and_logic() {
    let mut out = [0.0_f64; 16];
    let out = opaque(&mut out[..]);
    keep(spacing::linspace(opaque(0.0), 1.0, out));
    keep(spacing::cosine_spacing(opaque(0.0), 1.0, out));
    keep(spacing::sinspace(opaque(0.0), 1.0, opaque(true), out));
    keep(spacing::logspace(opaque(0.0), 1.0, out));
    keep(spacing::geomspace(opaque(1.0), 2.0, out));
    let x = opaque(0.5_f64);
    keep(logic::if_else(logic::lt(x, 1.0), x, 2.0));
    keep(logic::and(logic::le(x, 1.0), logic::gt(x, 0.0)));
    keep(logic::or(logic::ge(x, 1.0), logic::eq(x, 0.0)));
    keep(logic::not(logic::ne(x, 0.0)));
    keep(logic::clamp(x, 0.0, 1.0));
    keep(logic::all(out));
    keep(logic::any(out));
    keep(logic::select(opaque([x; 4]), [1.0, 2.0, 3.0, 4.0], 0.0));
    keep(logic::sigmoid_blend(x, 0.0, 1.0, 2.0, 10.0));
}

#[unsafe(no_mangle)]
extern "C" fn _start() -> ! {
    square::<1>();
    square::<2>();
    square::<3>();
    square::<4>();
    square::<5>();
    square::<6>();
    square::<7>();
    square::<8>();
    square::<9>();
    square::<12>();
    rectangular::<3, 2>();
    rectangular::<2, 3>();
    rectangular::<6, 3>();
    attitude();
    sampling_and_logic();
    loop {}
}
