//! Golden bit patterns: results of Atlas's `f64` math, pinned bit for bit.
//!
//! `libm` and the dense kernels are plain Rust with no platform math, so
//! every target must give these exact bits. This file is the single list:
//! `cargo test` checks it on the host, and the `arm-golden` check
//! (nix/arm-golden) includes it into a Cortex-M4 binary and runs it under
//! QEMU, where `f64` is software floating point. Outside the test below it
//! uses only `core`, so the flight binary can include it.

use atlas::Float;
use atlas::linalg::{SMatrix, det, eig_symmetric, solve};
use atlas::quaternion::{Quaternion, slerp};
use atlas::random::{Key, normal, uniform};

/// One pinned result.
pub struct Case {
    /// The expression, for the failure message.
    pub name: &'static str,
    /// Its value, computed now.
    pub value: f64,
    /// The bits it must have.
    pub bits: u64,
}

macro_rules! case {
    ($value:expr, $bits:expr) => {
        Case {
            name: stringify!($value),
            value: $value,
            bits: $bits,
        }
    };
}

/// A system that needs row exchanges (a zero leading pivot, then a tiny
/// one), with two right-hand sides; column-major as nalgebra stores it.
const fn pivoting_system() -> (SMatrix<f64, 4, 4>, SMatrix<f64, 4, 2>) {
    #[rustfmt::skip]
    let a = SMatrix::<f64, 4, 4>::new(
        0.0, 2.0, 1.0, -3.0,
        1e-3, 1.0, 1.0, 0.5,
        2.0, 1.0, 0.0, 7.0,
        -4.0, 0.25, 3.0, 1.0,
    );
    let b = SMatrix::<f64, 4, 2>::new(1.0, 0.1, 2.0, -0.3, 3.0, 0.7, 4.0, 1e-3);
    (a, b)
}

/// Every case, computed now.
#[allow(clippy::too_many_lines)]
pub fn cases() -> [Case; 39] {
    [
        case!(Float::sin(0.5), 0x3fde_aee8_744b_05f0),
        case!(Float::cos(0.5), 0x3fec_1528_065b_7d50),
        case!(Float::tan(1.2), 0x4004_93c4_3acb_164d),
        case!(Float::asin(0.3), 0x3fd3_8015_9e14_f6ff),
        case!(Float::acos(0.3), 0x3ff4_41f5_ecbe_ef59),
        case!(Float::atan(2.5), 0x3ff3_0b6d_796a_4da8),
        case!(Float::atan2(1.0, 3.0), 0x3fd4_978f_a326_9ee1),
        case!(Float::atan2(-2.0, -0.5), 0xbffd_0d6a_1369_bd34),
        case!(Float::sinh(0.8), 0x3fec_6b5d_3c9c_16ef),
        case!(Float::cosh(0.8), 0x3ff5_6622_2fae_825a),
        case!(Float::tanh(0.7), 0x3fe3_56fb_17af_2e90),
        case!(Float::asinh(0.6), 0x3fe2_33d0_4626_9394),
        case!(Float::acosh(1.7), 0x3ff1_f8c1_0d01_0fe6),
        case!(Float::atanh(0.45), 0x3fdf_0554_513b_1b4c),
        case!(Float::exp2(3.3), 0x4023_b2c4_7bff_8328),
        case!(Float::exp(1.5), 0x4011_ed3f_e64f_c541),
        case!(Float::exp_m1(1e-5), 0x3ee4_f8bc_681c_dfb6),
        case!(Float::ln(3.0), 0x3ff1_93ea_7aad_030a),
        case!(Float::ln_1p(1e-5), 0x3ee4_f8ae_a9ae_7317),
        case!(Float::log2(10.0), 0x400a_934f_0979_a371),
        case!(Float::log10(7.0), 0x3feb_0b0b_0b78_cc3f),
        case!(Float::sqrt(2.0), 0x3ff6_a09e_667f_3bcd),
        case!(Float::cbrt(10.0), 0x4001_3c48_4138_704f),
        case!(Float::powf(2.5, 3.7), 0x403d_ac93_f32d_18dd),
        case!(Float::powi(1.1, 13), 0x400b_9e40_5ed5_ecb8),
        case!(Float::hypot(3e200, 4e200), 0x699a_20df_0dcd_3af0),
        case!(det(&pivoting_system().0), 0x4035_ccdd_2f1a_9fc0),
        case!(
            solve(&pivoting_system().0, &pivoting_system().1).map_or(f64::NAN, |x| x[(0, 0)]),
            0x3fdb_85ca_6f33_3fcc
        ),
        case!(
            solve(&pivoting_system().0, &pivoting_system().1).map_or(f64::NAN, |x| x[(3, 1)]),
            0x3fce_90bc_c06c_e2de
        ),
        case!(
            eig_symmetric(&SMatrix::<f64, 3, 3>::new(
                4.0, 1.0, -2.0, 1.0, 2.0, 0.5, -2.0, 0.5, 3.0
            ))
            .map_or(f64::NAN, |e| e.values[0]),
            0x3fe4_ecf1_89f3_cc95
        ),
        case!(
            eig_symmetric(&SMatrix::<f64, 3, 3>::new(
                4.0, 1.0, -2.0, 1.0, 2.0, 0.5, -2.0, 0.5, 3.0
            ))
            .map_or(f64::NAN, |e| e.values[2]),
            0x4016_84d7_5b00_0b57
        ),
        case!(
            Quaternion::from_euler(0.1, 0.2, 0.3).to_rotation_matrix()[(0, 1)],
            0xbfd1_9b2b_9cdf_d336
        ),
        case!(
            Quaternion::from_euler(0.1, 0.2, 0.3).to_rotation_vector()[2],
            0x3fd2_7adc_d4af_7a81
        ),
        case!(
            slerp(
                &Quaternion::identity(),
                &Quaternion::from_euler(0.4, -0.2, 1.1),
                0.3
            )
            .w,
            0x3fef_7842_3814_bbbc
        ),
        // Random draws: the generator is integer arithmetic, and the normal
        // samples go through libm's ln, sqrt, sin and cos. The first four
        // agree with a Python transcription to the last bit.
        case!(
            uniform(&Key::from_ids(&[1, 2, 3]), 0),
            0x3fde_e8b5_88d6_1c7a
        ),
        case!(
            uniform(&Key::from_ids(&[1, 2, 3]), 999_999),
            0x3fe2_ecad_5d34_0777
        ),
        case!(normal(&Key::from_ids(&[1, 2, 3]), 0), 0x3fa1_d933_f3f9_0b24),
        case!(normal(&Key::from_ids(&[1, 2, 3]), 1), 0xbfe8_d936_0c16_3730),
        case!(
            normal(&Key::from_ids(&[9]), 1_000_000_001),
            0x3ff7_f442_b032_3181
        ),
    ]
}

#[test]
fn golden_bits_hold_on_this_host() {
    let mut failures = Vec::new();
    for case in cases() {
        if case.value.to_bits() != case.bits {
            failures.push(format!(
                "{} = {:e} ({:#018x}), pinned {:#018x}",
                case.name,
                case.value,
                case.value.to_bits(),
                case.bits
            ));
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}
