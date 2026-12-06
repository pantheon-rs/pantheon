//! Gimbal lock, measured: as pitch approaches 90°, recovering Z-Y-X Euler
//! angles from a quaternion loses about `ε / cos(pitch)` in roll and yaw,
//! while the quaternion ↔ rotation-matrix round trip stays within a few `ε`.
//! At lock itself only roll ∓ yaw is defined; `to_euler` sets roll to zero
//! and keeps the rotation.

#![allow(clippy::float_cmp)] // Roll is exactly zero at lock by contract.

use std::f64::consts::FRAC_PI_2;

use atlas::linalg::Matrix3;
use atlas::quaternion::Quaternion;
use atlas::rotation::rotation_matrix_from_euler_angles;

/// The largest absolute element of `a - b`.
fn max_error(a: &Matrix3<f64>, b: &Matrix3<f64>) -> f64 {
    (a - b).amax()
}

fn main() {
    let (roll, yaw) = (0.4, -1.1);
    println!(
        "{:>12} {:>14} {:>14} {:>14}",
        "90° - pitch", "Euler rebuild", "bound", "matrix trip"
    );
    for gap in [1e-1, 1e-3, 1e-5, 1e-7, 0.0] {
        let q = Quaternion::from_euler(roll, FRAC_PI_2 - gap, yaw);
        let m = q.to_rotation_matrix();

        // Euler angles back out, then the rotation they describe.
        let e = q.to_euler();
        let rebuilt = rotation_matrix_from_euler_angles(e[0], e[1], e[2]);
        let euler_error = max_error(&rebuilt, &m);

        // The quaternion through its matrix and back: no singularity, a few ε.
        let back = Quaternion::from_rotation_matrix(&m);
        let trip_error = max_error(&back.to_rotation_matrix(), &m);

        // About ε / cos(pitch) near lock; at lock itself, where roll ∓ yaw
        // is all that is defined and all that is kept, just ε.
        let bound = if gap == 0.0 {
            f64::EPSILON
        } else {
            f64::EPSILON / gap.sin()
        };
        println!("{gap:>12.0e} {euler_error:>14.2e} {bound:>14.2e} {trip_error:>14.2e}");

        // The rebuilt rotation is as good as Euler angles allow.
        assert!(euler_error <= 8.0 * bound, "gap {gap}: {euler_error:e}");
        assert!(trip_error < 8.0 * f64::EPSILON, "gap {gap}: {trip_error:e}");
    }
    let at_lock = Quaternion::from_euler(roll, FRAC_PI_2, yaw).to_euler();
    assert_eq!(at_lock[0], 0.0, "roll is zeroed at lock");
    println!(
        "at lock: roll 0, yaw carries yaw - roll = {:.3}",
        at_lock[2]
    );
}
