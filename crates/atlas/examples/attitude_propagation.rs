//! Attitude propagation under a constant body rate, two ways: the exact
//! step `q ← q ⊗ exp(ω dt / 2)` and a first-order Euler step of
//! `q̇ = ½ q ⊗ (0, ω)` with renormalization. Both are written once over
//! `Float`, and both are checked against the closed form `exp(ω t / 2)`.

use atlas::Float;
use atlas::linalg::Vector3;
use atlas::quaternion::Quaternion;

/// One exact step: for a constant body rate the rotation over `dt` is the
/// rotation vector `ω dt`, composed on the right (body frame).
fn exact_step<T: Float>(q: &Quaternion<T>, omega: &Vector3<T>, dt: T) -> Quaternion<T> {
    *q * Quaternion::from_rotation_vector(&(omega * dt))
}

/// One Euler step of `q̇ = ½ q ⊗ (0, ω)`, renormalized so the drift stays
/// in the angle rather than the norm.
fn euler_step<T: Float>(q: &Quaternion<T>, omega: &Vector3<T>, dt: T) -> Quaternion<T> {
    let rate = Quaternion::new(T::zero(), omega.x, omega.y, omega.z);
    let q_dot = (*q * rate).scale(T::from(0.5));
    (*q + q_dot.scale(dt)).normalized()
}

/// The angle between two attitudes, radians.
fn angle_between(a: &Quaternion<f64>, b: &Quaternion<f64>) -> f64 {
    (a.conjugate() * *b).to_rotation_vector().norm()
}

fn main() {
    let omega = Vector3::new(0.3, -0.2, 0.9); // rad/s, body frame
    let dt = 0.01;
    let steps = 1000; // 10 s

    let (mut exact, mut euler) = (Quaternion::identity(), Quaternion::identity());
    println!("{:>6} {:>14} {:>14}", "t [s]", "exact err", "Euler err");
    for k in 1..=steps {
        exact = exact_step(&exact, &omega, dt);
        euler = euler_step(&euler, &omega, dt);
        if k % 200 == 0 {
            let t = f64::from(k) * dt;
            let truth = Quaternion::from_rotation_vector(&(omega * t));
            println!(
                "{t:>6.1} {:>14.3e} {:>14.3e}",
                angle_between(&exact, &truth),
                angle_between(&euler, &truth)
            );
        }
    }

    let truth = Quaternion::from_rotation_vector(&(omega * (f64::from(steps) * dt)));
    let (exact_error, euler_error) = (angle_between(&exact, &truth), angle_between(&euler, &truth));
    // The exact step only accumulates rounding; Euler's error is first order
    // in dt but, renormalized, stays a small angle.
    assert!(
        exact_error < 1e-12,
        "exact step drifted {exact_error:e} rad"
    );
    assert!(euler_error < 1e-2, "Euler step drifted {euler_error:e} rad");
    assert!((exact.norm() - 1.0).abs() < 1e-13);
    println!("after 10 s: exact {exact_error:.1e} rad, Euler {euler_error:.1e} rad");
}
