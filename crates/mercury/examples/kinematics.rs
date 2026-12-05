//! A 3-D rigid body, written once with nalgebra fixed-size types: simulated
//! natively without allocating, traced for exact sensitivities.

#![allow(clippy::float_cmp)] // Both lanes run the same arithmetic: bit for bit.

use mercury::linalg::{Matrix3, Vector3, norm};
use mercury::{Function, Scalar};

/// Rigid-body state: world position, body velocity, body-to-world rotation
/// and body angular rate.
#[derive(Clone, Copy)]
struct Body<T: Scalar> {
    position: Vector3<T>,
    velocity: Vector3<T>,
    rotation: Matrix3<T>,
    rate: Vector3<T>,
}

/// The cross-product matrix: `skew(w) * v == w.cross(&v)`.
fn skew<T: Scalar>(w: &Vector3<T>) -> Matrix3<T> {
    let z = T::zero();
    Matrix3::new(z, -w.z, w.y, w.z, z, -w.x, -w.y, w.x, z)
}

/// One explicit Euler step under body-frame force and torque, with a
/// diagonal inertia and world-frame gravity.
fn step<T: Scalar>(
    b: &Body<T>,
    force: &Vector3<T>,
    torque: &Vector3<T>,
    mass: T,
    inertia: &Vector3<T>,
    dt: f64,
) -> Body<T> {
    let dt = T::from(dt);
    let gravity_body =
        b.rotation.transpose() * Vector3::new(T::zero(), T::zero(), T::from(-9.806_65));
    let acceleration = force / mass + gravity_body - b.rate.cross(&b.velocity);
    let angular = (torque - b.rate.cross(&inertia.component_mul(&b.rate))).component_div(inertia);
    Body {
        position: b.position + b.rotation * b.velocity * dt,
        velocity: b.velocity + acceleration * dt,
        rotation: b.rotation + b.rotation * skew(&b.rate) * dt,
        rate: b.rate + angular * dt,
    }
}

/// One second of flight from rest at the origin; returns the final
/// position and rate.
fn fly<T: Scalar>(thrust: T, torque_z: T, mass: T) -> [T; 6] {
    let z = T::zero();
    let mut body = Body {
        position: Vector3::zeros(),
        velocity: Vector3::new(T::from(10.0), z, z),
        rotation: Matrix3::identity(),
        rate: Vector3::new(T::from(0.1), z, z),
    };
    let force = Vector3::new(thrust, z, mass * 9.806_65);
    let torque = Vector3::new(z, z, torque_z);
    let inertia = Vector3::new(T::from(0.5), T::from(0.8), T::from(1.1));
    for _ in 0..100 {
        body = step(&body, &force, &torque, mass, &inertia, 0.01);
    }
    let p = body.position;
    let w = body.rate;
    [p.x, p.y, p.z, w.x, w.y, w.z]
}

fn main() -> mercury::Result<()> {
    let point = [5.0, 0.2, 2.0];

    // Simulation: plain f64 on the stack.
    let native = fly(point[0], point[1], point[2]);
    let position = Vector3::new(native[0], native[1], native[2]);
    println!(
        "after 1 s: position {:?} m, distance {:.6} m",
        position.as_slice(),
        norm(&position)
    );

    // The same code traced: one graph with exact sensitivities.
    let f = Function::trace("fly", &[("u", 3)], &["state"], |x| {
        let u = &x[0];
        vec![fly(u[0], u[1], u[2]).to_vec()]
    })?;
    let traced = f.eval(&[&point])?;
    assert_eq!(
        traced[0].as_slice(),
        native,
        "native and traced agree bit for bit"
    );
    let j = f.jacobian(0, 0)?.eval(&[&point])?;
    println!(
        "d(position x)/d(thrust) = {:.6} m/N, d(rate z)/d(torque z) = {:.6} rad/s/(N m)",
        j[0][(0, 0)],
        j[0][(5, 1)]
    );
    Ok(())
}
