//! One vertical-flight model, written once: simulated natively, then traced
//! for exact sensitivities and compiled for repeated evaluation.

use mercury::{Function, Scalar};

/// 100 explicit steps (1 s) of vertical flight with quadratic drag.
fn flight<T: Scalar>(height: T, velocity: T, mass: T, thrust: T) -> [T; 2] {
    let dt = 0.01;
    let (mut h, mut v) = (height, velocity);
    for _ in 0..100 {
        let drag = v * (v * v + 1e-6).sqrt() * 0.05;
        let acceleration = (thrust - drag) / mass - 9.806_65;
        h = h + v * dt;
        v = v + acceleration * dt;
    }
    [h, v]
}

fn main() -> mercury::Result<()> {
    let point = [100.0, 0.0, 2.0, 30.0];

    // Simulation: plain f64, no CasADi involved.
    let [h, v] = flight(point[0], point[1], point[2], point[3]);
    println!("after 1 s: height {h:.6} m, velocity {v:.6} m/s");

    // The same source, traced once into a CasADi graph.
    let model = Function::trace("flight", &[("x", 4)], &["state"], |x| {
        let x = &x[0];
        vec![flight(x[0], x[1], x[2], x[3]).to_vec()]
    })?;
    let jacobian = model.jacobian(0, 0)?;
    let j = &jacobian.eval(&[&point])?[0];
    println!(
        "d(height)/d(mass) = {:.6}, d(height)/d(thrust) = {:.6}",
        j[(0, 2)],
        j[(0, 3)]
    );

    // Compiled once, then evaluated without allocating.
    let mut compiled = jacobian.compile()?;
    let mut out = [0.0; 8];
    compiled.eval_into(&[&point], &mut [&mut out])?;
    for (native, vm) in out.iter().zip(j.as_slice()) {
        assert!((native - vm).abs() <= 1e-12 * vm.abs().max(1.0));
    }
    println!("compiled Jacobian agrees with the virtual machine");
    Ok(())
}
