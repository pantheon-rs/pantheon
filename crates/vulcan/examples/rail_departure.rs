//! A sounding rocket leaves its launch rail, then its propellant sloshes:
//! motion along the rail with friction until the rail ends, and a
//! pendulum slosh analog of its cylindrical tank driven by the boost.

use atlas::linalg::Vector3;
use vulcan::constants::physics::G0_MPS2;
use vulcan::rail_launch::{on_rail, rail_acceleration_mps2};
use vulcan::slosh::{
    cylinder_slosh_frequency_radps, cylinder_slosh_mass_fraction, pendulum_slosh_acceleration,
    slosh_pendulum_length_m,
};

fn main() {
    let (mass_kg, thrust_n, rail_m) = (35.0, 2_400.0, 6.0);
    let elevation = 84_f64.to_radians();
    let thrust = Vector3::new(thrust_n, 0.0, 0.0);

    // Along the rail, 1 ms steps, until the vehicle is off it.
    let (mut travel_m, mut speed_mps, mut time_s) = (0.0_f64, 0.0_f64, 0.0_f64);
    let dt = 1e-3;
    for _ in 0..10_000 {
        if on_rail(travel_m, rail_m) < 0.5 {
            break;
        }
        let accel = rail_acceleration_mps2(speed_mps, &thrust, mass_kg, G0_MPS2, elevation, 0.15);
        speed_mps += accel * dt;
        travel_m += speed_mps * dt;
        time_s += dt;
    }
    println!("off the rail after {time_s:.3} s at {speed_mps:.1} m/s");

    // The tank: 8 cm radius, filled 25 cm deep, under the boost's
    // specific force of about thrust / mass along body x (the tank's
    // "down" is -x, toward the nozzle).
    let boost = thrust_n / mass_kg;
    let (radius, fill) = (0.08, 0.25);
    let omega = cylinder_slosh_frequency_radps(radius, fill, boost);
    let length = slosh_pendulum_length_m(omega, boost);
    println!(
        "slosh: {:.1} Hz, pendulum {:.1} mm, {:.0}% of the liquid moving",
        omega / core::f64::consts::TAU,
        length * 1e3,
        100.0 * cylinder_slosh_mass_fraction(radius, fill)
    );

    // In the tank's axes with z toward the nozzle, the boost reads as
    // f = (0, 0, -a); a 2° kick sets the pendulum swinging, lightly damped.
    let specific_force = Vector3::new(0.0, 0.0, -boost);
    let (mut theta, mut rate) = (2_f64.to_radians(), 0.0);
    let h = 1e-4;
    println!("{:>8} {:>10}", "t ms", "θ deg");
    for step in 0..=1_000 {
        if step % 200 == 0 {
            println!(
                "{:>8.0} {:>10.3}",
                f64::from(step) * h * 1e3,
                theta.to_degrees()
            );
        }
        let accel = pendulum_slosh_acceleration(theta, rate, length, 0.02, &specific_force);
        rate += accel * h;
        theta += rate * h;
    }
}
